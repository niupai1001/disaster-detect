"""Stage 77 training CLI: equal-budget comparison against Stage 76 with Joint Observation Token Entry."""

from __future__ import annotations

import asyncio  # noqa: F401
import os
import ssl  # noqa: F401
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
if __name__ == "__main__":
    for _idx, _arg in enumerate(sys.argv):
        if _arg == "--gpu" and _idx + 1 < len(sys.argv):
            os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[_idx + 1]
            break
        if _arg.startswith("--gpu="):
            os.environ["CUDA_VISIBLE_DEVICES"] = _arg.split("=", 1)[1]
            break

import argparse
import hashlib
import json
import math
import random
import subprocess
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.extend([str(ROOT / "scripts"), str(ROOT / "src")])

from pd_here_stage75.split import frozen_panel
from pd_here_stage76.batch import batches
from pd_here_stage77 import DEST, ENTRY_MODE_DEFAULT, SHA
from pd_here_stage77.data import CachedData
from pd_here_stage77.export import save
from pd_here_stage77.model import Predictor77
from pd_here_stage77.objective import pair_losses, single_losses
from train_pd_here_stage75 import fixed_probe, geometry, write

EPOCH = 250


def git_head() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
            ).strip()
        )
    except Exception:
        return "unknown"


def make_opt(net: Predictor77, bb: float = 3e-5, head: float = 2e-4):
    entry = [*net.encoder.entry.parameters(), net.encoder.mask]
    backbone = [*net.encoder.layers.parameters(), *net.encoder.exits.parameters()]
    heads = [*net.readout.parameters(), *net.head.parameters()]
    # Verify 100% parameter coverage with zero overlap across trainable student + heads.
    assigned = {id(p) for p in (*entry, *backbone, *heads)}
    expected = {
        id(p)
        for n, p in net.named_parameters()
        if not n.startswith("teacher.")
    }
    assert assigned == expected, (
        f"Param group mismatch: missing={len(expected - assigned)} extra={len(assigned - expected)}"
    )
    groups = [
        {"name": name, "params": ps, "lr": rate, "peak": rate, "start": start}
        for name, ps, rate, start in (
            ("backbone", backbone, bb, 5),
            ("entry", entry, 0.3 * head, 1),
            ("heads", heads, head, 0),
        )
    ]
    return torch.optim.AdamW(groups, weight_decay=0.04, fused=True)


def schedule(opt, i: int, total: int):
    for group in opt.param_groups:
        start = group["start"] * EPOCH
        if group.get("active") != (i >= start):
            group["active"] = i >= start
            for param in group["params"]:
                param.requires_grad_(i >= start)
        warm = EPOCH if start != 5 * EPOCH else 2 * EPOCH
        j = i - start
        if j < warm:
            lr = group["peak"] * max(0, j + 1) / warm
        else:
            ratio = min(1.0, (j - warm + 1) / max(1, total - start - warm))
            lr = 1e-6 + (group["peak"] - 1e-6) * 0.5 * (1 + math.cos(math.pi * ratio))
        group["lr"] = lr


def weights(i: int, arm: str):
    progress = (i + 1) / EPOCH
    ramp = lambda start, n: min(1.0, max(0.0, (progress - start) / n))
    return 0.25 * (ramp(1, 4) + ramp(5, 5)), 0.0 if arm == "u" else 0.5 * ramp(5, 5)


def identity() -> str:
    h = hashlib.sha256(SHA.encode())
    files = [
        Path(__file__),
        ROOT / "scripts/eo_unified_prediction_v1/physics.py",
        *sorted((ROOT / "scripts/pd_here_stage77").glob("*.py")),
    ]
    for f in files:
        h.update(f.read_bytes())
    return h.hexdigest()


def seed():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.manual_seed(73)
    random.seed(73)
    np.random.seed(73)


def create(arm: str, entry_mode: str = ENTRY_MODE_DEFAULT) -> Predictor77:
    seed()
    return Predictor77(s=0.15, arm=arm, entry_mode=entry_mode).initialize().cuda().train()


def step(
    net: Predictor77,
    opt,
    pkg,
    i: int,
    total: int,
    update: bool = True,
    diag: bool = False,
    grad_tracker: dict[str, int] | None = None,
):
    schedule(opt, i, total)
    opt.zero_grad(set_to_none=True)
    b, pair = pkg
    sf, cf = weights(i, net.arm)
    levels, deep, m, active = single_losses(net, b, sf > 0)
    has_cross = False
    if cf and pair and pair.records:
        pm = pair_losses(net, pair, levels, deep)
        m.update(pm)
        has_cross = bool(pm)
    loss = (
        m["fine"]
        + 0.5 * m["deep"]
        + sf * m.get("self_f", 0)
        + cf * (m.get("cross_x", 0) + 0.5 * m.get("cross_f", 0))
    )
    supervised = (int(active.item()) > 0) or has_cross
    if supervised and loss.requires_grad:
        loss.backward()
        if grad_tracker is not None:
            ep_idx = i // EPOCH + 1
            for name, p in net.named_parameters():
                if name not in grad_tracker and p.grad is not None and p.grad.abs().max().item() > 0:
                    grad_tracker[name] = ep_idx
        norm = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 1.0, error_if_nonfinite=True
        )
        if update:
            opt.step()
            net.ema(i / max(1, total - 1))
    else:
        norm = torch.tensor(0.0, device=loss.device)
    result = {k: v.detach() for k, v in m.items()}
    result.update(total=loss.detach(), grad_norm=norm, active=active)
    if diag:
        result.update(geometry(levels))
    return result


def checkpoint(path: Path, net, opt, i: int, sig, history, grad_tracker=None):
    temp = path.with_suffix(".tmp")
    torch.save(
        {
            "net": net.state_dict(),
            "opt": opt.state_dict(),
            "step": i,
            "signature": sig,
            "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(),
            "history": history,
            "grad_tracker": grad_tracker or {},
        },
        temp,
    )
    temp.replace(path)


def restore(path: Path, net, opt, sig):
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    assert tuple(ck["signature"]) == tuple(sig)
    net.load_state_dict(ck["net"])
    opt.load_state_dict(ck["opt"])
    for g in opt.param_groups:
        for p in g["params"]:
            p.requires_grad_(g["active"])
    torch.set_rng_state(ck["cpu"])
    torch.cuda.set_rng_state(ck["cuda"])
    return ck["step"], ck["history"], ck.get("grad_tracker", {})


def parameter_manifest(net: Predictor77, opt) -> list[dict]:
    group_by_id = {}
    for g in opt.param_groups:
        for p in g["params"]:
            group_by_id[id(p)] = (g["name"], g["peak"], g["start"])
    rows = []
    for name, p in net.named_parameters():
        gname, peak, start = group_by_id.get(id(p), ("teacher_frozen", 0.0, -1))
        rows.append(
            {
                "name": name,
                "shape": list(p.shape),
                "numel": int(p.numel()),
                "group": gname,
                "peak_lr": peak,
                "start_epoch_0idx": start,
                "initial_requires_grad": bool(p.requires_grad),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", choices=["0", "1"], default="0")
    parser.add_argument("--arm", choices=["u", "i", "f"], required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument(
        "--entry-mode",
        choices=["joint_observation_v1", "stage76_legacy"],
        default=ENTRY_MODE_DEFAULT,
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--bb-lr", type=float, default=3e-5)
    parser.add_argument("--head-lr", type=float, default=2e-4)
    parser.add_argument("--cache-size", type=int, default=20000)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not args.run or Path(args.run).name != args.run or args.run in (".", ".."):
        parser.error("invalid run name")
    gate_path = DEST / "gate0_verified.json"
    if not gate_path.exists():
        raise RuntimeError("Stage 77 Gate 0 is not verified yet")
    gate = json.loads(gate_path.read_bytes())
    if not gate.get("passed") or gate.get("code") != identity():
        raise RuntimeError("Current Stage 77 Gate 0 is not verified for this code")
    folder = DEST / args.run
    folder.mkdir(exist_ok=args.resume, parents=True)
    data = CachedData(cache_size=args.cache_size)
    net = create(args.arm, entry_mode=args.entry_mode)
    opt = make_opt(net, args.bb_lr, args.head_lr)
    total = args.epochs * EPOCH
    sig = (identity(), SHA, args.arm, args.entry_mode, total, args.bb_lr, args.head_lr)
    path = folder / "resume.pt"
    if args.resume:
        i, history, grad_tracker = restore(path, net, opt, sig)
    else:
        i, history, grad_tracker = 0, [], {}
        save(net, folder, 0, tag="ep00")
        write(
            folder,
            "config_snapshot",
            {
                "git_head": git_head(),
                "code_sha": identity(),
                "split_sha": SHA,
                "arm": args.arm,
                "entry_mode": args.entry_mode,
                "physics_version": net.head.physics_version,
                "epochs": args.epochs,
                "steps_per_epoch": EPOCH,
                "bb_lr": args.bb_lr,
                "head_lr": args.head_lr,
                "workers": args.workers,
                "cache_size": args.cache_size,
                "parameters": parameter_manifest(net, opt),
            },
        )
    probe_panel = frozen_panel()
    assert i % EPOCH == 0
    for epoch in range(i // EPOCH, args.epochs):
        start = time.perf_counter()
        sums = {}
        seen = {}
        torch.cuda.reset_peak_memory_stats()
        for pkg in batches(
            data, data.plan(epoch), epoch, args.workers, latent=epoch >= 5
        ):
            m = step(
                net,
                opt,
                pkg,
                i,
                total,
                diag=i % EPOCH == 0,
                grad_tracker=grad_tracker,
            )
            for k, v in m.items():
                sums[k] = sums.get(k, 0) + v
                seen[k] = seen.get(k, 0) + 1
            i += 1
        torch.cuda.synchronize()
        with torch.random.fork_rng(devices=[0]):
            onl_fix = fixed_probe(net.encoder, probe_panel)
            prev_tamp = net.teacher.teacher_amp
            net.teacher.teacher_amp = False
            ema_fix = fixed_probe(net.teacher, probe_panel)
            net.teacher.teacher_amp = prev_tamp
        row = {k: float(x) / seen[k] for k, x in sums.items()}
        row.update(
            seconds=time.perf_counter() - start,
            epoch=epoch + 1,
            step=i,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            weights=weights(i - 1, args.arm),
            online_fixed=onl_fix,
            ema_fixed=ema_fix,
        )
        history.append(row)
        print(json.dumps(row), flush=True)
        if epoch + 1 in (5, 16):
            save(net, folder, i, tag=f"ep{epoch + 1:02d}")
        if i == total:
            save(net, folder, i)
        checkpoint(path, net, opt, i, sig, history, grad_tracker)
        write(folder, "history", history)
        write(folder, "first_nonzero_grad_epoch", grad_tracker)
        write(
            folder,
            "status",
            dict(status="DONE" if i == total else "RUNNING", signature=sig, **row),
        )



if __name__ == "__main__":
    main()

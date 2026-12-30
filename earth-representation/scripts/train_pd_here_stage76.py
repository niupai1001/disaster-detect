"""Stage 76 matched single-source and observation arms."""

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
import json
import math
import random
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.extend([str(ROOT / "scripts"), str(ROOT / "src")])

import hashlib

from pd_here_stage75.split import frozen_panel
from pd_here_stage76 import DEST, SHA
from pd_here_stage76.batch import batches
from pd_here_stage76.data_eo30k import Data
from pd_here_stage76.export import save
from pd_here_stage76.model import Predictor76
from pd_here_stage76.objective import pair_losses, single_losses
from train_pd_here_stage75 import fixed_probe, geometry, write

EPOCH = 250


def make_opt(net, bb=3e-5, head=2e-4):
    entry = [*net.encoder.entry.parameters(), net.encoder.mask]
    backbone = [*net.encoder.layers.parameters(), *net.encoder.exits.parameters()]
    heads = [*net.readout.parameters(), *net.head.parameters()]
    groups = [
        {"params": ps, "lr": rate, "peak": rate, "start": start}
        for ps, rate, start in (
            (backbone, bb, 5),
            (entry, 0.3 * head, 1),
            (heads, head, 0),
        )
    ]
    return torch.optim.AdamW(groups, weight_decay=0.04, fused=True)


def schedule(opt, i, total):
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


def weights(i, arm):
    progress = (i + 1) / EPOCH
    ramp = lambda start, n: min(1.0, max(0.0, (progress - start) / n))
    return 0.25 * (ramp(1, 4) + ramp(5, 5)), 0.0 if arm == "u" else 0.5 * ramp(5, 5)


def identity():
    h = hashlib.sha256(SHA.encode())
    for f in [Path(__file__), *sorted((ROOT / "scripts/pd_here_stage76").glob("*.py"))]:
        h.update(f.read_bytes())
    return h.hexdigest()


def seed():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.manual_seed(73)
    random.seed(73)
    np.random.seed(73)


def create(arm):
    seed()
    return Predictor76(s=0.15, arm=arm).initialize().cuda().train()


def step(net, opt, pkg, i, total, update=True, diag=False):
    schedule(opt, i, total)
    opt.zero_grad(set_to_none=True)
    b, pair = pkg
    sf, cf = weights(i, net.arm)
    levels, deep, m, active = single_losses(net, b, sf > 0)
    if cf and pair and pair.records:
        m.update(pair_losses(net, pair, levels, deep))
    loss = (
        m["fine"]
        + 0.5 * m["deep"]
        + sf * m.get("self_f", 0)
        + cf * (m.get("cross_x", 0) + 0.5 * m.get("cross_f", 0))
    )
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        net.parameters(), 1.0, error_if_nonfinite=True
    )
    if update:
        opt.step()
        net.ema(i / max(1, total - 1))
    result = {k: v.detach() for k, v in m.items()}
    result.update(total=loss.detach(), grad_norm=norm, active=active)
    if diag:
        result.update(geometry(levels))
    return result


def checkpoint(path, net, opt, i, sig, history):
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
        },
        temp,
    )
    temp.replace(path)


def restore(path, net, opt, sig):
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    assert ck["signature"] == sig
    net.load_state_dict(ck["net"])
    opt.load_state_dict(ck["opt"])
    for g in opt.param_groups:
        for p in g["params"]:
            p.requires_grad_(g["active"])
    torch.set_rng_state(ck["cpu"])
    torch.cuda.set_rng_state(ck["cuda"])
    return ck["step"], ck["history"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", choices=["0", "1"], default="0")
    parser.add_argument("--arm", choices=["u", "i", "f"], required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--bb-lr", type=float, default=3e-5)
    parser.add_argument("--head-lr", type=float, default=2e-4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not args.run or Path(args.run).name != args.run or args.run in (".", ".."):
        parser.error("invalid run name")
    gate = json.loads((DEST / "gate0_verified.json").read_bytes())
    if not gate.get("passed") or gate["code"] != identity():
        raise RuntimeError("Current Stage76 Gate 0 is not verified")
    folder = DEST / args.run
    folder.mkdir(exist_ok=args.resume)
    data = Data()
    if data.empty != set(gate["loader"]["fail"]):
        raise RuntimeError("Empty-frame exclusions changed since gate")
    net = create(args.arm)
    opt = make_opt(net, args.bb_lr, args.head_lr)
    total = args.epochs * EPOCH
    sig = (identity(), SHA, args.arm, total, args.bb_lr, args.head_lr)
    path = folder / "resume.pt"
    i, history = restore(path, net, opt, sig) if args.resume else (0, [])
    if not i:
        save(net, folder, 0)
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
            m = step(net, opt, pkg, i, total, diag=i % EPOCH == 0)
            for k, v in m.items():
                sums[k] = sums.get(k, 0) + v
                seen[k] = seen.get(k, 0) + 1
            i += 1
        torch.cuda.synchronize()
        with torch.random.fork_rng(devices=[0]):
            onl_fix = fixed_probe(net.encoder, probe_panel)
            ema_fix = fixed_probe(net.teacher, probe_panel)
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
        checkpoint(path, net, opt, i, sig, history)
        write(folder, "history", history)
        write(
            folder,
            "status",
            dict(status="DONE" if i == total else "RUNNING", signature=sig, **row),
        )
        if epoch == 4 or i == total:
            save(net, folder, i)


if __name__ == "__main__":
    main()

"""Stage 75 matched single-source and observation arms."""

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

from pd_here_stage73.batch import (
    calibration,
    ensure_preloaded,
)
from pd_here_stage73c import Cursor
from pd_here_stage75 import DEST, SHA
from pd_here_stage75.batch import batches
from pd_here_stage75.export import save
from pd_here_stage75.model import Predictor75
from pd_here_stage75.objective import pair_losses, single_losses
from pd_here_stage75.split import digest, frozen_panel
from train_pd_here_stage73d import eval_entry_geometry

EPOCH = 109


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


@torch.no_grad()
def geometry(levels):
    stats = {}
    for i in (2, 3):
        x = levels[i].detach().float().flatten(0, 1)
        n = len(x)
        cos = float(
            (torch.nn.functional.normalize(x, dim=-1).sum(0).square().sum() - n)
            / (n * (n - 1))
        )
        stats[f"C{i}_mean_cos"] = cos
        stats[f"C{i}_channel_std"] = float(x.std(0).mean())
        if cos > 0.85:
            print(f"[COLLAPSE WARN] C{i} mean_cos={cos:.5f}", flush=True)
    return stats


@torch.no_grad()
def fixed_probe(encoder, p):
    """Same unmasked scenes every epoch, separate online and EMA measurements."""
    from pd_here_stage73.batch import peers, prepare
    from pd_here_stage73.diagnostics import erank

    b = prepare([peers(p, "s2_landsat", k)[0] for k in range(16)], 0, full=True)
    was_training = encoder.training
    encoder.eval()
    levels = encoder.pyramid(b.x, b.q, b.layouts)[0]
    encoder.train(was_training)
    stats = {}
    for lv in (2, 3):
        x = levels[lv].float()
        valid = (
            torch.nn.functional.avg_pool2d(
                b.q.any(2).float().mean(-1).view(-1, 1, 56, 56), 2**lv
            ).flatten(1)
            >= 0.8
        )
        z = torch.nn.functional.normalize(x, dim=-1) * valid[..., None]
        sums = z.sum(1)
        sizes = valid.sum(1).float()
        denom = sizes.sum().square() - sizes.square().sum()
        if denom <= 0:
            raise RuntimeError("Insufficient independent scenes in fixed diagnostic")
        stats[f"C{lv}_between_cos"] = float(
            (sums.sum(0).square().sum() - sums.square().sum()) / denom
        )
        stats[f"C{lv}_erank"] = float(erank(x[valid]))
        stats[f"C{lv}_std"] = float(x[valid].std(0).mean())
    return stats


def weights(i, arm):
    progress = (i + 1) / EPOCH
    ramp = lambda start, n: min(1.0, max(0.0, (progress - start) / n))
    return 0.25 * (ramp(1, 4) + ramp(5, 5)), 0.0 if arm == "u" else 0.5 * ramp(5, 5)


def step(net, opt, i, pkg, total, arm="u", log=False, *, update=True):
    schedule(opt, i, total)
    opt.zero_grad(set_to_none=True)
    b, pair = pkg
    sf, cf = weights(i, arm)
    levels, m, active = single_losses(net, b, sf > 0)
    loss = m["fine"] + 0.5 * m["deep"] + sf * m.get("self_f", 0)
    has_single = b.n_hidden > 0 if sf > 0 else b.n_active > 0
    if has_single:
        loss.backward()
    if pair and pair.records and not cf:
        # Match paired source exposure and stochastic-depth RNG without supervision.
        with torch.no_grad():
            a = pair.src
            net.encoder.pyramid(a.x, a.visible, a.layouts)
    if pair and pair.records and cf:
        # Repeated native cells share token indices. Use deterministic gather/scatter
        # gradients for this branch, including its backward pass.
        previous = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            extra = pair_losses(net, pair)
            if extra:
                (
                    cf * (extra.get("cross_x", 0) + 0.5 * extra.get("cross_f", 0))
                ).backward()
                m.update(extra)
        finally:
            torch.use_deterministic_algorithms(previous)
    if not has_single:
        raise ValueError("Missing self supervision on the matched stream")
    norm = torch.nn.utils.clip_grad_norm_(
        net.parameters(), 1.0, error_if_nonfinite=True
    )
    if update:
        opt.step()
        net.ema(i / max(1, total - 1))
    stats = {k: v.detach() for k, v in m.items()}
    stats.update(grad_norm=norm, active=active)
    info = {}
    if log:
        info = {
            "sf": sf,
            "cf": cf,
            "lr": [g["lr"] for g in opt.param_groups],
            **geometry(levels),
        }
    return stats, info


def write(folder, name, data):
    tmp = folder / (name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(folder / (name + ".json"))


def identity():
    import hashlib

    files = [
        Path(__file__),
        *sorted((ROOT / "scripts/pd_here_stage75").glob("*.py")),
    ]
    return hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()


LEGACY_CODE = "2a0916d479f80b911ad9cbb4644dfd38822f898fb4c90f68bc22d34dcdb00b38"


def checked_signature(ck):
    sig = ck["signature"]
    if len(sig) == 7 and sig[2] == LEGACY_CODE:
        sig = (*sig[:2], identity(), *sig[3:], "linear")
    if (
        len(sig) != 8
        or sig[:3] != (SHA, digest(), identity())
        or ck.get("cross_head", "linear") != sig[7]
    ):
        raise ValueError("Checkpoint, code or split mismatch")
    return sig


def benchmark(net, opt, p, mode, workers):
    """Same weights, same views, complete backward including eight paired pools. No updates."""
    import statistics
    import subprocess

    device = torch.cuda.get_device_properties(0)
    uuid = str(device.uuid)

    def sample_gpu():
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=uuid,utilization.gpu,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        return next(
            line
            for line in raw.splitlines()
            if uuid.lower().removeprefix("gpu-") in line.lower()
        )

    results = []
    refs = []
    choices = sorted({1, 2, 4, workers})
    rng = torch.cuda.get_rng_state()
    cpu_rng = torch.get_rng_state()
    for n in choices:
        # Reference includes the debug fill. Compare the faster kernels bit for bit.
        torch.utils.deterministic.fill_uninitialized_memory = n == 1
        torch.cuda.set_rng_state(rng)
        torch.set_rng_state(cpu_rng)
        torch.cuda.reset_peak_memory_stats()
        timings = []
        scenes = 0
        loads = [sample_gpu()]
        delta = 0.0
        loss_delta = grad_delta = 0.0
        start = time.perf_counter()
        probes = [
            net.encoder.entry.U,
            net.encoder.layers[-1].blocks[0].norm1.weight,
            net.head.physical.weight,
        ]
        # Include one real epoch boundary in the timed block.
        for j, pkg in enumerate(batches(p, range(1384, 1420), Cursor(p), n, True)):
            i = j + 1384
            stats, _ = step(net, opt, i, pkg, 1744, mode, update=False)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if j >= 4:
                timings.append(elapsed)
                scenes += len(pkg[0].views) + (len(pkg[1].src.views) if pkg[1] else 0)
                signature = torch.cat(
                    [
                        torch.stack([v.float() for v in stats.values()]),
                        *(x.grad.detach().flatten() for x in probes),
                    ]
                )
                if n == choices[0]:
                    refs.append(signature)
                else:
                    torch.testing.assert_close(signature, refs[j - 4], rtol=0, atol=0)
                    err = (signature - refs[j - 4]).abs()
                    loss_delta = max(loss_delta, float(err[: len(stats)].max()))
                    grad_delta = max(grad_delta, float(err[len(stats) :].max()))
                    delta = max(loss_delta, grad_delta)
            if j == 19:
                loads.append(sample_gpu())
            start = time.perf_counter()
        loads.append(sample_gpu())
        result = {
            "workers": n,
            "samples": len(timings),
            "mean_ms": 1000 * statistics.mean(timings),
            "median_ms": 1000 * statistics.median(timings),
            "stdev_ms": 1000 * statistics.pstdev(timings),
            "scenes_s": scenes / sum(timings),
            "est_epoch_s": 109 * statistics.mean(timings),
            "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
            "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "max_delta": delta,
            "loss_max_abs": loss_delta,
            "grad_max_abs": grad_delta,
            "debug_fill": n == 1,
            "gpu_samples": loads,
        }
        print("preflight", result, flush=True)
        if result["peak_gib"] >= 16 or torch.cuda.mem_get_info()[0] < 2 * 2**30:
            raise RuntimeError("Insufficient GPU headroom")
        results.append(result)
        if (
            n == choices[-1]
            and n < 8
            and result["est_epoch_s"] == min(r["est_epoch_s"] for r in results)
        ):
            choices.append(min(8, n * 2))
    opt.zero_grad(set_to_none=True)
    assert not opt.state
    torch.cuda.set_rng_state(rng)
    torch.set_rng_state(cpu_rng)
    torch.utils.deterministic.fill_uninitialized_memory = False
    best = min(results[1:], key=lambda r: r["est_epoch_s"])
    return {
        "device": uuid,
        "code": identity(),
        "mode": mode,
        "panel": SHA,
        "updates": 0,
        "selected": best,
        "trials": results,
    }


def restore(net, opt, ck, p):
    net.load_state_dict(ck["net"], strict=True)
    opt.load_state_dict(ck["opt"])
    for g in opt.param_groups:
        g.pop("active", None)
    torch.set_rng_state(ck["cpu"])
    torch.cuda.set_rng_state(ck["gpu"])
    cursor = Cursor(p)
    cursor.counts.update(ck["counts"])
    cursor.seen = {k: set(v) for k, v in ck["seen"].items()}
    return cursor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", choices=["0", "1"], required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--arm", choices=["u", "i", "f"], required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--bb-lr", type=float, default=3e-5)
    ap.add_argument("--head-lr", type=float, default=2e-4)
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--cross-head", choices=("linear", "film"), default="linear")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if (
        Path(args.run).name != args.run
        or args.run in ("", ".", "..")
        or args.epochs < 1
        or args.workers < 1
    ):
        ap.error("Invalid run name, worker count or epoch count")
    folder = DEST / args.run
    if args.resume and (args.preflight_only or not (folder / "resume.pt").is_file()):
        ap.error("Need an existing completed epoch checkpoint")
    folder.mkdir(parents=True, exist_ok=args.resume)
    status = {
        "run": args.run,
        "status": "RUNNING",
        "panel_sha": SHA,
        "split_sha": digest(),
        "config": vars(args),
        "seed": 73,
        "step": 0,
    }
    if args.resume:
        previous = json.loads((folder / "status.json").read_text())
        if previous["status"] == "COMPLETED":
            ap.error("Run already completed")
        status = previous
    else:
        write(folder, "status", status)
    try:
        train(args, folder, status)
    except BaseException as exc:
        status.update(status="FAILED", error=str(exc))
        write(folder, "status", status)
        raise


def train(args, folder, status):
    from collections import Counter

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.manual_seed(73)
    random.seed(73)
    np.random.seed(73)
    p = frozen_panel()
    assert len(p.single) == 3248
    net = (
        Predictor75(s=calibration(p), arm=args.arm, cross_head=args.cross_head)
        .cuda()
        .initialize()
        .train()
    )
    opt = make_opt(net, args.bb_lr, args.head_lr)
    total = args.epochs * EPOCH
    history = []
    ensure_preloaded(p)
    cursor = Cursor(p)
    begin = 0
    signature = (
        SHA,
        digest(),
        identity(),
        total,
        args.arm,
        args.bb_lr,
        args.head_lr,
        args.cross_head,
    )
    if args.resume:
        ck = torch.load(
            folder / "resume.pt", map_location="cpu", weights_only=True, mmap=True
        )
        if checked_signature(ck) != signature:
            raise ValueError("Panel, implementation or recipe changed")
        net.load_state_dict(ck["net"], strict=True)
        begin = ck["step"]
        history = ck["history"]
    verification = json.loads((DEST / "gate0_film_verified.json").read_bytes())
    if (
        not verification["passed"]
        or verification["code"] != identity()
        or verification["split_sha"] != digest()
    ):
        raise ValueError("Stage 75 gate or split mismatch")
    if (
        not args.resume
        and args.arm == "f"
        and args.cross_head == "film"
        and args.bb_lr == 3e-5
        and args.head_lr == 2e-4
        and verification["uuid"] == str(torch.cuda.get_device_properties(0).uuid)
    ):
        report = verification["preflight"]
    else:
        report = benchmark(net, opt, p, args.arm, args.workers)
    write(folder, "preflight", report)
    if args.preflight_only:
        status.update(status="PREFLIGHT_ONLY")
        write(folder, "status", status)
        return
    if args.resume:
        cursor = restore(net, opt, ck, p)
        del ck
    else:
        status["init_geometry"] = eval_entry_geometry(net.encoder, p)
        status["init_fixed"] = fixed_probe(net.encoder, p)
        save(net, folder, 0)
    status.update(
        status="RUNNING",
        step=begin,
        code=identity(),
        parent="stage74_clean_mod2 + 73B",
        schedule="matched Stage75 U/I/F",
        budget_steps=total,
    )
    status.pop("error", None)
    write(folder, "status", status)
    workers = report["selected"]["workers"]
    t = time.perf_counter()
    sums = {}
    counts = Counter()
    pools = Counter()
    for i, pkg in enumerate(
        batches(p, range(begin, total), cursor, workers, True), begin
    ):
        end = (i + 1) % EPOCH == 0
        stats, info = step(net, opt, i, pkg, total, args.arm, end)
        if not stats:
            counts["skipped"] += 1
        for k, value in stats.items():
            sums[k] = sums.get(k, 0) + value.float()
            counts[k] += 1
        pair = pkg[1]
        if pair:
            pools[pair.key + "_directions"] += len(pair.src.views)
            for level, rec in pair.records.items():
                pools[f"{pair.key}_cells_{level}"] += len(rec.parts["id"])
        if not end:
            continue
        ep = (i + 1) // EPOCH
        metrics = {k: float(v / counts[k]) for k, v in sums.items()}
        row = {
            "epoch": ep,
            "seconds": round(time.perf_counter() - t, 3),
            "counts": dict(counts),
            "pools": dict(pools),
            **metrics,
            **info,
        }
        row["online_fixed"] = fixed_probe(net.encoder, p)
        row["ema_fixed"] = fixed_probe(net.teacher, p)
        if ep in (1, 5, 10):
            save(net, folder / f"ep{ep:02d}", i + 1)
            if ep in (1, 5, 7):
                row["geometry"] = eval_entry_geometry(net.teacher, p)
        history.append(row)
        tmp = folder / "resume.tmp"
        torch.save(
            {
                "signature": signature,
                "cross_head": args.cross_head,
                "net": net.state_dict(),
                "opt": opt.state_dict(),
                "history": history,
                "step": i + 1,
                "counts": cursor.counts,
                "seen": {k: sorted(v) for k, v in cursor.seen.items()},
                "cpu": torch.get_rng_state(),
                "gpu": torch.cuda.get_rng_state(),
            },
            tmp,
        )
        tmp.replace(folder / "resume.pt")
        print(row, flush=True)
        write(folder, "history", history)
        status.update(step=i + 1, epoch=ep)
        write(folder, "status", status)
        sums, counts, pools = {}, Counter(), Counter()
        t = time.perf_counter()
    save(net, folder, total)
    status.update(status="COMPLETED", coverage=cursor.coverage())
    write(folder, "status", status)


if __name__ == "__main__":
    main()

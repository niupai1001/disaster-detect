"""Stage 73D training script (Arm A: s73_entry, Arm B: xband_entry; ~10-15s/epoch in BF16)."""

from __future__ import annotations

import asyncio  # noqa: F401
import os
import ssl  # noqa: F401
import sys
from pathlib import Path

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
import time
from functools import partial

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.extend([str(ROOT / "scripts"), str(ROOT / "src")])

from pd_here_stage73.batch import (
    _to_dev_bundle,
    build_step_cpu,
    calibration,
    ensure_preloaded,
    panel,
)
from pd_here_stage73.diagnostics import erank, fit_entry, legacy, mados, probe
from pd_here_stage73c import Cursor, Prefetch, pool_for, sample_view
from pd_here_stage73d import ARMS, DEST
from pd_here_stage73d.export import save
from pd_here_stage73d.model import Predictor73D
from pd_here_stage73d.objective import pair_losses, single_losses

WARM = 5 * 109
TOTAL = 80 * 109
J_RAMP = 10 * 109
Y_RAMP = 5 * 109


def make_opt(net: Predictor73D, bb=1e-4, head=2e-4):
    backbone = set(net.encoder.layers.parameters())
    bb_params = [p for p in net.encoder.layers.parameters() if p.requires_grad]
    head_params = [p for p in net.parameters() if p.requires_grad and p not in backbone]
    groups = [{"params": head_params, "lr": head}]
    if bb_params:
        groups.insert(0, {"params": bb_params, "lr": bb})
    return torch.optim.AdamW(groups, weight_decay=0.05, fused=torch.cuda.is_available())


def rates(i, bb=1e-4, head=2e-4, has_bb=True):
    if i < WARM:
        h = head * min(1.0, (i + 1) / 109)
        return (0.0, h) if has_bb else (h,)
    j = i - WARM
    if j < 218:
        return (bb * (j + 1) / 218, head)
    factor = 0.5 * (1.0 + math.cos(math.pi * (j - 217) / (TOTAL - WARM - 218)))
    return tuple(1e-6 + (peak - 1e-6) * factor for peak in (bb, head))


def grad_norm_shared(loss, params, retain=False):
    gs = torch.autograd.grad(loss, params, allow_unused=True, retain_graph=retain)
    sq = [g.detach().square().sum() for g in gs if g is not None]
    return float(torch.stack(sq).sum().sqrt()) if sq else 0.0


@torch.no_grad()
def eval_entry_geometry(encoder, p):
    """Fast MADOS entry -> block1 linear probe & dark rank gate."""
    from pd_here_stage73.batch import peers

    was_train = encoder.training
    encoder.eval()
    bands = peers(p, "s2_landsat", 0)[0].bands
    bank = {"train": [], "val": []}
    ranks, rms = [], []
    for split, x, y in mados():
        q = x.isfinite()
        h = encoder.tokens(x, q, [bands] * len(x))
        z = encoder.layers[0].blocks[0](h)
        h_f, z_f = h.flatten(1, 2), z.flatten(1, 2)
        valid = (y >= 0) & (y < 15)
        bank[split].append((h_f[valid].cpu(), z_f[valid].cpu(), y[valid].cpu()))
        if split == "val":
            rms.append(h_f.square().mean())
            dark = x.mean((2, 3)) < 0.08
            ranks.extend(erank(f[d]) for f, d in zip(h_f, dark) if d.sum() >= 128)
    tr, va = ([torch.cat(items).cuda() for items in zip(*bank[k])] for k in ("train", "val"))
    a, b = [probe((tr[j], tr[2]), (va[j], va[2])) for j in range(2)]
    if was_train:
        encoder.train()
    return {
        "entry_miou": round(a, 3),
        "block1_miou": round(b, 3),
        "gain_pp": round(b - a, 3),
        "rms": round(float(torch.stack(rms).mean().sqrt()), 4),
        "dark_rank": round(float(torch.tensor(ranks).median()), 3),
    }


def calibrate_scales(net: Predictor73D, p, s):
    """One-shot zero-update gradient-norm calibration on B2[-1] at unfreeze boundary."""
    shared = [p_ for p_ in net.encoder.layers[2].blocks[-1].parameters() if p_.requires_grad]
    pools = ["s2_landsat", "sync_sar", "sync_th", "gold"]
    sf_ratios, cx_ratios, cf_ratios = [], [], []
    drop_rng = getattr(net.encoder.entry, "drop_rng", None)
    state = drop_rng.get_state() if drop_rng is not None else None
    with torch.random.fork_rng(devices=[0]):
        for k_idx, key in enumerate(pools):
            pkg = build_step_cpu(
                p, WARM + k_idx, 30, key, 8, s, no_anchor=True, pin=False, view_sampler=sample_view
            )
            b = _to_dev_bundle(pkg.single, "cuda")
            levels = net.encoder.pyramid(b.x, b.visible, b.layouts, depth=4, prepared=b.entry_prep)[0]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=net.encoder.amp):
                p_maps = net.fpn(levels)
            lf, ld, lsf = single_losses(net, b, levels, p_maps, compute_self_f=True)
            g_p = grad_norm_shared(lf + 0.5 * ld, shared, retain=True)
            g_sf = grad_norm_shared(lsf, shared, retain=False)
            if g_sf > 1e-8 and g_p > 1e-8:
                sf_ratios.append(0.5 * g_p / g_sf)

            if pkg.pair is not None:
                _to_dev_bundle(pkg.pair.batch, "cuda")
                lcx, lcf = pair_losses(net, pkg.pair, compute_cross_f=True)
                if lcx is not None:
                    g_cx = grad_norm_shared(lcx, shared, retain=lcf is not None)
                    if g_cx > 1e-8 and g_p > 1e-8:
                        cx_ratios.append(0.5 * g_p / g_cx)
                if lcf is not None:
                    g_cf = grad_norm_shared(lcf, shared, retain=False)
                    if g_cf > 1e-8 and g_p > 1e-8:
                        cf_ratios.append(0.25 * g_p / g_cf)

    if state is not None:
        drop_rng.set_state(state)
    sf_scale = float(np.clip(np.median(sf_ratios), 0.1, 10.0)) if sf_ratios else 1.0
    cx_scale = float(np.clip(np.median(cx_ratios), 0.05, 5.0)) if cx_ratios else 0.25
    cf_scale = float(np.clip(np.median(cf_ratios), 0.05, 5.0)) if cf_ratios else 0.25
    print(
        f"[CALIBRATE] self_f={sf_scale:.4f}, cross_x={cx_scale:.4f}, cross_f={cf_scale:.4f}",
        flush=True,
    )
    return sf_scale, cx_scale, cf_scale


def step_73d(
    net: Predictor73D,
    opt,
    i: int,
    pkg,
    is_warm: bool,
    scales: tuple[float, float, float],
    use_pair: bool,
    bb=1e-4,
    head=2e-4,
    sync_stats=True,
):
    has_bb = len(opt.param_groups) == 2
    lrs = rates(i, bb, head, has_bb=has_bb)
    for group, val in zip(opt.param_groups, lrs):
        group["lr"] = val
    opt.zero_grad(set_to_none=True)

    b = pkg.single
    levels = net.encoder.pyramid(b.x, b.visible, b.layouts, depth=4, prepared=b.entry_prep)[0]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=net.encoder.amp):
        p_maps = net.fpn(levels)
    lf, ld, lsf = single_losses(net, b, levels, p_maps, compute_self_f=not is_warm)
    loss_p = lf + 0.5 * ld

    sf_scale, cx_scale, cf_scale = scales
    stats = {}
    if not is_warm and lsf is not None:
        sf_w = sf_scale * min(1.0, (i - WARM + 1) / J_RAMP)
        (loss_p + sf_w * lsf).backward()
        if sync_stats:
            stats.update(fine=float(lf.detach()), deep=float(ld.detach()), self_f=float(lsf.detach()), sf_w=round(sf_w, 4))
    else:
        loss_p.backward()
        if sync_stats:
            stats.update(fine=float(lf.detach()), deep=float(ld.detach()))

    if use_pair and pkg.pair is not None:
        ramp = min(1.0, (i - WARM + 1) / Y_RAMP)
        lcx, lcf = pair_losses(net, pkg.pair, compute_cross_f=True)
        pair_total = None
        if lcx is not None:
            cx_w = cx_scale * ramp
            pair_total = cx_w * lcx
            if sync_stats:
                stats.update(cross_x=float(lcx.detach()), cx_w=round(cx_w, 4))
        if lcf is not None:
            cf_w = cf_scale * ramp
            term = cf_w * lcf
            pair_total = term if pair_total is None else (pair_total + term)
            if sync_stats:
                stats.update(cross_f=float(lcf.detach()), cf_w=round(cf_w, 4))
        if pair_total is not None:
            pair_total.backward()

    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=sync_stats)
    opt.step()
    ema_m = net.ema(i / (TOTAL - 1))
    if sync_stats:
        stats["grad_norm"] = round(float(norm), 3)
        stats["ema"] = round(ema_m, 6)
        stats["bb_lr"] = lrs[0] if has_bb else 0.0
        stats["head_lr"] = lrs[-1]
    return stats


def save_resume(folder: Path, net: Predictor73D, cursor: Cursor, opt, step_id: int, scales: tuple):
    folder.mkdir(parents=True, exist_ok=True)
    drop = getattr(net.encoder.entry, "drop_rng", None)
    tmp = folder / "resume.tmp"
    torch.save(
        {
            "model": net.state_dict(),
            "recipe": net.recipe,
            "cursor": vars(cursor),
            "coverage": cursor.coverage(),
            "opt": opt.state_dict(),
            "step": step_id,
            "scales": scales,
            "drop": drop.get_state() if drop is not None else None,
            "rng": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(),
            "py": random.getstate(),
            "np": np.random.get_state(),
        },
        tmp,
    )
    tmp.replace(folder / "resume.pt")


def sha256_file(path: Path) -> str:
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, default=None)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--run", required=True)
    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=2e-4)
    parser.add_argument("--prefetch-workers", type=int, default=2)
    args = parser.parse_args()

    assert Path(args.run).name == args.run and args.run not in ("", ".", "..")
    folder = DEST / args.run
    if folder.exists():
        raise FileExistsError(folder)
    folder.mkdir(parents=True, exist_ok=False)

    torch.set_num_threads(4)
    torch.manual_seed(73)
    random.seed(73)
    np.random.seed(73)

    p = panel()
    s = calibration(p)
    net = Predictor73D(pretrained=True, entry_mode=args.arm, amp="bf16", s=s, drop=0.1).cuda()
    cursor = Cursor(p)

    # Identical Ridge entry alignment from 32 training scenes for BOTH Arm A and Arm B!
    with torch.random.fork_rng(devices=[0]):
        net.encoder.entry.eval()
        fit_entry(net.encoder.entry, legacy(68), p)
        net.encoder.entry.train()
        net.teacher.load_state_dict(net.encoder.state_dict())

    init_geo = eval_entry_geometry(net.encoder, p)
    print(f"[INIT GEOMETRY {args.arm}] {init_geo}", flush=True)

    ensure_preloaded(p)
    StepPrefetcher = partial(Prefetch, cursor=cursor, decouple=True)
    stop_step = args.epochs * 109
    _pool_for = partial(pool_for, p)
    history = []

    # Phase 1: 5-epoch frozen-backbone warmup (Steps 0..544)
    net.encoder.layers.requires_grad_(False)
    opt = make_opt(net, args.backbone_lr, args.head_lr)
    warm_end = min(WARM, stop_step)
    warm_spec = [(i, _pool_for(i)) for i in range(warm_end)]
    ep_t0 = time.perf_counter()
    with StepPrefetcher(
        p, warm_spec, s, count=30, pairs=8, no_anchor=True, workers=args.prefetch_workers, ahead=4
    ) as pre:
        for i, _k in warm_spec:
            log_now = (i % 20 == 0) or ((i + 1) % 109 == 0)
            st = step_73d(
                net, opt, i, pre.get(i), True, (0.0, 0.0, 0.0), False,
                args.backbone_lr, args.head_lr, sync_stats=log_now,
            )
            if i % 20 == 0:
                print(i, st, flush=True)
            if (i + 1) % 109 == 0:
                ep = (i + 1) // 109
                dt_s = round(time.perf_counter() - ep_t0, 2)
                row = {"epoch": ep, "step": i + 1, "seconds": dt_s, **st}
                history.append(row)
                print(f"ep {ep:02d}/{args.epochs} ({dt_s:.1f}s) {st}", flush=True)
                ep_t0 = time.perf_counter()

    ep5_geo = eval_entry_geometry(net.teacher, p)
    print(f"[EP05 WARMUP GEOMETRY {args.arm}] {ep5_geo}", flush=True)
    save(net, folder / "ep05", warm_end)
    save_resume(folder, net, cursor, opt, warm_end, (0.0, 0.0, 0.0))

    if stop_step <= WARM:
        return

    # Phase 2: Unfreeze backbone + one-shot gradient calibration + unified training
    net.encoder.layers.requires_grad_(True)
    scales = calibrate_scales(net, p, s)
    opt = make_opt(net, args.backbone_lr, args.head_lr)
    main_spec = [(i, _pool_for(i)) for i in range(warm_end, stop_step)]
    ep_t0 = time.perf_counter()
    with StepPrefetcher(
        p, main_spec, s, count=30, pairs=8, no_anchor=True, workers=args.prefetch_workers, ahead=4
    ) as pre:
        for i, _k in main_spec:
            log_now = (i % 20 == 0) or ((i + 1) % 109 == 0) or (i + 1 == stop_step)
            use_pair = (i % 4 == 0)
            st = step_73d(
                net, opt, i, pre.get(i), False, scales, use_pair,
                args.backbone_lr, args.head_lr, sync_stats=log_now,
            )
            if i % 20 == 0 or (i + 1 == stop_step):
                print(i, st, flush=True)
            if (i + 1) % 109 == 0 or (i + 1 == stop_step):
                ep = (i + 1) // 109
                dt_s = round(time.perf_counter() - ep_t0, 2)
                row = {"epoch": ep, "step": i + 1, "seconds": dt_s, **st}
                history.append(row)
                print(f"ep {ep:02d}/{args.epochs} ({dt_s:.1f}s) {st}", flush=True)
                ep_t0 = time.perf_counter()
                if ep in (10, 15) or (i + 1) == stop_step:
                    save(net, folder / f"ep{ep:02}", i + 1)
                if (i + 1) == stop_step:
                    save(net, folder, i + 1)
                    save_resume(folder, net, cursor, opt, i + 1, scales)

    (folder / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    status = {
        "status": "COMPLETED",
        "run": args.run,
        "arm": args.arm,
        "epochs": args.epochs,
        "step": stop_step,
        "scales": {"self_f": scales[0], "cross_x": scales[1], "cross_f": scales[2]},
        "init_geometry": init_geo,
        "ep05_geometry": ep5_geo,
        "median_epoch_s": round(float(np.median([r["seconds"] for r in history[5:]])), 2) if len(history) > 5 else None,
        "total_epoch_s": round(sum(r["seconds"] for r in history), 2),
        "ema_sha256": sha256_file(folder / "ema_last.pt"),
        "online_sha256": sha256_file(folder / "online_last.pt"),
    }
    (folder / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print("[TRAIN DONE]", json.dumps(status), flush=True)


if __name__ == "__main__":
    main()

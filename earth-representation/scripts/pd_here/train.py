"""Equal-budget shared objective, sampler and resumable loop."""

import argparse
import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F
from pd_here_stage75.split import frozen_panel
from pd_here_stage76.batch import pack, transfer
from pd_here_stage76.objective import (
    average,
    by_band,
    condition,
    group,
    reduce_sources,
    robust_response,
    scatter_band,
)
from pd_here_stage76.objective import (
    target as original_target,
)
from pd_here_stage77.model import Predictor77
from torch import nn
from train_pd_here_stage75 import geometry, write
from train_pd_here_stage77 import (
    EPOCH,
    checkpoint,
    git_head,
    parameter_manifest,
    restore,
    schedule,
    weights,
)

from . import DEST, SHA
from .data import CompactData
from .spec import STAGE76, RunSpec, build, config, groups, identity, save


def target(net, x, lst, sar, s):
    if net.spec.target_scale_mode == "balanced_v2":
        x = torch.where(sar, x / SAR_SCALE, x)
    return original_target(x, lst, sar, s)


SAR_SCALE = 0.07


def lengths(b):
    b.lengths = [len(v.bands) for v in b.views]
    return b.lengths


def encoder_args(net, views):
    if net.spec.entry_mode == "stage76_legacy":
        return {}
    return {
        "pitch": [v.pitch for v in views],
        "dates": [v.date for v in views],
        "windows": [v.window for v in views],
    }


class _SwinCore(nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.layers = enc.layers
        self.exits = enc.exits
        self.amp = enc.amp

    def forward(self, x):
        h = x.float()
        out = []
        for i in range(4):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                h = self.layers[i](h)
            h = h.float()
            out.append(self.exits[i](h.flatten(1, 2)))
        return tuple(out)


class _ReadoutCore(nn.Module):
    def __init__(self, ro):
        super().__init__()
        self.ro = ro

    def forward(self, c0, c1, c2, c3):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.ro((c0, c1, c2, c3))


class GraphAccel:
    """Zero-drift CUDA Graph accelerator for Swin student, readout, and EMA teacher."""

    def __init__(self, net: Predictor77):
        self.net = net
        self._stu_core = _SwinCore(net.encoder)
        self._tch_core = _SwinCore(net.teacher).eval()
        self._stu_graphs: dict[tuple[int, bool, bool], object] = {}
        self._stu_nograd_graphs: dict[int, tuple] = {}
        self._stu_phase: tuple[bool, bool] | None = None
        self._ro_graphs: dict[tuple[int, bool], object] = {}
        self._ro_phase: bool | None = None
        self._tch_graphs: dict[int, tuple] = {}
        self._tch_pool = torch.cuda.graphs.graph_pool_handle()
        dev = next(net.parameters()).device
        self.geos = {
            lv: torch.tensor([0.0, 0.0, float(lv + 2), float(lv + 2)], device=dev)
            for lv in (2, 3)
        }

    def _capture_rng(self):
        # Stage 76 Swin uses stochastic depth. Graph warmup must not advance
        # the stream used for the real forward or for a resumed next step.
        if self.net.spec.entry_mode == "stage76_legacy":
            return torch.random.fork_rng(devices=[next(self.net.parameters()).device])
        return nullcontext()

    def student_swin(self, h: torch.Tensor) -> list[torch.Tensor]:
        n = h.size(0)
        bb_grad = next(self.net.encoder.layers.parameters()).requires_grad
        h_grad = h.requires_grad
        phase = (h_grad, bb_grad)
        if self._stu_phase is not None and self._stu_phase != phase:
            self._stu_graphs.clear()
            self._stu_nograd_graphs.clear()
        self._stu_phase = phase
        if not h_grad and not bb_grad:
            rec = self._stu_nograd_graphs.get(n)
            if rec is None:
                xb = torch.zeros_like(h)
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with self._capture_rng(), torch.cuda.stream(s), torch.no_grad():
                    for _ in range(3):
                        _ = self._stu_core(xb)
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                # The frozen student graph is released before the first teacher
                # capture. Reusing its retired pool fails on the CUDA allocator.
                pool = (
                    None
                    if self.net.spec.entry_mode == "stage76_legacy"
                    else self._tch_pool
                )
                with torch.cuda.graph(g, pool=pool), torch.no_grad():
                    yb = self._stu_core(xb)
                rec = (g, xb, yb)
                self._stu_nograd_graphs[n] = rec
            g, xb, yb = rec
            xb.copy_(h)
            g.replay()
            return [y.clone() for y in yb]
        key = (n, h_grad, bb_grad)
        fn = self._stu_graphs.get(key)
        if fn is None:
            sx = torch.zeros_like(h, requires_grad=h_grad)
            with self._capture_rng():
                fn = torch.cuda.make_graphed_callables(
                    _SwinCore(self.net.encoder), (sx,)
                )
            self._stu_graphs[key] = fn
        return list(fn(h))

    def readout(self, levels: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        req = levels[0].requires_grad
        if self._ro_phase is not None and self._ro_phase != req:
            self._ro_graphs.clear()
        self._ro_phase = req
        key = (levels[0].size(0), req)
        fn = self._ro_graphs.get(key)
        if fn is None:
            s_in = tuple(
                torch.zeros_like(lv, requires_grad=lv.requires_grad) for lv in levels
            )
            fn = torch.cuda.make_graphed_callables(_ReadoutCore(self.net.readout), s_in)
            self._ro_graphs[key] = fn
        return fn(*levels)

    @torch.no_grad()
    def teacher_swin(self, h: torch.Tensor) -> list[torch.Tensor]:
        n = h.size(0)
        if n == 0 or n > 32:
            return list(self._tch_core(h))
        rec = self._tch_graphs.get(n)
        if rec is None:
            xb = torch.zeros_like(h)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    _ = self._tch_core(xb)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._tch_pool):
                yb = self._tch_core(xb)
            rec = (g, xb, yb)
            self._tch_graphs[n] = rec
        g, xb, yb = rec
        xb.copy_(h)
        g.replay()
        return [y.clone() for y in yb]


def single_losses(net, b, latent: bool, accel: GraphAccel | None = None):
    if accel is not None:
        h_tok = net.encoder.tokens(
            b.x,
            b.visible,
            b.layouts,
            prepared=lengths(b),
            **encoder_args(net, b.views),
        )
        levels = accel.student_swin(h_tok)
        fine_map, deep_map = accel.readout(levels)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            q = condition(net, b)
            fine = net.head.reconstruct(fine_map, q).float()
            deep = net.head.reconstruct(deep_map, q, True).float()
    else:
        levels = net.encoder.pyramid(
            b.x,
            b.visible,
            b.layouts,
            prepared=lengths(b),
            **encoder_args(net, b.views),
        )[0]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fine_map, deep_map = net.readout(levels)
            q = condition(net, b)
            fine = net.head.reconstruct(fine_map, q).float()
            deep = net.head.reconstruct(deep_map, q, True).float()
    meta = b.meta_c.to(b.x.device, non_blocking=True)
    dn, lst, sar = (meta[:, None, :, j, None].bool() for j in (13, 14, 15))
    hidden = b.q & ~b.visible
    legal = hidden & ~dn
    raw = b.x.masked_fill(~legal, 0)
    raw = torch.where(sar, raw.masked_fill(~sar, 0).sinh(), raw)
    radiance = ~meta[..., 12:16].bool().any(-1)[:, None, :, None]
    unit_scale = torch.where(radiance, 1.0, net.s_refl)
    y = target(net, raw, lst, sar, unit_scale)
    lf, mf = by_band(F.smooth_l1_loss(fine, y, beta=0.1, reduction="none"), legal)

    def tiles(x):
        return (
            x.view(len(x), 14, 4, 14, 4, -1)
            .permute(0, 1, 3, 5, 2, 4)
            .flatten(1, 2)
            .flatten(-2)
        )

    mass = legal.sum(-1)
    deep_y = target(net, tiles(raw.sum(-1) / mass.clamp_min(1)), lst, sar, unit_scale)
    weight = tiles(mass.float() / 16)
    ld, md = by_band(
        F.smooth_l1_loss(deep, deep_y, beta=0.1, reduction="none"),
        weight * (weight >= 0.5),
    )
    metrics = {"fine": reduce_sources(lf, mf), "deep": reduce_sources(ld, md)}
    active = mf | md
    if latent:
        with torch.no_grad():
            if accel is not None:
                th_tok = net.teacher.tokens(
                    b.x,
                    b.q,
                    b.layouts,
                    prepared=lengths(b),
                    **encoder_args(net, b.views),
                )
                teacher = accel.teacher_swin(th_tok)
            else:
                teacher = net.teacher.pyramid(
                    b.x,
                    b.q,
                    b.layouts,
                    prepared=lengths(b),
                    **encoder_args(net, b.views),
                )[0]
        terms = []
        for lv in (2, 3):
            support = hidden.any(2).float().mean(-1).reshape(-1, 1, 56, 56)
            coverage = F.avg_pool2d(support, 2**lv).flatten(1)
            metrics[f"C{lv}_coverage"] = (coverage > 0).float().mean()
            geo = (
                accel.geos[lv]
                if accel is not None
                else q.new_tensor([0, 0, lv + 2, lv + 2])
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = net.head.latent(
                    levels[lv], group(q, b.available), lv, geo
                ).float()
            tgt = F.layer_norm(teacher[lv], (pred.size(-1),))
            err = F.smooth_l1_loss(pred, tgt, reduction="none").mean(-1)
            terms.append(average(err, coverage, 1))
        value, mask = average(*(torch.stack(xs, 1) for xs in zip(*terms)), 1)
        metrics["self_f"] = reduce_sources(value, mask)
        active = active | mask
    return levels, deep_map, metrics, active.sum()


def huber_response(pred, target_values, idx, band, w, conditional, shape):
    """Stage 76 robust_response with only the conditional NLL replaced."""
    mu, _ = pred.unbind(-1)
    error = mu - target_values
    n, b = shape
    flat = idx * b + band

    def aggregate(x):
        return x.new_zeros(n * b).index_add_(0, flat, x)[flat]

    center = aggregate(error * w) / aggregate(w).clamp_min(1e-12)
    count = aggregate((w > 0).float())
    local = F.smooth_l1_loss(
        error - center, torch.zeros_like(error), beta=0.1, reduction="none"
    )
    absolute = F.smooth_l1_loss(mu, target_values, beta=0.1, reduction="none")
    return torch.where(conditional[idx], absolute + local * (count >= 8), absolute)


def pair_losses(
    net, pair, levels, deep_map, audit=None, accel: GraphAccel | None = None
):
    a, b = pair.src, pair.dst
    with torch.autocast("cuda", dtype=torch.bfloat16):
        q = condition(net, a, b)
    deep_map = deep_map.index_select(0, pair.index)
    metrics = {}
    if -1 in pair.records:
        rec = pair.records[-1]
        item = rec.parts
        row, i, j = item["id"].T
        field = rec.read(deep_map, 2)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = net.head.cross(field[row], q.float()[i, j], item["geo"]).float()
        meta = b.meta_c.to(q.device, non_blocking=True)[i, j]
        y = target(
            net,
            item["y"],
            meta[:, 14].bool(),
            meta[:, 15].bool(),
            torch.where(meta[:, 12:16].bool().any(-1), net.s_refl, 1.0),
        )
        if audit is not None:
            audit.response(net, pair, deep_map, q, pred, y)
        response = (
            huber_response
            if net.spec.cross_loss_mode == "huber_unc"
            else robust_response
        )
        err = response(pred, y, i, j, item["weight"], pair.uncertain, q.shape[:2])
        metrics["cross_x"] = reduce_sources(
            *scatter_band(err, item["weight"], i, j, *q.shape[:2])
        )
    if 2 in pair.records or 3 in pair.records:
        if accel is not None and audit is None:
            used_ids = getattr(pair, "used_latent_dst", None)
            if used_ids is None:
                u = set()
                for lv in (2, 3):
                    if lv in pair.records:
                        u.update(pair.records[lv].parts["id"][:, 1].tolist())
                used_ids = sorted(u)
            used_t = torch.tensor(used_ids, device=b.x.device)
            u_views = [b.views[k] for k in used_ids]
            u_bmax = max(len(v.bands) for v in u_views)
            u_layouts = [b.layouts[k][:u_bmax] for k in used_ids]
            with torch.no_grad():
                pt_tok = net.teacher.tokens(
                    b.x[used_t, :, :u_bmax],
                    b.q[used_t, :, :u_bmax],
                    u_layouts,
                    prepared=[len(v.bands) for v in u_views],
                    **encoder_args(net, u_views),
                )
                pt_sub = accel.teacher_swin(pt_tok)
            n_dst = len(b.views)
            teacher = {}
            for lv in (2, 3):
                if lv in pair.records:
                    full_t = pt_sub[lv].new_zeros(
                        (n_dst, pt_sub[lv].size(1), pt_sub[lv].size(2))
                    )
                    full_t[used_t] = pt_sub[lv]
                    teacher[lv] = full_t
        else:
            with torch.no_grad():
                teacher = net.teacher.pyramid(
                    b.x,
                    b.q,
                    b.layouts,
                    prepared=lengths(b),
                    **encoder_args(net, b.views),
                )[0]
        terms = []
        for lv in (2, 3):
            if lv not in pair.records:
                continue
            rec = pair.records[lv]
            item = rec.parts
            row, i, j = item["id"].T
            src = rec.read(levels[lv].index_select(0, pair.index), lv)[row]
            tgt = rec.read(teacher[lv], lv, 1)[row]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = net.head.latent(
                    src, group(q, b.available)[i], lv, item["geo"]
                ).float()
            err = F.smooth_l1_loss(
                pred, F.layer_norm(tgt, (tgt.size(-1),)), reduction="none"
            ).mean(-1)
            if audit is not None:
                audit.latent(pair, lv, i, err, item["weight"])
            terms.append(scatter_band(err, item["weight"], i, j, len(q), 1))
        metrics["cross_f"] = reduce_sources(
            *average(*(torch.stack(xs, 1) for xs in zip(*terms)), 1)
        )
    return metrics


def step(
    net: Predictor77,
    opt,
    pkg,
    i: int,
    total: int,
    update: bool = True,
    diag: bool = False,
    grad_tracker: dict[str, int] | None = None,
    accel: GraphAccel | None = None,
):
    schedule(opt, i, total)
    opt.zero_grad(set_to_none=True)
    b, pair = pkg
    sf, cf = weights(i, net.arm)
    if not net.spec.self_distill:
        sf = 0
    levels, deep, m, active = single_losses(net, b, sf > 0, accel=accel)
    has_cross = False
    if cf and pair and pair.records:
        pm = pair_losses(net, pair, levels, deep, accel=accel)
        m.update(pm)
        has_cross = bool(pm)
    loss = (
        m["fine"]
        + 0.5 * m["deep"]
        + sf * m.get("self_f", 0)
        + cf * (m.get("cross_x", 0) + 0.5 * m.get("cross_f", 0))
    )
    supervised = has_cross or (int(active.item()) > 0)
    if supervised and loss.requires_grad:
        loss.backward()
        if grad_tracker is not None:
            ep_idx = i // EPOCH + 1
            for name, p in net.named_parameters():
                if (
                    name not in grad_tracker
                    and p.grad is not None
                    and p.grad.abs().max().item() > 0
                ):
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


def _pack_cpu(data, rows, seed, latent, need_pair):
    if not need_pair:
        rows = [(a, []) for a, _ in rows]
    b, pair = pack(data, rows, seed, latent=latent)
    if pair is not None and (2 in pair.records or 3 in pair.records):
        used = set()
        for lv in (2, 3):
            if lv in pair.records:
                used.update(pair.records[lv].parts["id"][:, 1].tolist())
        pair.used_latent_dst = sorted(used)
    return b, pair


def lean_batches(
    data,
    plan,
    epoch,
    workers=4,
    bs=20,
    start=0,
    end=None,
    latent=True,
    need_pair=True,
):
    """Single-stream low-RAM prefetch iterator (zero pinned bloat, zero multi-stream VRAM creep)."""
    n_steps = end if end is not None else len(plan) // bs
    ahead = max(4, workers + 1)
    with ThreadPoolExecutor(workers) as pool:
        queue = deque()
        for i in range(start, n_steps):
            queue.append(
                pool.submit(
                    _pack_cpu,
                    data,
                    plan[i * bs : (i + 1) * bs],
                    epoch * 10000 + i + 76000,
                    latent,
                    need_pair,
                )
            )
            if len(queue) >= ahead:
                yield transfer(queue.popleft().result(), "cuda")
        while queue:
            yield transfer(queue.popleft().result(), "cuda")


@torch.no_grad()
def _fixed_probe_cached(encoder, probe_batch):
    """Identical to `train_pd_here_stage75.fixed_probe`, reusing the immutable 16-scene GPU batch."""
    from pd_here_stage73.diagnostics import erank

    b = probe_batch
    was_training = encoder.training
    encoder.eval()
    levels = encoder.pyramid(b.x, b.q, b.layouts)[0]
    encoder.train(was_training)
    stats = {}
    for lv in (2, 3):
        x = levels[lv].float()
        valid = (
            F.avg_pool2d(
                b.q.any(2).float().mean(-1).view(-1, 1, 56, 56), 2**lv
            ).flatten(1)
            >= 0.8
        )
        z = F.normalize(x, dim=-1) * valid[..., None]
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", choices=["0", "1"], default="0")
    parser.add_argument("--arm", choices=["u", "i", "f"], required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--bb-lr", type=float, default=3e-5)
    parser.add_argument("--head-lr", type=float, default=2e-4)
    parser.add_argument("--cache-size", type=int, default=20000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-self-distill", action="store_true")
    parser.add_argument("--preset", choices=["stage76", "stage78"], default="stage78")
    parser.add_argument(
        "--cross-loss", choices=["student_t", "huber_unc"], default="student_t"
    )
    args = parser.parse_args()
    if not args.run or Path(args.run).name != args.run or args.run in (".", ".."):
        parser.error("invalid run name")
    legacy76 = args.preset == "stage76"
    dest = DEST.parent / "stage76_p1" if legacy76 else DEST
    spec = replace(
        STAGE76 if legacy76 else RunSpec(),
        cross_loss_mode=args.cross_loss,
        arm=args.arm,
        self_distill=not args.no_self_distill,
        optim=(args.bb_lr, args.head_lr),
        budget=args.epochs * EPOCH,
    )
    gate_path = dest / "gate0_verified.json"
    if not gate_path.exists():
        raise RuntimeError("Preset Gate 0 is not verified yet")
    gate = json.loads(gate_path.read_bytes())
    if not gate.get("passed") or gate.get("code") != identity():
        raise RuntimeError("Current Preset Gate 0 is not verified for this code")
    if not args.run.startswith("s76_" if legacy76 else "s78_"):
        parser.error("run prefix must match preset")
    folder = dest / args.run
    folder.mkdir(exist_ok=args.resume, parents=True)
    data = CompactData(cache_size=args.cache_size)
    net = build(spec).cuda().train()
    opt = groups(net, spec)
    accel = GraphAccel(net)
    total = args.epochs * EPOCH
    sig = (identity(), SHA, config(spec))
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
                "spec": config(spec),
                "code_sha": identity(),
                "split_sha": SHA,
                "arm": args.arm,
                "entry_mode": spec.entry_mode,
                "physics_version": spec.physics_ver
                if legacy76
                else net.head.physics_version,
                "epochs": args.epochs,
                "steps_per_epoch": EPOCH,
                "bb_lr": args.bb_lr,
                "head_lr": args.head_lr,
                "workers": args.workers,
                "cache_size": args.cache_size,
                "parameters": parameter_manifest(net, opt),
            },
        )
    from pd_here_stage73.batch import peers as probe_peers
    from pd_here_stage73.batch import prepare as probe_prepare

    probe_panel = frozen_panel()
    probe_batch = probe_prepare(
        [probe_peers(probe_panel, "s2_landsat", k)[0] for k in range(16)],
        0,
        full=True,
    )
    del probe_panel
    assert i % EPOCH == 0
    for epoch in range(i // EPOCH, args.epochs):
        start = time.perf_counter()
        sums = {}
        seen = {}
        torch.cuda.reset_peak_memory_stats()
        for pkg in lean_batches(
            data,
            data.plan(epoch),
            epoch,
            args.workers,
            latent=epoch >= 5,
            need_pair=(args.arm != "u" and epoch >= 5),
        ):
            m = step(
                net,
                opt,
                pkg,
                i,
                total,
                diag=i % EPOCH == 0,
                grad_tracker=grad_tracker,
                accel=accel,
            )
            for k, v in m.items():
                sums[k] = sums.get(k, 0) + v
                seen[k] = seen.get(k, 0) + 1
            i += 1
        torch.cuda.synchronize()
        with torch.random.fork_rng(devices=[0]):
            onl_fix = _fixed_probe_cached(net.encoder, probe_batch)
            if legacy76:
                ema_fix = _fixed_probe_cached(net.teacher, probe_batch)
            else:
                prev_tamp = net.teacher.teacher_amp
                net.teacher.teacher_amp = False
                ema_fix = _fixed_probe_cached(net.teacher, probe_batch)
                net.teacher.teacher_amp = prev_tamp
        row = {k: float(x) / seen[k] for k, x in sums.items()}
        row.update(
            seconds=time.perf_counter() - start,
            epoch=epoch + 1,
            step=i,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            weights=weights(i - 1, args.arm)
            if spec.self_distill
            else (0.0, weights(i - 1, args.arm)[1]),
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

"""Isolated WSD loop. The parent v20 signature and artifacts remain read-only."""

import math
import os
import random
from pathlib import Path

import torch

from .. import runtime as base
from ..data import DEST, read, save, sha
from ..runtime import (
    BS,
    GraphAccel,
    Inputs,
    checkpoint,
    collapse_reason,
    decay_length,
    degraded,
    diagnose,
    export_encoder,
    finite_parameters,
    finite_record,
    fixed,
    frozen,
    optim,
    prefetch_batches,
    restore,
    schedule,
    unhealthy,
    warnings_for,
)
from .model_b import JointB


def signature_b():
    package = Path(__file__).parent
    return {
        p.name: sha(p)
        for p in [
            *sorted(package.glob("*.py")),
            package.parents[1] / "joint20b.py",
            package.parents[1] / "train_v20b.py",
        ]
    }


def require_b():
    assert (
        os.environ.get("CUDA_VISIBLE_DEVICES") == "1" and torch.cuda.device_count() == 1
    )
    g = base.require_gate19()
    audit = read(DEST / "preflight_v20b.json")
    assert (
        audit["passed"] is True
        and audit["updates"] == 0
        and audit["b_signature"] == signature_b()
    )
    assert (
        audit["signature"] == g["signature"] and audit["export_sha"] == g["export_sha"]
    )
    return g


def controller():
    return dict(base.controller(), lambda_c=0.05)


def weights(i, mode="route_b"):
    assert mode == "route_b"
    return base.weights(i, "u")[0], 0.5 * min(1, max(0, (i - 1000) / 499))


def cross_tick(i):
    return (1200 <= i <= 2000 and i % 25 == 0) or (2001 <= i < 12000 and i % 50 == 1)


def self_tick(i):
    return 999 <= i < 12000 and i % 50 == 1


def measure_b(net, m, state, i, ws, wc):
    out = base.measure19(net, m, state, i, ws, 0.0, 12000) if self_tick(i) else {}
    if cross_tick(i) and wc > 0:
        out["c"] = base.adjust19(
            state,
            i,
            base.all_layer_norms(net, m["single"]),
            base.all_layer_norms(net, m["xjepa"]),
            wc,
        )
    return out


def run(
    name,
    pair_mode="route_b",
    total_steps=14000,
    stop_at=None,
    decay_steps=None,
    seed=73,
    resume=False,
    **extra,
):
    from ..cache20 import preheat
    from ..sampling20 import Streams20

    if extra:
        raise ValueError(f"Unsupported arguments for v20: {sorted(extra)}")
    gate = require_b()
    assert name == "s79joint_v20b_route_b" and seed == 73
    assert (
        pair_mode == "route_b" and total_steps == 14000 and decay_steps in (None, 2000)
    )
    total = int(total_steps)
    decay = decay_length(total, decay_steps)
    end = total if stop_at is None else int(stop_at)
    assert 0 < end <= total and total > 2000
    args = dict(
        b_signature=signature_b(),
        arch="base",
        entry_mode="single",
        desc_mode="phys",
        pair_mode=pair_mode,
        seed=int(seed),
        execution="graph",
        total_steps=total,
        decay_steps=decay,
        support_sha=gate["support_sha"],
        sampling_sha=gate["sampling_sha"],
    )
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(args["seed"])
    random.seed(args["seed"])
    d = Inputs()
    d.contrast = pair_mode != "u"
    stats, bad = frozen()
    net = JointB().cuda().train()
    if not resume:
        gated = torch.load(
            DEST / "ema_0.pt", map_location="cpu", weights_only=True, mmap=True
        )
        assert gated["version"] == 20
        net.encoder.load_state_dict(gated["encoder"], strict=True)
        net.teacher.load_state_dict(gated["encoder"], strict=True)
        del gated
    opt = optim(net)
    schedule(opt, 0, total, decay)
    panel = fixed(d, stats, bad)
    net.monitor = dict(
        hash=panel.panel_hash,
        mode="phys",
        wide=False,
        base=diagnose(net.encoder, panel),
        epochs=[],
        controller=controller(),
        exposure={},
    )
    folder = DEST / name
    folder.mkdir(exist_ok=resume)
    path = folder / "resume.pt"
    i, h = restore(path, net, opt, args, False) if resume else (0, [])
    accel = GraphAccel(net, pair_size=20)

    def snap():
        export_encoder(net.teacher, folder / f"ema_{i}.pt", stats, i)
        checkpoint(folder / f"step_{i}.pt", net, opt, i, args, h)

    def extra_panels():
        from ..health import panel as make_panel

        return {
            p: diagnose(net.teacher, make_panel(d, stats, bad, p))
            for p in ("S1_SAR", "L8_TIRS")
        }

    def track():
        return {
            "step": i,
            "online": diagnose(net.encoder, panel),
            "ema": diagnose(net.teacher, panel),
        }

    def fail(reason):
        checkpoint(folder / "blocked.pt", net, opt, i, args, h)
        save(folder / "history.json", h)
        save(folder / "status.json", {"step": i, "total": total, "blocked": reason})
        raise RuntimeError(reason)

    if not resume:
        start = track()
        start["cos_warning"] = warnings_for(start["online"])
        start["ema_extra"] = extra_panels()
        if not finite_record(start) or not finite_parameters(net):
            fail("Nonfinite initialization")
        h.append(start)
        save(folder / "history.json", h)
        save(folder / "start_geometry.json", start)
        snap()
    span, rem = divmod(len(d.m["train"]), BS)
    if rem or not span:
        raise ValueError("Training sites must fill complete batches")
    streams = Streams20(
        d, read(DEST / "availability.json")["grid"], pair_mode != "u", args["seed"]
    )
    preheat(d, streams.grid, getattr(streams, "edges", set()))
    ctrl = net.monitor["controller"]
    counts = net.monitor["exposure"]
    try:
        while i < end:
            ep = i // span
            rows = streams.single(ep)
            tasks = [(j, j % span) for j in range(i, min(end, (ep + 1) * span))]
            pair_rows = {
                j: streams.pairs(j - 1001)
                for j, _ in tasks
                if pair_mode != "u" and j > 1000
            }
            for j, b in prefetch_batches(
                d,
                rows,
                stats,
                tasks,
                bs=BS,
                pair_rows=pair_rows,
                cross_fn=lambda j: pair_mode != "u" and weights(j, pair_mode)[1] > 0,
                cross_latent_fn=lambda j: False,
            ):
                assert i == j
                schedule(opt, i, total, decay)
                sf, cf = weights(i, pair_mode)
                ws = 2 * sf * ctrl["lambda_s"]
                wc = 2 * cf * ctrl["lambda_c"] if pair_mode != "u" else 0.0
                sample = self_tick(i) or cross_tick(i)
                diag_buf = None
                opt.zero_grad(set_to_none=True)
                m = net(b, ws, wc, None if sample else accel, diagnostic=diag_buf)
                diag = measure_b(net, m, ctrl, i, ws, wc) if sample else {}
                svar = {}
                for k in b.ids:
                    counts[k] = counts.get(k, 0) + 1
                if (
                    not finite_record(diag)
                    or not finite_record(svar)
                    or not torch.isfinite(
                        torch.stack([t.detach().float() for t in m.values()])
                    ).all()
                ):
                    fail("Nonfinite loss or gradient diagnostics")
                m["total"].backward()
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                with torch.no_grad():
                    torch._foreach_lerp_(
                        list(net.teacher.parameters()),
                        list(net.encoder.parameters()),
                        0.004 - 0.0015 * (1 - math.cos(math.pi * i / (total - 1))),
                    )
                if not finite_parameters(net):
                    fail("Nonfinite parameters")
                i += 1
                cov = b.xpair.coverage if hasattr(b, "xpair") else {}
                h.append(
                    dict(
                        step=i,
                        coverage=cov,
                        lambda_s=ws,
                        lambda_c=wc,
                        grad=diag,
                        spatial=svar,
                        **{k: float(z.detach()) for k, z in m.items()},
                    )
                )
                del m
                if i % span == 0 or i in (
                    100,
                    250,
                    500,
                    2000,
                    3000,
                    4000,
                    8000,
                    12000,
                    14000,
                    end,
                ):
                    h[-1].update(track(), sampling=streams.audit(counts))
                    if not finite_record(h[-1]):
                        fail("Nonfinite online or teacher diagnostics")
                    warn = warnings_for(h[-1]["online"])
                    h[-1]["cos_warning"] = warn
                    if i % span == 0 and warn and not net.monitor.get("warning_step"):
                        net.monitor["warning_step"] = i
                        checkpoint(folder / f"warn_{i}.pt", net, opt, i, args, h)
                    if i == 500:
                        h[-1]["prefix_cos_warning"] = warn
                        z = h[-1]["online"]
                        if not (
                            not unhealthy(z, net.monitor["base"], 2, False)
                            and not unhealthy(z, net.monitor["base"], 3, False)
                            and not any(
                                degraded(z, net.monitor["base"], lv) for lv in (2, 3)
                            )
                        ):
                            fail("Unhealthy online prefix before teacher sync")
                        h[-1]["ema_before_sync"] = h[-1]["ema"]
                        net.teacher.load_state_dict(
                            net.encoder.state_dict(), strict=True
                        )
                        h[-1]["ema"] = diagnose(net.teacher, panel)
                        h[-1]["teacher_synced"] = True
                    if i in (500, 2000, 4000, 8000, 14000, end):
                        h[-1]["ema_extra"] = extra_panels()
                        if not all(
                            math.isfinite(q)
                            for z in h[-1]["ema_extra"].values()
                            for q in z.values()
                        ):
                            fail("Nonfinite auxiliary diagnostics")
                    if not all(
                        math.isfinite(q)
                        for branch in ("online", "ema")
                        for q in h[-1][branch].values()
                    ):
                        fail("Nonfinite diagnostics")
                    if i % span == 0 and i - span >= 500:
                        net.monitor["epochs"].append(h[-1]["online"])
                        reason = collapse_reason(
                            net.monitor["epochs"], net.monitor["base"], False
                        )
                        if reason:
                            fail(reason)

                if i in (500, 2000, 4000, 8000, 12000, 14000, total):
                    snap()
                if i % 500 == 0 or i == end:
                    save(folder / "history.json", h)
                if i in (
                    500,
                    2000,
                    4000,
                    8000,
                    12000,
                    14000,
                    end,
                ):
                    checkpoint(path, net, opt, i, args, h)
            save(
                folder / "status.json",
                {"step": i, "total": total, "sampling": streams.audit(counts)},
            )
            print(i, h[-1], flush=True)
    finally:
        save(folder / "history.json", h)
    export_encoder(net.teacher, folder / "ema_last.pt", stats, i)

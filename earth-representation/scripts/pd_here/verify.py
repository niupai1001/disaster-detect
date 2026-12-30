"""Official readout plus a train-only channel conditioning diagnostic."""

import argparse
import gc
import hashlib
import json
import sys
import tempfile
import time
from collections import Counter
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from eo_scorecard.readout import extract_pyramid_native, train_eval_linear_readout
from pd_here_stage73.batch import peers, prepare
from pd_here_stage75.split import frozen_panel
from pd_here_stage76.batch import batches, pack, transfer
from pd_here_stage77.model import Predictor77
from train_pd_here_stage75 import write
from train_pd_here_stage77 import EPOCH, checkpoint, restore

from . import DEST, SHA
from .data import CompactData
from .spec import LEGACY, RunSpec, build, groups, identity, save
from .train import GraphAccel, lean_batches, lengths, pair_losses, single_losses, step


def extract_effective(encode, images, bands, dx, dy, **kwargs):
    h, w = images.shape[-2:]
    return extract_pyramid_native(
        encode, images, bands, dx * w / 224, dy * h / 224, **kwargs
    )


def paired_readout(*args, **kw):
    result = train_eval_linear_readout(*args, **kw)
    args = list(args)

    def normalize(sets):
        levels = [[] for _ in sets]
        for tensors in zip(*sets):
            sd, mu = torch.std_mean(tensors[0].cuda().float(), (0, 2, 3), keepdim=True)
            for out, x in zip(levels, tensors):
                out.append(((x.cuda().float() - mu) / sd.clamp_min(1e-5)).half().cpu())
        return levels

    args[0], args[2], args[4] = normalize(args[:6:2])
    keys = ("tr_feat_pre", "va_feat_pre", "te_feat_pre")
    if kw.get(keys[0]) is not None:
        kw.update(zip(keys, normalize([kw[k] for k in keys])))
    gc.collect()
    torch.cuda.empty_cache()
    result["standardized"] = train_eval_linear_readout(*args, **kw)
    gc.collect()
    torch.cuda.empty_cache()
    return result


def check_2_arbitrary_bands_and_empty(net: Predictor77) -> dict:
    """Section 8.1 #2: 1, 2, 4, 10, 224 bands + non-div-4 + padding + partial/all-empty + no-date + zero-sup step."""
    from stage77_verify import _synth_bands

    entry = net.encoder.entry
    net.encoder.eval()
    results = {}
    with torch.no_grad():
        for b_cnt, unit, hw in (
            (1, "lst", (64, 64)),
            (2, "gamma0", (64, 64)),
            (4, "dn", (65, 67)),  # non-divisible-by-4 test!
            (10, "reflectance", (224, 224)),
            (224, "reflectance", (64, 64)),
        ):
            bands = _synth_bands(b_cnt, unit)
            g = torch.Generator(device="cuda").manual_seed(7700 + b_cnt)
            x = torch.rand((1, b_cnt, hw[0], hw[1]), device="cuda", generator=g) * (
                30.0 if unit == "lst" else 0.5
            ) + (285.0 if unit == "lst" else 0.05)
            v = torch.ones_like(x, dtype=torch.bool)
            if b_cnt >= 4:
                v[:, -1] = False  # padded / empty band
                v[:, 0, :8, :8] = False  # partial invalid spatial region
            tok, ok, crop = entry.forward_grid(
                x, v, [bands], pitch=[10.0], dates=[None]
            )
            assert torch.isfinite(tok).all(), f"Non-finite for B={b_cnt}"
            assert crop["orig_h"] == hw[0] and crop["orig_w"] == hw[1]
            results[f"B{b_cnt}_{unit}_{hw[0]}x{hw[1]}"] = {
                "tokens_shape": list(tok.shape),
                "ok_frac": float(ok.float().mean()),
                "crop": crop,
            }

        # All-empty scene
        bands4 = _synth_bands(4, "reflectance")
        x0 = torch.zeros((1, 4, 32, 32), device="cuda")
        v0 = torch.zeros((1, 4, 32, 32), dtype=torch.bool, device="cuda")
        entry.capture = True
        tok0, ok0, _ = entry.forward_grid(x0, v0, [bands4], pitch=[10.0], dates=[None])
        entry.capture = False
        assert torch.isfinite(tok0).all() and not ok0.any()
        assert float(entry.last_trace["g_a"].abs().max()) == 0.0
        assert not bool(entry.last_trace["scene_ok"].any())
        results["all_empty_ok"] = True

    from .entry import plane as single_observation_plane

    dn = torch.tensor(
        [
            [0.0, 1.0, 2.0, 4.0, float("nan"), 9.0],
            [1.0, 1.0, 1.0, 1.0, 1.0, 2.0],
            [0.0, 1e-8, 2e-8, 3e-8, 4e-8, 5e-8],
            [0.0] * 6,
        ],
        device="cuda",
    )[None, :, None, :]
    valid = dn.isfinite()
    valid[0, 0, 0, -1] = False
    valid[0, -1] = False
    actual, _ = single_observation_plane(dn, valid, [_synth_bands(4, "dn")], entry.s)
    expected = torch.zeros_like(actual)
    for j in range(3):
        vals = dn[0, j][valid[0, j]]
        lo, mid, hi = torch.quantile(
            vals, torch.tensor([0.25, 0.5, 0.75], device="cuda")
        )
        expected[0, j][valid[0, j]] = ((vals - mid) / (hi - lo).clamp_min(1e-6)).asinh()
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    results["dn_quantile_max_abs"] = float((actual - expected).abs().max())

    # Zero-supervised batch must NOT update optimizer or EMA
    net_tmp = build(RunSpec()).cuda().train()
    opt_tmp = groups(net_tmp, net_tmp.spec)
    before_s = [p.detach().clone() for p in net_tmp.encoder.parameters()]
    before_t = [p.detach().clone() for p in net_tmp.teacher.parameters()]
    # Build a synthetic batch with 0 hidden pixels (visible == q) -> active == 0, no pair
    s2_b = _synth_bands(4, "reflectance")
    x_raw = torch.rand((2, 3136, 4, 16), device="cuda") * 0.3
    q_all = torch.ones((2, 3136, 4, 16), dtype=torch.bool, device="cuda")
    from types import SimpleNamespace

    from pd_here_stage68.data import view
    from pd_here_stage73.entry import metadata as physical_meta

    vs = [
        view(
            torch.rand(4, 224, 224) * 0.3,
            torch.ones(4, 224, 224, dtype=torch.bool),
            s2_b,
            10.0,
            10.0,
            None,
        )
        for _ in range(2)
    ]
    b_zero = SimpleNamespace(
        x=x_raw,
        q=q_all,
        visible=q_all,
        views=vs,
        layouts=[s2_b, s2_b],
        meta_c=physical_meta([s2_b, s2_b], "cuda"),
        available=q_all.any((1, 3)),
    )
    step(net_tmp, opt_tmp, (b_zero, None), i=0, total=4000, update=True)
    max_s = max(
        float((a - b).abs().max())
        for a, b in zip(before_s, net_tmp.encoder.parameters())
    )
    max_t = max(
        float((a - b).abs().max())
        for a, b in zip(before_t, net_tmp.teacher.parameters())
    )
    assert max_s == 0.0 and max_t == 0.0, (max_s, max_t)
    results["zero_supervised_no_update"] = {
        "student_max_diff": max_s,
        "teacher_max_diff": max_t,
    }
    del net_tmp, opt_tmp
    return results


def check_6_duplication_and_chunking(net: Predictor77, p) -> dict:
    """Section 8.1 #6: Weight-split duplication, auto-measure duplication, chunked vs unchunked fwd & grad."""
    s2_a, _ = peers(p, "s2_landsat", 0)
    b_s2 = prepare([s2_a], 0, device="cuda", full=True)
    entry = net.encoder.entry
    net.encoder.eval()
    with torch.no_grad():
        entry.capture = True
        tok0 = net.encoder.tokens(
            b_s2.x, b_s2.visible, b_s2.layouts, pitch=[s2_a.pitch], dates=[s2_a.date]
        )
        r0 = entry.last_trace["r"].clone()  # [1, B]
        entry.capture = False

        # Duplicate band 0 into 3 copies (k=3)
        dup_idx = torch.tensor(
            [0, 0, 0] + list(range(1, len(s2_a.bands))), device="cuda"
        )
        dup_bands = (s2_a.bands[0], s2_a.bands[0], s2_a.bands[0]) + s2_a.bands[1:]
        r_split = torch.cat(
            [r0[:, :1] / 3.0, r0[:, :1] / 3.0, r0[:, :1] / 3.0, r0[:, 1:]], dim=1
        )
        tok_split = net.encoder.tokens(
            b_s2.x[:, :, dup_idx],
            b_s2.visible[:, :, dup_idx],
            [dup_bands],
            pitch=[s2_a.pitch],
            dates=[s2_a.date],
            r_override=r_split,
        )
        tok_auto = net.encoder.tokens(
            b_s2.x[:, :, dup_idx],
            b_s2.visible[:, :, dup_idx],
            [dup_bands],
            pitch=[s2_a.pitch],
            dates=[s2_a.date],
        )

    # Chunked vs unchunked forward & gradient equivalence (FP32)
    net.encoder.train()
    old_amp = net.encoder.amp
    net.encoder.amp = False
    net.zero_grad(set_to_none=True)
    t_full = net.encoder.tokens(
        b_s2.x,
        b_s2.visible,
        b_s2.layouts,
        pitch=[s2_a.pitch],
        dates=[s2_a.date],
        spatial_chunk=0,
    )
    t_full.square().mean().backward()
    g_full = {
        k: v.grad.detach().clone()
        for k, v in entry.named_parameters()
        if v.grad is not None
    }

    net.zero_grad(set_to_none=True)
    t_chunk = net.encoder.tokens(
        b_s2.x,
        b_s2.visible,
        b_s2.layouts,
        pitch=[s2_a.pitch],
        dates=[s2_a.date],
        spatial_chunk=257,
    )
    t_chunk.square().mean().backward()
    g_chunk = {
        k: v.grad.detach().clone()
        for k, v in entry.named_parameters()
        if v.grad is not None
    }
    net.encoder.amp = old_amp
    net.encoder.eval()

    chunk_fwd = float((t_full.detach() - t_chunk.detach()).abs().max())
    chunk_grad = max(float((g_full[k] - g_chunk[k]).abs().max()) for k in g_full)

    return {
        "split": float((tok0 - tok_split).abs().max()),
        "auto": float((tok0 - tok_auto).abs().max()),
        "chunk": chunk_fwd,
        "grad": chunk_grad,
    }


def check_8_speed_memory_and_determinism(
    data: CompactData, workers: int = 4, n_steps: int = 16
) -> dict:
    """Section 8.1 #8: Worker determinism, resume determinism, GraphAccel parity, throughput & VRAM/RAM."""
    ep = 10
    rows = data.plan(ep)
    i = ep * EPOCH
    total = 16 * EPOCH
    net = build(RunSpec()).cuda().train()
    opt = groups(net, net.spec)
    accel = GraphAccel(net)
    state = torch.cuda.get_rng_state()
    cpu = torch.get_rng_state()

    def sample_grad():
        return torch.cat(
            [p.grad.detach().flatten() for p in net.parameters() if p.grad is not None]
        ).cpu()

    def sample_params():
        return torch.cat([p.detach().flatten() for p in net.parameters()]).cpu()

    # Verify GraphAccel exact parity vs eager step on core losses (fine/deep/self_f/cross_x == 0.0!)
    pkg0 = next(lean_batches(data, rows, ep, 1, end=1))
    torch.cuda.set_rng_state(state)
    torch.set_rng_state(cpu)
    st_eager = step(net, opt, pkg0, i, total, update=False, accel=None)
    # Prime graphs on dummy copy without mutating weights
    st_prime = step(net, opt, pkg0, i, total, update=False, accel=accel)
    del st_prime
    torch.cuda.set_rng_state(state)
    torch.set_rng_state(cpu)
    st_accel = step(net, opt, pkg0, i, total, update=False, accel=accel)
    accel_core_max = max(
        float(abs(st_eager[k] - st_accel[k]))
        for k in ("fine", "deep", "self_f", "cross_x")
        if k in st_eager
    )
    accel_cross_f_diff = (
        float(abs(st_eager["cross_f"] - st_accel["cross_f"]))
        if "cross_f" in st_eager
        else 0.0
    )
    assert accel_core_max == 0.0, accel_core_max
    assert accel_cross_f_diff < 1e-3, accel_cross_f_diff

    def once(w):
        torch.cuda.set_rng_state(state)
        torch.set_rng_state(cpu)
        pkg = next(lean_batches(data, rows, ep, w, end=1))
        st = step(net, opt, pkg, i, total, update=False, accel=accel)
        return st["total"], sample_grad()

    l1, g1 = once(1)
    l2, g2 = once(workers)

    # 3 warmup steps + checkpoint/resume bit-identity test (with GraphAccel!)
    for j, pkg in enumerate(lean_batches(data, rows, ep, workers, end=3)):
        step(net, opt, pkg, i + j, total, accel=accel)

    with tempfile.TemporaryDirectory() as td:
        ckp = Path(td) / "resume_test.pt"
        checkpoint(ckp, net, opt, i + 3, ("gate78",), [])

        def next_step():
            pkg = next(lean_batches(data, rows, ep, workers, start=3, end=4))
            m = step(net, opt, pkg, i + 3, total, accel=accel)
            return m["total"], sample_params()

        lr1, pr1 = next_step()
        assert restore(ckp, net, opt, ("gate78",))[0] == i + 3
        lr2, pr2 = next_step()

    # Timed real Phase 2 training steps (cold-disk vs warm-RAM cache!)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    cov = Counter()
    for j, pkg in enumerate(
        lean_batches(data, rows, ep, workers, start=4, end=4 + n_steps)
    ):
        m = step(net, opt, pkg, i + 4 + j, total, accel=accel)
        cov.update(m.keys())
    torch.cuda.synchronize()
    cold_elapsed = time.perf_counter() - t0
    train_peak_gib = torch.cuda.max_memory_allocated() / 2**30

    # Re-time exact same window with warm RAM cache (represents epochs 2..16!)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    for j, pkg in enumerate(
        lean_batches(data, rows, ep, workers, start=4, end=4 + n_steps)
    ):
        _ = step(net, opt, pkg, i + 4 + j, total, update=True, accel=accel)
    torch.cuda.synchronize()
    warm_elapsed = time.perf_counter() - t1

    # Inference timing on real dev batch (B_batch=20, 224x224)
    pkg_inf = next(lean_batches(data, rows, ep, workers, start=4, end=5))
    b_inf, _ = pkg_inf
    net.encoder.eval()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        t_inf0 = time.perf_counter()
        for _ in range(5):
            _ = net.encoder.pyramid(
                b_inf.x,
                b_inf.q,
                b_inf.layouts,
                pitch=[v.pitch for v in b_inf.views],
                dates=[v.date for v in b_inf.views],
                windows=[v.window for v in b_inf.views],
            )
        torch.cuda.synchronize()
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0 / 5.0
    inf_peak_gib = torch.cuda.max_memory_allocated() / 2**30

    # Synthetic 224-band hyperspectral (224x224) training & inference VRAM/time test (EnMAP stays sealed!)
    from stage77_verify import _synth_bands

    bands_224 = _synth_bands(224, "reflectance")
    x_224 = torch.rand((1, 224, 224, 224), device="cuda") * 0.4 + 0.05
    v_224 = torch.ones_like(x_224, dtype=torch.bool)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    net.encoder.eval()
    with torch.no_grad():
        th0 = time.perf_counter()
        tok224, _, _ = net.encoder.entry.forward_grid(
            x_224, v_224, [bands_224], pitch=[30.0], dates=["2023-06-15"]
        )
        torch.cuda.synchronize()
        h224_inf_ms = (time.perf_counter() - th0) * 1000.0
    h224_inf_gib = torch.cuda.max_memory_allocated() / 2**30
    assert torch.isfinite(tok224).all()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    net.encoder.train()
    net.zero_grad(set_to_none=True)
    th1 = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tok224_tr, _, _ = net.encoder.entry.forward_grid(
            x_224, v_224, [bands_224], pitch=[30.0], dates=["2023-06-15"]
        )
        tok224_tr.square().mean().backward()
    torch.cuda.synchronize()
    h224_tr_ms = (time.perf_counter() - th1) * 1000.0
    h224_tr_gib = torch.cuda.max_memory_allocated() / 2**30

    return {
        "workers": workers,
        "spatial_chunk_224": 256,
        "query_chunk": 64,
        "warm_groups_per_s": 20 * n_steps / warm_elapsed,
        "worker_loss_max_abs": float(abs(l1 - l2)),
        "worker_grad_max_abs": float((g1 - g2).abs().max()),
        "resume_loss_max_abs": float(abs(lr1 - lr2)),
        "resume_param_max_abs": float((pr1 - pr2).abs().max()),
        "accel_core_max_abs": accel_core_max,
        "accel_cross_f_bf16_diff": accel_cross_f_diff,
        "steps_timed": n_steps,
        "cold_step_s": cold_elapsed / n_steps,
        "cold_est_epoch_s": cold_elapsed * EPOCH / n_steps,
        "warm_step_s": warm_elapsed / n_steps,
        "warm_est_epoch_s": warm_elapsed * EPOCH / n_steps,
        "train_peak_gib": train_peak_gib,
        "infer_batch20_ms": inf_ms,
        "infer_peak_gib": inf_peak_gib,
        "synth_224band_224px_inf_ms": h224_inf_ms,
        "synth_224band_224px_inf_gib": h224_inf_gib,
        "synth_224band_224px_train_ms": h224_tr_ms,
        "synth_224band_224px_train_gib": h224_tr_gib,
        "coverage": dict(cov),
    }


def modality(net, data):
    plan = data.plan(15)
    report = {}
    net.eval()
    for key in [
        "S1_SAR",
        "S2_MSI",
        "L8_OLI",
        "L8_TIRS",
        "NAIP",
        "MODIS_43A4",
        "MODIS_AQUA",
        "OLCI_EFR",
    ]:
        rows = [
            (i, t)
            for i, t in plan
            if data.obs[i]["payload"] == key
            and (t or key in ("MODIS_43A4", "OLCI_EFR"))
        ][:6]
        b, p = transfer(pack(data, rows, 226000))
        levels, deep, metrics, _ = single_losses(net, b, True)
        if p:
            metrics.update(pair_losses(net, p, levels, deep))
        from pd_here_stage77.entry import unpack_224

        from .entry import plane

        x, q = plane(unpack_224(b.x), unpack_224(b.visible), b.layouts, 0.15)
        result = {"mean": float(x[q].mean()), "std": float(x[q].std())}
        for k, val in metrics.items():
            if k not in ("fine", "deep", "self_f", "cross_x"):
                continue
            g = torch.autograd.grad(
                val,
                net.encoder.entry.value_proj.weight,
                retain_graph=True,
                allow_unused=True,
            )[0]
            result[k] = [float(val.detach()), float(g.norm()) if g is not None else 0]
        report[key] = result
        del levels, deep, metrics
    return report


def gates(data):
    from stage77_verify import (
        check_1_direct_cnn_and_single_vector,
        check_3_permutation_and_vv_vh_binding,
        check_4_visibility_isolation,
        check_5_temporal_and_target_isolation,
    )

    net = build(RunSpec()).cuda()
    panel = frozen_panel()
    r = {}
    for fn in (
        check_1_direct_cnn_and_single_vector,
        check_2_arbitrary_bands_and_empty,
        check_3_permutation_and_vv_vh_binding,
        check_4_visibility_isolation,
        check_5_temporal_and_target_isolation,
        check_6_duplication_and_chunking,
    ):
        v = fn(net) if fn == check_2_arbitrary_bands_and_empty else fn(net, panel)
        r[fn.__name__] = v
        print(fn.__name__, v, flush=True)
    # Source calendar isolation must hold in both towers without a user mask.
    b, _ = next(batches(data, data.plan(10), 10, 1, end=1))
    r["time_abs"] = {}
    with torch.no_grad():
        for name, encoder, q in (
            ("online", net.encoder, b.visible),
            ("ema", net.teacher, b.q),
        ):
            encoder.eval()
            kwargs = {"pitch": [v.pitch for v in b.views]}
            z = encoder.tokens(b.x, q, b.layouts, **kwargs)
            dated = encoder.tokens(
                b.x,
                q,
                b.layouts,
                dates=["2026-01-01"] * len(q),
                windows=[16] * len(q),
                **kwargs,
            )
            r["time_abs"][name] = float((z - dated).abs().max())
            assert torch.equal(z, dated)
    r["modalities"] = modality(net, data)
    print(r["modalities"], flush=True)
    net.train()
    opt = groups(net, net.spec)
    for j, pkg in enumerate(batches(data, data.plan(10), 10, 4, end=2)):
        m = step(net, opt, pkg, 2500 + j, 4000)
    assert all(p.grad is None for p in net.teacher.parameters())
    r["grad"] = {
        g["name"]: sum(float(p.grad.norm()) for p in g["params"] if p.grad is not None)
        for g in opt.param_groups
    }
    assert min(r["grad"].values()) > 0
    r["entry_paths"] = {
        k: float(v.grad.norm())
        for k, v in net.encoder.entry.named_parameters()
        if v.grad is not None
    }
    for name in (
        "direction.weight",
        "value_proj.weight",
        "band_block.qkv.weight",
        "context.weight",
        "scene.band_conv.weight",
    ):
        assert r["entry_paths"][name] > 0, name
    assert {"fine", "deep", "cross_x", "cross_f", "self_f"} <= m.keys()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="0")
    ap.add_argument(
        "--part",
        choices=("all", "compare", "gates", "speed", "diagnostics", "finish", "export"),
        default="all",
    )
    args = ap.parse_args()
    DEST.mkdir(exist_ok=True, parents=True)
    if args.part in ("all", "export"):
        path = DEST / "ema_ep00.pt"
        if path.exists():
            from .spec import load_encoder

            enc, _ = load_encoder(path, "cpu")
            fresh = build(RunSpec()).teacher
            for k, v in fresh.state_dict().items():
                assert torch.equal(v, enc.state_dict()[k]), k
            del enc, fresh
        else:
            save(build(RunSpec()), DEST, 0)
    for part, fn in [
        ("compare", compare),
        ("gates", gates),
        ("speed", lambda data: check_8_speed_memory_and_determinism(data, n_steps=6)),
        ("diagnostics", lambda data: diagnostics()),
    ]:
        if args.part in (part, "all"):
            r = fn(CompactData())
            r["code"] = identity()
            write(DEST, part, r)
            print("done", part, flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    if args.part in ("finish", "all"):
        finish()


def errors(a, b):
    assert a.keys() == b.keys()
    diffs = []
    norms = []
    peak = 0.0
    for k, x in a.items():
        delta = (x - b[k]).float()
        peak = max(peak, float(delta.abs().max()))
        diffs.append(float(delta.norm()) ** 2)
        norms.append(float(x.float().norm()) ** 2)
    return [peak, (sum(diffs) / max(1e-30, sum(norms))) ** 0.5]


def compare(data):
    from types import SimpleNamespace

    import eval_stage77_h1 as prev
    import train_pd_here_stage77 as old
    from eo_scorecard.datasets import load_sen1floods11_s1
    from eval_eo_scorecard import FrozenEncoderAdapter
    from pd_here_stage77.export import load

    from . import OLD, h1
    from .physics import Axis

    ck = OLD / "ema_ep00.pt"
    frozen = load(ck, "cpu")[0].state_dict()
    ref = old.create("f")
    ref.encoder.load_state_dict(frozen)
    ref.teacher.load_state_dict(frozen)
    with patch.object(
        sys,
        "argv",
        [
            "eval_pd_here_stage68.py",
            "--arm",
            "paired_phys",
            "--gpu",
            "0",
            "--dry-check",
        ],
    ):
        import eval_pd_here_stage68 as ev
    import eval_pd_here_stage74 as bridge

    adapter = FrozenEncoderAdapter(ck, "stage77", bridge, ev)
    ds = load_sen1floods11_s1()
    z = ds["splits"]["train"]

    def smoke(ad, z=z, ds=ds):
        return extract_pyramid_native(
            ad.encode, z["x"][:2], ds["bands"], 10.0, 10.0, qa=z["qa"][:2]
        )

    expected = smoke(adapter)
    del adapter
    net = build(LEGACY).cuda()
    net.encoder.load_state_dict(frozen)
    with tempfile.TemporaryDirectory() as td:
        save(net, Path(td), 0)
        auto = FrozenEncoderAdapter(Path(td) / "online_ep00.pt", "auto", bridge, ev)
        score = max(float((x - y).abs().max()) for x, y in zip(expected, smoke(auto)))
    del auto, ds, z, smoke
    mini = SimpleNamespace(
        split={"h1": data.split["h1"][:2]},
        directions=data.directions,
        get=data.get,
        obs=data.obs,
        names=data.names,
        by_site=data.by_site,
        rel=data.rel,
    )
    torch.manual_seed(73)
    h0 = prev.evaluate(mini, ref.eval())
    torch.manual_seed(73)
    h = h1.evaluate(mini, net.eval())
    assert score == 0 and h0 == h and h["groups"]
    del net
    result = {"scorecard_abs": score, "h1_groups": list(h["groups"]), "h1_abs": 0}
    pkg = next(batches(data, data.plan(10), 10, 4, end=1))
    b = pkg[0]
    result["lengths"] = lengths(b)

    def trial(net, impl, fp32):
        opt = groups(net, LEGACY)
        net.train()
        trace = {}
        e = net.encoder.entry
        e.capture = True

        def capture(m, a, y):
            trace.update(
                {k: v for k, v in m.last_trace.items() if k != "scene_ok" and k != "ok"}
            )

        hooks = [e.register_forward_hook(capture)]
        for i, ex in enumerate(net.encoder.exits):

            def collect(m, a, y, i=i):
                trace[f"C{i}"] = y.detach()

            hooks.append(ex.register_forward_hook(collect))

        def desc(a, b, c):
            return e.physics(a, b, dates=c)

        with torch.no_grad():

            def actual_desc():
                if not getattr(e, "bucket", False):
                    return desc(
                        b.layouts, [v.pitch for v in b.views], [v.date for v in b.views]
                    )
                result = b.x.new_zeros(len(b.views), b.x.shape[2], 200)
                for size in sorted(set(lengths(b))):
                    ix = [i for i, v in enumerate(b.views) if len(v.bands) == size]
                    result[ix, :size] = desc(
                        [b.layouts[i][:size] for i in ix],
                        [b.views[i].pitch for i in ix],
                        [b.views[i].date for i in ix],
                    )
                return result

            trace["desc"] = actual_desc() * b.visible.any((1, 3))[..., None]
        torch.manual_seed(730)
        with (
            patch.object(torch, "autocast", lambda *a, **kw: nullcontext())
            if fp32
            else nullcontext()
        ):
            losses = impl(net, opt, pkg, 2500, 4000)
        for hook in hooks:
            hook.remove()
        e.capture = False
        trace["prefix"] = trace["prefix"] * b.visible.any((1, 3))[..., None]
        out = {k: {k: v.detach().float().cpu()} for k, v in trace.items()}
        out["loss"] = {
            k: v.detach().float().cpu()
            for k, v in losses.items()
            if k in ("fine", "deep", "self_f", "cross_x", "cross_f")
        }
        assert len(out["loss"]) == 5
        out["grad"] = {
            k: p.grad.cpu() for k, p in net.named_parameters() if p.grad is not None
        }
        for name, module in [
            ("online", net.encoder),
            ("ema", net.teacher),
            ("head", net.head),
            ("readout", net.readout),
        ]:
            out[name] = {k: p.detach().cpu() for k, p in module.named_parameters()}
        return out

    init = {k: v.cpu().clone() for k, v in ref.state_dict().items()}
    for precision in ("fp32", "bf16"):
        ref.load_state_dict(init)
        ref.cuda()
        baseline = trial(ref, old.step, precision == "fp32")
        ref.zero_grad(set_to_none=True)
        ref.cpu()
        for mode in ("dense", "bucket", "axes", "both"):
            net = build(replace(LEGACY, execution=mode), False).cuda()
            net.load_state_dict(init)
            case = trial(net, step, precision == "fp32")
            diff = {k: errors(v, case[k]) for k, v in baseline.items()}
            diff["terms"] = {
                k: float(abs(v - case["loss"][k])) for k, v in baseline["loss"].items()
            }
            if mode == "dense":
                assert all(v[0] == 0 for k, v in diff.items() if k != "terms"), diff
            print(precision, mode, diff["grad"], flush=True)
            result[precision + "_" + mode] = diff
            del case
            if precision == "bf16":
                opt = groups(net, net.spec)
                torch.cuda.reset_peak_memory_stats()

                def timed(fn, count):
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    for i in range(count):
                        fn(i)
                    torch.cuda.synchronize()
                    return (time.perf_counter() - start) * 1000 / count

                def run(i, net=net, opt=opt):
                    step(net, opt, pkg, 2501 + i, 4000)

                cold = timed(run, 1)
                hot = timed(run, 4)
                peak = torch.cuda.max_memory_allocated() / 2**30
                net.eval()
                with torch.no_grad():
                    inf = timed(
                        lambda i, net=net: net.encoder.pyramid(
                            b.x,
                            b.q,
                            b.layouts,
                            prepared=lengths(b),
                            pitch=[v.pitch for v in b.views],
                        ),
                        4,
                    )
                result[mode] = {
                    "first_ms": cold,
                    "warm_ms": hot,
                    "gib": peak,
                    "infer_ms": inf,
                    "axes": {
                        k: m.count
                        for k, m in net.encoder.entry.named_modules()
                        if isinstance(m, Axis)
                    },
                }
                del opt, run
            del net
        del baseline
    return result


@torch.no_grad()
def diagnostics():
    from eval_eo_scorecard import (
        FrozenEncoderAdapter,
        load_chesapeake_naip,
        load_pangaea_official,
        load_sen1floods11_s1,
    )

    with patch.object(
        sys,
        "argv",
        [
            "eval_pd_here_stage68.py",
            "--arm",
            "paired_phys",
            "--gpu",
            "0",
            "--dry-check",
        ],
    ):
        import eval_pd_here_stage68 as ev
    import eval_pd_here_stage74 as bridge

    from . import entry

    a = FrozenEncoderAdapter(DEST / "ema_ep00.pt", "auto", bridge, ev)
    e = a.enc.entry
    e.capture = True
    report = {}
    for name, i, j in [
        ("s1", 0, 1),
        ("hls", 3, 5),
        ("naip", 0, 2),
        ("sen1floods11_s2", 7, 9),
    ]:
        ds = (
            load_sen1floods11_s1()
            if name == "s1"
            else load_chesapeake_naip()
            if name == "naip"
            else load_pangaea_official(name, ev.pt)
        )

        def get(k, ds=ds):
            return torch.cat(
                [
                    z[k][torch.linspace(0, len(z[k]) - 1, n).long()]
                    for z, n in zip(
                        [ds["splits"][t] for t in ("train", "val")], (48, 24)
                    )
                ]
            )

        raw = get("x")
        dx = ds["dx"] * raw.size(-1) / 224
        x = F.interpolate(raw, 224, mode="bilinear").cuda()
        qa = (
            F.interpolate(get("qa").float(), 224).bool().cuda()
            if name == "s1"
            else None
        )

        def encode(k, x=x, ds=ds, dx=dx, qa=qa):
            return a.encode(
                x[k : k + 8], ds["bands"], dx, dx, None if qa is None else qa[k : k + 8]
            )

        features = []
        scenes = []
        for k in range(0, 72, 8):
            levels = encode(k)
            t = e.last_trace
            features.append([t["tokens"], *levels])
            scenes.append(t["g_a"])
        g = torch.cat(scenes)
        encode(0)
        w = e.last_trace["r"]
        original = entry.plane

        def perturb(
            s, original=original, i=i, j=j, w=w, features=features, encode=encode
        ):
            def fn(*args, **kw):
                v, q = original(*args, **kw)
                valid = q[:, i] & q[:, j]
                v[:, i] += valid * 0.001
                v[:, j] += (
                    valid
                    * 0.001
                    * s
                    * (w[:, i] / w[:, j].clamp_min(1e-8))[:, None, None]
                )
                return v, q

            with patch.object(entry, "plane", fn):
                encode(0)
            return (e.last_trace["tokens"] - features[0][0]).norm()

        res = {
            "nominal": ds["dx"],
            "effective": dx,
            "opposite_ratio": float(perturb(-1) / perturb(1)),
            "scene_cv": float(g.std(0).norm() / g.mean(0).norm()),
        }
        for l, vs in enumerate(zip(*features)):
            v = torch.cat(vs).float()
            spatial = v - v.mean(1, True)
            d = {
                "spatial": float(spatial.norm() / v.norm()),
                "cos": float(F.normalize(v, dim=-1).mean(1).square().sum(-1).mean()),
            }
            z = v.flatten(0, 1)[::5].double()
            z -= z.mean(0)
            c = z.T @ z
            d["participation"] = float(c.trace() ** 2 / c.square().sum())
            if name == "hls":
                side = int(v.size(1) ** 0.5)
                z = (
                    F.interpolate(
                        v.transpose(1, 2).reshape(len(x), -1, side, side),
                        56,
                        mode="bilinear",
                    )
                    .permute(0, 2, 3, 1)
                    .reshape(-1, v.size(-1))[::7]
                    .double()
                )
                b = F.avg_pool2d(x, 4)
                diff = b[:, i] - b[:, j]
                y = (
                    torch.stack([diff, diff / (b[:, i] + b[:, j] + 0.001)], -1)
                    .reshape(-1, 2)[::7]
                    .double()
                )
                n = 48 * 3136 // 7
                z = (z - z[:n].mean(0)) / z[:n].std(0).clamp_min(1e-6)
                y = y - y[:n].mean(0)
                h = z[:n]
                pred = z[n:] @ torch.linalg.solve(
                    h.T @ h / n
                    + 0.001 * h.size(1) * torch.eye(h.size(1), device="cuda"),
                    h.T @ y[:n] / n,
                )
                d["diff_nbr_r2"] = (
                    1 - (pred - y[n:]).square().mean(0) / y[n:].var(0)
                ).tolist()
            res[("TOK", "C0", "C1", "C2", "C3")[l]] = d
        report[name] = res
        print(name, res, flush=True)
        del ds, features, get, encode, perturb
    return report


def finish():
    code = identity()
    parts = {}
    for part in ("compare", "gates", "speed", "diagnostics"):
        r = json.loads((DEST / (part + ".json")).read_bytes())
        assert r["code"] == code, part
        parts[part] = r
    c = parts["compare"]
    g = parts["gates"]
    d = parts["diagnostics"]
    s = parts["speed"]
    assert c["scorecard_abs"] == c["h1_abs"] == 0
    assert max(g["check_6_duplication_and_chunking"].values()) < 1e-5
    pol = g["check_3_permutation_and_vv_vh_binding"]
    assert max(pol["s2_perm_max_abs"], pol["s1_sync_perm_tok_max_abs"]) < 1e-5
    assert min(pol[k]["tokens"] for k in ("s1_content_swap_rel", "s1_pol_swap_rel")) > 0
    assert min(g["grad"].values()) > 0
    assert max(s[k] for k in s if k.endswith("_max_abs")) == 0
    assert s["train_peak_gib"] < 20 and s["synth_224band_224px_train_gib"] < 24
    assert min(v["opposite_ratio"] for k, v in d.items() if k != "code") >= 0.8
    for loss in ("fine", "deep"):
        ratio = g["modalities"]["S1_SAR"][loss][1] / g["modalities"]["S2_MSI"][loss][1]
        assert 0.1 < ratio < 10, ratio
    for mode in ("dense", "bucket", "axes", "both"):
        c[mode]["speedup"] = c["dense"]["warm_ms"] / c[mode]["warm_ms"]
        x = c["fp32_" + mode]
        c[mode]["fp32_pass"] = (
            max(
                x[k][0]
                for k in (
                    "desc",
                    "r",
                    "g_a",
                    "prefix",
                    "tokens",
                    "C0",
                    "C1",
                    "C2",
                    "C3",
                    "loss",
                )
            )
            < 1e-5
            and x["grad"][0] < 1e-4
        )
    assert c["dense"]["fp32_pass"]
    path = DEST / "ema_ep00.pt"
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    write(
        DEST,
        "gate0_verified",
        dict(
            passed=True,
            code=code,
            ep00_sha256=sha,
            split_sha=SHA,
            execution="dense",
            device=torch.cuda.get_device_name(),
            **parts,
        ),
    )
    print("Gate 0", sha)

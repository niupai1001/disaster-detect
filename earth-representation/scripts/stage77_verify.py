"""Stage 77 complete Section 8.1 technical verification, speed/acceleration benchmark, and Gate 0 check."""

from __future__ import annotations

import argparse
import asyncio  # noqa: F401
import hashlib
import json
import os
import ssl  # noqa: F401
import sys
import tempfile
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.extend([str(ROOT / "scripts"), str(ROOT / "src")])

from eo_unified_prediction_v1.physics import Descriptor
from pd_here_stage68.data import Band, evidence, radar, sensor
from pd_here_stage73.batch import peers, prepare
from pd_here_stage73c import sample_view
from pd_here_stage75.split import frozen_panel
from pd_here_stage76.batch import batches
from pd_here_stage76.objective import robust_response as robust76
from pd_here_stage77 import DEST, ENTRY_MODE_DEFAULT, SHA
from pd_here_stage77.data import CachedData
from pd_here_stage77.entry import sampling_measure
from pd_here_stage77.export import load, save
from pd_here_stage77.model import Predictor77
from pd_here_stage77.objective import robust_response as robust77
from pd_here_stage77.objective import single_losses
from train_pd_here_stage75 import fixed_probe, write
from train_pd_here_stage77 import (
    EPOCH,
    checkpoint,
    create,
    identity,
    make_opt,
    restore,
    step,
)


def _synth_bands(n_bands: int, unit: str = "reflectance") -> tuple:
    if n_bands == 1:
        return (Band(sensor(10.895, 0.59, 100.0), "lst"),)
    if n_bands == 2 and unit == "gamma0":
        return radar()
    waves = torch.linspace(0.45, 2.35, n_bands).tolist()
    return tuple(Band(sensor(w, 0.02, 10.0), unit) for w in waves)


def check_1_direct_cnn_and_single_vector(net: Predictor77, p) -> dict:
    """Section 8.1 #1: Hook first CNN input; confirm full-res single-plane input & single g_A per view."""
    s2_a, _ = peers(p, "s2_landsat", 0)
    b_s2 = prepare([s2_a], 0, device="cuda", full=True)
    hook_in_shapes = []
    g_shapes = []
    h1 = net.encoder.entry.scene.band_conv.register_forward_hook(
        lambda m, inp, out: hook_in_shapes.append(list(inp[0].shape))
    )
    h2 = net.encoder.entry.scene.register_forward_hook(
        lambda m, inp, out: g_shapes.append(list(out[0].shape))
    )
    with torch.no_grad():
        net.encoder.eval()
        _ = net.encoder.tokens(
            b_s2.x, b_s2.visible, b_s2.layouts, pitch=[s2_a.pitch], dates=[s2_a.date]
        )
    h1.remove()
    h2.remove()
    assert len(hook_in_shapes) == 1 and hook_in_shapes[0] == [len(s2_a.bands), 1, 224, 224], hook_in_shapes
    assert g_shapes == [[1, 64]], g_shapes
    return {
        "band_conv_input_shape": hook_in_shapes[0],
        "scene_vector_shape": g_shapes[0],
        "passed": True,
    }


def check_2_arbitrary_bands_and_empty(net: Predictor77) -> dict:
    """Section 8.1 #2: 1, 2, 4, 10, 224 bands + non-div-4 + padding + partial/all-empty + no-date + zero-sup step."""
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

    from pd_here_stage77.entry import single_observation_plane
    dn = torch.tensor([[0., 1., 2., 4., float("nan"), 9.], [1.,1.,1.,1.,1.,2.],
                       [0.,1e-8,2e-8,3e-8,4e-8,5e-8], [0.]*6],device="cuda")[None,:,None,:]
    valid = dn.isfinite()
    valid[0,0,0,-1] = False
    valid[0,-1] = False
    actual, _ = single_observation_plane(dn, valid, [_synth_bands(4,"dn")], entry.s)
    expected = torch.zeros_like(actual)
    for j in range(3):
        vals = dn[0,j][valid[0,j]]
        lo, mid, hi = torch.quantile(vals, torch.tensor([.25,.5,.75],device="cuda"))
        expected[0,j][valid[0,j]] = ((vals-mid)/(hi-lo).clamp_min(1e-6)).asinh()
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    results["dn_quantile_max_abs"] = float((actual-expected).abs().max())

    # Zero-supervised batch must NOT update optimizer or EMA
    net_tmp = create("f")
    opt_tmp = make_opt(net_tmp)
    before_s = [p.detach().clone() for p in net_tmp.encoder.parameters()]
    before_t = [p.detach().clone() for p in net_tmp.teacher.parameters()]
    # Build a synthetic batch with 0 hidden pixels (visible == q) -> active == 0, no pair
    s2_b = _synth_bands(4, "reflectance")
    x_raw = torch.rand((2, 3136, 4, 16), device="cuda") * 0.3
    q_all = torch.ones((2, 3136, 4, 16), dtype=torch.bool, device="cuda")
    from types import SimpleNamespace
    from pd_here_stage68.data import view
    from pd_here_stage73.entry import metadata as physical_meta

    vs = [view(torch.rand(4, 224, 224) * 0.3, torch.ones(4, 224, 224, dtype=torch.bool), s2_b, 10.0, 10.0, None) for _ in range(2)]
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
    max_s = max(float((a - b).abs().max()) for a, b in zip(before_s, net_tmp.encoder.parameters()))
    max_t = max(float((a - b).abs().max()) for a, b in zip(before_t, net_tmp.teacher.parameters()))
    assert max_s == 0.0 and max_t == 0.0, (max_s, max_t)
    results["zero_supervised_no_update"] = {"student_max_diff": max_s, "teacher_max_diff": max_t}
    del net_tmp, opt_tmp
    return results


def check_3_permutation_and_vv_vh_binding(net: Predictor77, p) -> dict:
    """Section 8.1 #3: Band order invariance + VV/VH content swap vs polarization swap sensitivity."""
    s2_a, _ = peers(p, "s2_landsat", 0)
    b_s2 = prepare([s2_a], 0, device="cuda", full=True)
    net.encoder.eval()
    with torch.no_grad():
        tok0 = net.encoder.tokens(
            b_s2.x, b_s2.visible, b_s2.layouts, pitch=[s2_a.pitch], dates=[s2_a.date]
        )
        rev = torch.arange(len(s2_a.bands) - 1, -1, -1, device="cuda")
        tok_rev = net.encoder.tokens(
            b_s2.x[:, :, rev],
            b_s2.visible[:, :, rev],
            [s2_a.bands[::-1]],
            pitch=[s2_a.pitch],
            dates=[s2_a.date],
        )
        perm_max = float((tok0 - tok_rev).abs().max())

        # Distinct VV vs VH synthetic radar image (strong realistic difference: VV bright, VH structured contrast)
        s1_bands = radar()
        s1_swapped_bands = (s1_bands[1], s1_bands[0])
        g = torch.Generator(device="cuda").manual_seed(7711)
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, 224, device="cuda"),
            torch.linspace(-1, 1, 224, device="cuda"),
            indexing="ij",
        )
        vv = (0.35 + 0.25 * torch.sin(5 * xx) + 0.05 * torch.randn((224, 224), device="cuda", generator=g)).clamp_min(0.01).asinh()
        vh = (0.06 + 0.04 * torch.cos(7 * yy) + 0.01 * torch.randn((224, 224), device="cuda", generator=g)).clamp_min(0.005).asinh()
        x_s1 = torch.stack([vv, vh], dim=0).unsqueeze(0)  # [1, 2, 224, 224]
        v_s1 = torch.ones_like(x_s1, dtype=torch.bool)
        from pd_here_vnext.data import pack as pack_grid

        xp = pack_grid(x_s1)
        qp = pack_grid(v_s1)
        xp_swap = xp[:, :, [1, 0]]

        def run_s1(x_in, bands_in):
            net.encoder.entry.capture = True
            obs, integ = [], []
            h_obs = net.encoder.entry.band_block.register_forward_pre_hook(lambda m, args: obs.append(args[0].detach()))
            h_int = net.encoder.entry.out_proj.register_forward_pre_hook(lambda m, args: integ.append(args[0].detach()))
            lvs = net.encoder.pyramid(
                x_in, qp, [bands_in], depth=4, pitch=[10.0], dates=["2023-06-15"]
            )[0]
            tr = dict(net.encoder.entry.last_trace)
            net.encoder.entry.capture = False
            h_obs.remove()
            h_int.remove()
            return tr["prefix"], tr["tokens"], lvs[0], lvs[3], torch.cat(obs), torch.cat(integ)

        pref0, tok_s1_0, c0_0, c3_0, obs_0, int_0 = run_s1(xp, s1_bands)
        # Case A: swap BOTH content AND attributes (sync permutation -> invariant!)
        _, tok_sync, c0_sync, c3_sync, obs_sync, int_sync = run_s1(xp_swap, s1_swapped_bands)
        # Case B: swap ONLY content, keep attributes fixed (must change!)
        _, tok_cswap, c0_cswap, c3_cswap, obs_cswap, int_cswap = run_s1(xp_swap, s1_bands)
        # Case C: swap ONLY polarization attributes, keep content fixed (must change!)
        pref_pswap, tok_pswap, c0_pswap, c3_pswap, obs_pswap, int_pswap = run_s1(xp, s1_swapped_bands)

        def rel_diff(a, b):
            return float((a - b).norm() / a.norm().clamp_min(1e-12))

        pol_prefix_cos = float(F.cosine_similarity(pref0[0, 0:1], pref0[0, 1:2]))
        return {
            "s2_perm_max_abs": perm_max,
            "s1_sync_perm_tok_max_abs": float((tok_s1_0 - tok_sync).abs().max()),
            "s1_vv_vh_prefix_cos": pol_prefix_cos,
            "s1_content_swap_rel": {
                "tokens": rel_diff(tok_s1_0, tok_cswap),
                "obs": rel_diff(obs_0, obs_cswap), "integral": rel_diff(int_0, int_cswap),
                "C0": rel_diff(c0_0, c0_cswap),
                "C3": rel_diff(c3_0, c3_cswap),
            },
            "s1_pol_swap_rel": {
                "prefix": rel_diff(pref0, pref_pswap),
                "tokens": rel_diff(tok_s1_0, tok_pswap),
                "obs": rel_diff(obs_0, obs_pswap), "integral": rel_diff(int_0, int_pswap),
                "C0": rel_diff(c0_0, c0_pswap),
                "C3": rel_diff(c3_0, c3_pswap),
            },
        }


def check_4_visibility_isolation(net: Predictor77, p) -> dict:
    """Section 8.1 #4: Hidden NaN/extreme pixels & hidden metadata values must cause 0.0 change."""
    s2_a, _ = peers(p, "s2_landsat", 0)
    b_m = prepare([s2_a], 73, device="cuda", view_sampler=sample_view)
    net.encoder.eval()
    with torch.no_grad():
        entry = net.encoder.entry
        entry.capture = True
        traces = []
        def record(module, args, out):
            traces.append(tuple(module.last_trace[k] for k in ("g_a", "prefix")))
        hook = entry.register_forward_hook(record)
        x_nan = b_m.x.masked_fill(~b_m.visible, float("nan"))
        x_huge = b_m.x.masked_fill(~b_m.visible, 1e9)
        t0 = net.encoder.tokens(b_m.x, b_m.visible, b_m.layouts, pitch=[s2_a.pitch], dates=[s2_a.date])
        t_nan = net.encoder.tokens(x_nan, b_m.visible, b_m.layouts, pitch=[s2_a.pitch], dates=[s2_a.date])
        t_huge = net.encoder.tokens(x_huge, b_m.visible, b_m.layouts, pitch=[s2_a.pitch], dates=[s2_a.date])

        # Hidden metadata isolation: mask E, S, T, grid -> alter ground truth wavelength, GSD, pitch, date!
        b_len = len(s2_a.bands)
        mask_all_hidden = {
            k: torch.zeros((1, b_len), dtype=torch.bool, device="cuda")
            for k in ("E", "S", "T", "M", "grid")
        }
        alt_bands = tuple(Band(sensor(1.23 + 0.1 * j, 0.05, 99.0), "lst") for j in range(b_len))
        t_m0 = net.encoder.tokens(
            b_m.x, b_m.visible, [s2_a.bands], pitch=[10.0], dates=["2021-03-15"], mask=mask_all_hidden
        )
        t_m1 = net.encoder.tokens(
            b_m.x, b_m.visible, [alt_bands], pitch=[500.0], dates=["2025-11-20"], mask=mask_all_hidden
        )
        # Also mask T only -> changing date must give 0.0 diff
        mask_t_only = {"T": torch.zeros((1, b_len), dtype=torch.bool, device="cuda")}
        t_t0 = net.encoder.tokens(
            b_m.x, b_m.visible, [s2_a.bands], pitch=[10.0], dates=["2021-03-15"], mask=mask_t_only
        )
        t_t1 = net.encoder.tokens(
            b_m.x, b_m.visible, [s2_a.bands], pitch=[10.0], dates=["2025-11-20"], mask=mask_t_only
        )
    res = {
        "hidden_scene_prefix_max_abs": max(float((a-b).abs().max()) for i,j in ((0,1),(0,2),(3,4),(5,6)) for a,b in zip(traces[i],traces[j])),
        "hidden_nan_max_abs": float((t0 - t_nan).abs().max()),
        "hidden_extreme_max_abs": float((t0 - t_huge).abs().max()),
        "hidden_all_meta_max_abs": float((t_m0 - t_m1).abs().max()),
        "hidden_t_only_max_abs": float((t_t0 - t_t1).abs().max()),
    }
    hook.remove()
    entry.capture = False
    assert all(v == 0.0 for v in res.values()), res
    return res


def check_5_temporal_and_target_isolation(net: Predictor77, p) -> dict:
    """Section 8.1 #5: Temporal continuity (same, cross-year, +5d, +6mo, unknown) & target isolation."""
    s2_a, l8_a = peers(p, "s2_landsat", 0)
    desc = net.encoder.entry.physics
    bands = [s2_a.bands[:1]]
    net.eval()
    with torch.no_grad():
        dates = [
            "2023-12-31",
            "2023-12-31",  # same day
            "2024-01-01",  # cross-year adjacent (+1d)
            "2024-01-05",  # +5 days from Dec 31
            "2024-07-01",  # ~6 months
            None,          # unknown date
        ]
        vecs = [desc(bands, [10.0], dates=[d])[0, 0, 128:192] for d in dates]
        t_report = {
            "same_day_l2": float((vecs[0] - vecs[1]).norm()),
            "cross_year_1d_l2": float((vecs[0] - vecs[2]).norm()),
            "plus_5d_l2": float((vecs[0] - vecs[3]).norm()),
            "plus_6mo_l2": float((vecs[0] - vecs[4]).norm()),
            "known_vs_unknown_l2": float((vecs[0] - vecs[5]).norm()),
        }
        assert t_report["same_day_l2"] == 0.0
        assert t_report["cross_year_1d_l2"] < t_report["plus_5d_l2"] < t_report["plus_6mo_l2"]
        assert t_report["known_vs_unknown_l2"] >= 1.0

        # Target isolation: changing target date/image never changes student features,
        # and changing target pixel values never changes pre-supervision predictions!
        data = CachedData()
        # Pick one real paired row
        row = next(r for r in data.plan(10) if r[1])
        a_id, [(b_id, rid)] = row
        from pd_here_stage76.batch import pack, transfer
        from pd_here_stage77.objective import condition

        pkg1 = transfer(pack(data, [(a_id, [(b_id, rid)])], 0, full=True), "cuda")
        b1, pair1 = pkg1
        lv1 = net.encoder.pyramid(
            b1.x, b1.visible, b1.layouts,
            pitch=[v.pitch for v in b1.views],
            dates=[v.date for v in b1.views],
            windows=[v.window for v in b1.views],
        )[0]
        # Pure student call with no targets at all
        pkg0 = transfer(pack(data, [(a_id, [])], 0, full=True), "cuda")
        b0, _ = pkg0
        lv0 = net.encoder.pyramid(
            b0.x, b0.visible, b0.layouts,
            pitch=[v.pitch for v in b0.views],
            dates=[v.date for v in b0.views],
            windows=[v.window for v in b0.views],
        )[0]
        student_iso = max(float((x - y).abs().max()) for x, y in zip(lv1, lv0))

        # Replacing target pixel content y leaves pre-supervision prediction bit-identical
        dm1 = net.readout(lv1, deep_only=True)
        q1 = condition(net, pair1.src, pair1.dst)
        rec = pair1.records[-1]
        item = rec.parts
        row_i, ii, jj = item["id"].T
        pred1 = net.head.cross(rec.read(dm1.index_select(0, pair1.index), 2)[row_i], q1[ii, jj], item["geo"])
        pair1.dst.x = pair1.dst.x * 0.0 + 999.0
        q2 = condition(net, pair1.src, pair1.dst)
        pred2 = net.head.cross(rec.read(dm1.index_select(0, pair1.index), 2)[row_i], q2[ii, jj], item["geo"])
        pred_iso = float((pred1 - pred2).abs().max())
        assert student_iso == 0.0 and pred_iso == 0.0
    return {
        "temporal": t_report,
        "student_target_isolation_max_abs": student_iso,
        "pred_target_content_isolation_max_abs": pred_iso,
    }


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
        dup_idx = torch.tensor([0, 0, 0] + list(range(1, len(s2_a.bands))), device="cuda")
        dup_bands = (s2_a.bands[0], s2_a.bands[0], s2_a.bands[0]) + s2_a.bands[1:]
        r_split = torch.cat([r0[:, :1] / 3.0, r0[:, :1] / 3.0, r0[:, :1] / 3.0, r0[:, 1:]], dim=1)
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
        b_s2.x, b_s2.visible, b_s2.layouts, pitch=[s2_a.pitch], dates=[s2_a.date], spatial_chunk=0
    )
    t_full.square().mean().backward()
    g_full = {k: v.grad.detach().clone() for k, v in entry.named_parameters() if v.grad is not None}

    net.zero_grad(set_to_none=True)
    t_chunk = net.encoder.tokens(
        b_s2.x, b_s2.visible, b_s2.layouts, pitch=[s2_a.pitch], dates=[s2_a.date], spatial_chunk=257
    )
    t_chunk.square().mean().backward()
    g_chunk = {k: v.grad.detach().clone() for k, v in entry.named_parameters() if v.grad is not None}
    net.encoder.amp = old_amp
    net.encoder.eval()

    chunk_fwd = float((t_full.detach() - t_chunk.detach()).abs().max())
    chunk_grad = max(float((g_full[k] - g_chunk[k]).abs().max()) for k in g_full)

    # Verify split-first-layer MLP matches explicit [prefix || local] concatenation in FP32 AND report BF16 diff!
    with torch.no_grad():
        from pd_here_stage77.entry import patchify4_pad, single_observation_plane, unpack_224

        xg, qg = unpack_224(b_s2.x), unpack_224(b_s2.visible)
        x_p, v_p = single_observation_plane(xg, qg, b_s2.layouts, entry.s)
        po = entry.physics.forward_v2_detailed(b_s2.layouts, [s2_a.pitch], dates=[s2_a.date])
        r_m = sampling_measure(po["e_srf"], po["known_e"], po["same_mech"], v_p.any((2, 3)))
        g_a, sok = entry.scene(x_p, v_p, r_m)
        pref = entry._build_prefix(po, g_a.float(), sok)
        xp, vp, _ = patchify4_pad(x_p, v_p)
        loc = entry.value_proj(xp[:, :64]) + entry.mask_proj((~vp[:, :64]).float())
        explicit_in = torch.cat([pref[:, None].expand(-1, 64, -1, -1), loc], dim=-1)
        out_explicit = entry.mlp_fc2(F.gelu(entry.mlp_fc1(explicit_in)))
        p_proj = F.linear(pref, entry.mlp_fc1.weight[:, :192])
        h_proj = F.linear(loc, entry.mlp_fc1.weight[:, 192:], entry.mlp_fc1.bias)
        out_split = entry.mlp_fc2(F.gelu(p_proj[:, None] + h_proj))
        split_vs_explicit = float((out_explicit - out_split).abs().max())
        # Report BF16 vs FP32 entry token difference
        with torch.autocast("cuda", dtype=torch.bfloat16):
            t_bf16 = net.encoder.entry(b_s2.x, b_s2.visible, b_s2.layouts, pitch=[s2_a.pitch], dates=[s2_a.date])[0]
        bf16_diff = float((tok0.flatten(1, 2) - t_bf16).abs().max())

    return {
        "dup_weight_split_max_abs": float((tok0 - tok_split).abs().max()),
        "dup_auto_measure_max_abs": float((tok0 - tok_auto).abs().max()),
        "chunk_vs_full_fwd_max_abs": chunk_fwd,
        "chunk_vs_full_grad_max_abs": chunk_grad,
        "split_vs_explicit_concat_fp32_max_abs": split_vs_explicit,
        "entry_bf16_vs_fp32_max_abs": bf16_diff,
    }


def check_7_training_replay_grads_and_export(data: CachedData, p) -> dict:
    """Section 8.1 #7: Exact Stage 76 loss replay, teacher zero-grad, all entry grad paths, multi-target reuse, export."""
    # 1. Loss function bit-identity vs Stage 76 on synthetic pred/y/w/conditional
    g = torch.Generator(device="cuda").manual_seed(7722)
    pred = torch.randn((512, 2), device="cuda", generator=g)
    y = torch.randn((512,), device="cuda", generator=g)
    idx = torch.randint(0, 4, (512,), device="cuda", generator=g)
    band = torch.randint(0, 3, (512,), device="cuda", generator=g)
    w = torch.rand((512,), device="cuda", generator=g)
    cond = torch.tensor([True, False, True, False], device="cuda")
    loss_diff = float((robust76(pred, y, idx, band, w, cond, (4, 3)) - robust77(pred, y, idx, band, w, cond, (4, 3))).abs().max())
    assert loss_diff == 0.0

    # 2. Full Phase 2 steps: step 0 updates zero-init attention residual `out`;
    # step 1 verifies teacher has ZERO grad and ALL entry paths (including band_attn_qkv) have non-zero grad!
    net = create("f")
    opt = make_opt(net)
    rows = data.plan(10)
    pkg0, pkg1 = list(batches(data, rows, 10, workers=4, end=2))
    # Count how many times entry is called for one multi-target batch (student once + teacher single + teacher cross)
    token_calls = []
    h = net.encoder.entry.register_forward_hook(lambda m, inp, out: token_calls.append(len(inp[0])))
    stats0 = step(net, opt, pkg0, i=10 * EPOCH, total=16 * EPOCH, update=True)
    stats = step(net, opt, pkg1, i=10 * EPOCH + 1, total=16 * EPOCH, update=False)
    h.remove()
    assert token_calls == [20, 20] and pkg1[1].index.unique().numel() < pkg1[1].index.numel()
    # Replay each legacy loss with identical input features, including teacher targets.
    from unittest.mock import patch
    import pd_here_stage76.objective as old
    import pd_here_stage77.objective as new
    b, pair = pkg1
    net.eval()
    with torch.no_grad():
        def replay(module):
            lv, deep, metrics, _ = module.single_losses(net, b, True)
            metrics.update(module.pair_losses(net, pair, lv, deep))
            return metrics
        ref = replay(new)
        student, teacher = net.encoder.pyramid, net.teacher.pyramid
        def wrapped(fn):
            def call(x, q, layouts, *args, **kw):
                views = b.views if layouts is b.layouts else pair.dst.views
                pitch, dates, windows = new._view_meta(views)
                return fn(x, q, layouts, *args, pitch=pitch, dates=dates, windows=windows, **kw)
            return call
        with patch.object(net.encoder,"pyramid",wrapped(student)), patch.object(net.teacher,"pyramid",wrapped(teacher)):
            legacy = replay(old)
        replay_diff = {k: float((ref[k]-legacy[k]).abs().max()) for k in ("fine","deep","self_f","cross_x","cross_f")}
        assert not any(replay_diff.values()), replay_diff
    net.train()
    assert {"fine", "deep", "self_f", "cross_x", "cross_f"} <= set(stats0)
    assert {"fine", "deep", "self_f", "cross_x", "cross_f"} <= set(stats)
    assert all(p_.grad is None for p_ in net.teacher.parameters())

    grad_paths = {}
    for label, mod in (
        ("scene_cnn", net.encoder.entry.scene),
        ("physics_v2", net.encoder.entry.physics),
        ("prefix_fuse", net.encoder.entry.fuse_e),
        ("value_proj", net.encoder.entry.value_proj),
        ("mask_proj", net.encoder.entry.mask_proj),
        ("joint_mlp", net.encoder.entry.mlp_fc1),
        ("band_attn_qkv", net.encoder.entry.band_block.qkv),
        ("band_attn_out", net.encoder.entry.band_block.out),
        ("out_proj", net.encoder.entry.out_proj),
    ):
        gn = sum(float(p_.grad.detach().pow(2).sum()) for p_ in mod.parameters() if p_.grad is not None) ** 0.5
        grad_paths[label] = gn
        assert gn > 0.0, f"Zero gradient on {label}"

    # 3. Standalone export & reload bit-equivalence + refusal of incompatible Stage 76 checkpoint
    s2_a, _ = peers(p, "s2_landsat", 0)
    with tempfile.TemporaryDirectory(dir=DEST) as td:
        ck_path = save(net, Path(td), 0)
        enc_ld, ck_meta = load(ck_path, "cuda")
        # Compare teacher in FP32 vs teacher_amp=True BF16 (strictly verify small bounded diff)
        net.teacher.eval()
        with torch.no_grad():
            net.teacher.teacher_amp = False
            st0 = net.teacher(s2_a)
            st1 = enc_ld(s2_a)
            export_max = max(float((a - b).abs().max()) for a, b in zip(st0.levels, st1.levels))
            net.teacher.teacher_amp = True
            # Also verify no-date deployment works cleanly
            st_nodate = enc_ld(replace(s2_a, date=None))
            assert all(torch.isfinite(lv).all() for lv in st_nodate.levels)
        # Verify Stage 76 checkpoint is rejected by Stage 77 loader
        s76_ck = ROOT / "outputs/pd_here_s60/stage76/ema_ep00.pt"
        rejected_s76 = False
        if s76_ck.exists():
            try:
                load(s76_ck, "cuda")
            except ValueError:
                rejected_s76 = True
            assert rejected_s76
    del net, opt, enc_ld
    return {
        "loss_replay_max_abs": loss_diff, "task_replay": replay_diff,
        "entry_forward_batch_sizes": token_calls,  # student once + teacher single + teacher cross
        "grad_paths": grad_paths,
        "export_reload_max_abs": export_max,
        "rejected_incompatible_s76_ckpt": rejected_s76,
    }


def check_8_speed_memory_and_determinism(data: CachedData, workers: int = 8, n_steps: int = 16) -> dict:
    """Section 8.1 #8: Worker determinism, resume determinism, real dev batch & 224-band throughput/VRAM."""
    ep = 10
    rows = data.plan(ep)
    i = ep * EPOCH
    total = 16 * EPOCH
    net = create("f")
    opt = make_opt(net)
    state = torch.cuda.get_rng_state()
    cpu = torch.get_rng_state()

    def sample_grad():
        return torch.cat(
            [
                p_.grad.detach().flatten()[:2048]
                for p_ in (
                    net.encoder.entry.mlp_fc1.weight,
                    net.encoder.entry.band_block.qkv.weight,
                    net.encoder.layers[2].blocks[0].norm1.weight,
                    net.head.film.out.weight,
                )
                if p_.grad is not None
            ]
        ).clone()

    def sample_params():
        return torch.cat(
            [
                p_.detach().flatten()[:2048]
                for p_ in (
                    net.encoder.entry.mlp_fc1.weight,
                    net.encoder.entry.band_block.qkv.weight,
                    net.encoder.layers[2].blocks[0].norm1.weight,
                    net.head.film.out.weight,
                )
            ]
        ).clone()

    def once(w):
        torch.cuda.set_rng_state(state)
        torch.set_rng_state(cpu)
        pkg = next(batches(data, rows, ep, w, end=1))
        st = step(net, opt, pkg, i, total, update=False)
        return st["total"], sample_grad()

    l1, g1 = once(1)
    l2, g2 = once(workers)

    # 3 warmup steps + checkpoint/resume bit-identity test
    for j, pkg in enumerate(batches(data, rows, ep, workers, end=3)):
        step(net, opt, pkg, i + j, total)

    with tempfile.TemporaryDirectory(dir=DEST) as td:
        ckp = Path(td) / "resume_test.pt"
        checkpoint(ckp, net, opt, i + 3, ("gate77",), [])

        def next_step():
            pkg = next(batches(data, rows, ep, workers, start=3, end=4))
            m = step(net, opt, pkg, i + 3, total)
            return m["total"], sample_params()

        lr1, pr1 = next_step()
        assert restore(ckp, net, opt, ("gate77",))[0] == i + 3
        lr2, pr2 = next_step()

    # Timed real Phase 2 training steps (cold-disk vs warm-RAM cache!)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    cov = Counter()
    for j, pkg in enumerate(batches(data, rows, ep, workers, start=4, end=4 + n_steps)):
        m = step(net, opt, pkg, i + 4 + j, total)
        cov.update(m.keys())
    torch.cuda.synchronize()
    cold_elapsed = time.perf_counter() - t0
    train_peak_gib = torch.cuda.max_memory_allocated() / 2**30

    # Re-time exact same window with warm RAM cache (represents epochs 2..16!)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    for j, pkg in enumerate(batches(data, rows, ep, workers, start=4, end=4 + n_steps)):
        _ = step(net, opt, pkg, i + 4 + j, total, update=True)
    torch.cuda.synchronize()
    warm_elapsed = time.perf_counter() - t1

    # Inference timing on real dev batch (B_batch=20, 224x224)
    pkg_inf = next(batches(data, rows, ep, workers, start=4, end=5))
    b_inf, _ = pkg_inf
    net.encoder.eval()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        t_inf0 = time.perf_counter()
        for _ in range(5):
            _ = net.encoder.pyramid(
                b_inf.x, b_inf.q, b_inf.layouts,
                pitch=[v.pitch for v in b_inf.views],
                dates=[v.date for v in b_inf.views],
                windows=[v.window for v in b_inf.views],
            )
        torch.cuda.synchronize()
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0 / 5.0
    inf_peak_gib = torch.cuda.max_memory_allocated() / 2**30

    # Synthetic 224-band hyperspectral (224x224) training & inference VRAM/time test (EnMAP stays sealed!)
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
        "spatial_chunk_224": 256, "query_chunk": 64,
        "warm_groups_per_s": 20 * n_steps / warm_elapsed,
        "worker_loss_max_abs": float(abs(l1 - l2)),
        "worker_grad_max_abs": float((g1 - g2).abs().max()),
        "resume_loss_max_abs": float(abs(lr1 - lr2)),
        "resume_param_max_abs": float((pr1 - pr2).abs().max()),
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


def scorecard_smoke(ck_path: Path) -> dict:
    from unittest.mock import patch
    import eval_eo_scorecard as sc

    with patch.object(
        sys,
        "argv",
        ["eval_pd_here_stage68.py", "--arm", "paired_phys", "--gpu", "0", "--dry-check"],
    ):
        import eval_pd_here_stage68 as ev
    ev.args.dry_check = ev.s65_eval.args.dry_check = False
    ev.s65_eval.data = ev.data
    import eval_pd_here_stage74 as ref

    adapter = sc.FrozenEncoderAdapter(ck_path, "stage77", ref, ev)
    out = {}
    for name, loader in (
        ("chesapeake_naip", sc.load_chesapeake_naip),
        ("sen1floods11_s1", sc.load_sen1floods11_s1),
    ):
        ds = loader()
        sp = ds["splits"]["train"]
        qa = sp.get("qa")
        lvs = sc.extract_pyramid_native(
            adapter.encode, sp["x"][:2], ds["bands"], ds["dx"], ds["dy"],
            qa=None if qa is None else qa[:2],
        )
        out[name] = [list(x.shape) for x in lvs]
        assert out[name] == [[2, 128, 56, 56], [2, 256, 28, 28], [2, 512, 14, 14], [2, 1024, 7, 7]]
        assert all(x.isfinite().all() for x in lvs)
    return out


def verify_all(workers: int = 8):
    torch.set_num_threads(1)
    DEST.mkdir(parents=True, exist_ok=True)
    data = CachedData(cache_size=20000)
    p = frozen_panel()
    net = create("f")
    ck_ep00 = save(net, DEST, 0)

    report = {
        "passed": False,
        "code": identity(),
        "split_sha": SHA,
        "entry_mode": ENTRY_MODE_DEFAULT,
        "ep00_sha256": hashlib.sha256(ck_ep00.read_bytes()).hexdigest(),
        "device": torch.cuda.get_device_name(0),
    }

    report["check1_direct_cnn"] = check_1_direct_cnn_and_single_vector(net, p)
    print("CHECK 1 PASS:", report["check1_direct_cnn"], flush=True)

    report["check2_bands_empty"] = check_2_arbitrary_bands_and_empty(net)
    print("CHECK 2 PASS", flush=True)

    report["check3_perm_vv_vh"] = check_3_permutation_and_vv_vh_binding(net, p)
    print("CHECK 3 PASS:", report["check3_perm_vv_vh"], flush=True)

    report["check4_visibility"] = check_4_visibility_isolation(net, p)
    print("CHECK 4 PASS:", report["check4_visibility"], flush=True)

    report["check5_temporal_target"] = check_5_temporal_and_target_isolation(net, p)
    print("CHECK 5 PASS:", report["check5_temporal_target"], flush=True)

    report["check6_dup_chunk"] = check_6_duplication_and_chunking(net, p)
    print("CHECK 6 PASS:", report["check6_dup_chunk"], flush=True)

    report["init_fixed"] = fixed_probe(net.encoder, p)
    print("INIT FIXED:", report["init_fixed"], flush=True)

    del net
    torch.cuda.empty_cache()

    report["check7_replay_grads_export"] = check_7_training_replay_grads_and_export(data, p)
    print("CHECK 7 PASS:", report["check7_replay_grads_export"], flush=True)

    report["scorecard_smoke"] = scorecard_smoke(ck_ep00)
    print("SCORECARD SMOKE PASS:", report["scorecard_smoke"], flush=True)

    # Also check explicit concat [prefix || local] equivalence against split-first-layer optimization!
    # And run Probe A (HLS spectral retention R^2) on ep00 (purely diagnostic, no hardcoded pass/fail bar).
    from pd_here_stage76.probe import load_ref_ev, run_probe_a
    from train_pd_here_stage75 import eval_entry_geometry

    report["ep00_geometry"] = eval_entry_geometry(
        load(ck_ep00, "cuda")[0], p
    )
    print("EP00 GEOMETRY:", report["ep00_geometry"], flush=True)
    report["ep00_probe_A"] = run_probe_a([("stage77_ep00", "stage77", ck_ep00)], *load_ref_ev())["stage77_ep00"]

    report["check8_speed_det"] = check_8_speed_memory_and_determinism(data, workers=workers)
    print("CHECK 8 PASS:", report["check8_speed_det"], flush=True)

    # Confirm bit-identical v1 physics descriptor still intact!
    d1 = Descriptor(version="v1").cuda().eval()
    s2_a, _ = peers(p, "s2_landsat", 0)
    v1_out = d1([s2_a.bands], [s2_a.pitch], [s2_a.date])
    assert v1_out.shape == (1, len(s2_a.bands), 200) and torch.isfinite(v1_out).all()
    report["v1_physics_backward_compat"] = True

    c3 = report["check3_perm_vv_vh"]
    c6 = report["check6_dup_chunk"]
    c8 = report["check8_speed_det"]
    report["checks"] = {
        "legacy_rejected": report["check7_replay_grads_export"]["rejected_incompatible_s76_ckpt"],
        "direct_cnn": report["check1_direct_cnn"]["passed"],
        "bands_empty": report["check2_bands_empty"]["all_empty_ok"],
        "perm_invariant": c3["s2_perm_max_abs"] < 1e-5 and c3["s1_sync_perm_tok_max_abs"] < 1e-5,
        "vv_vh_separated": (
            c3["s1_content_swap_rel"]["tokens"] > 0
            and c3["s1_pol_swap_rel"]["tokens"] > 0
            and c3["s1_vv_vh_prefix_cos"] < 1.0
        ),
        "visibility_zero_leak": all(v == 0.0 for v in report["check4_visibility"].values()),
        "temporal_target_iso": (
            report["check5_temporal_target"]["student_target_isolation_max_abs"] == 0.0
            and report["check5_temporal_target"]["pred_target_content_isolation_max_abs"] == 0.0
        ),
        "dup_and_chunk": (
            c6["dup_weight_split_max_abs"] < 1e-5
            and c6["split_vs_explicit_concat_fp32_max_abs"] < 1e-5
            and c6["chunk_vs_full_fwd_max_abs"] < 1e-5
            and c6["chunk_vs_full_grad_max_abs"] < 1e-4
        ),
        "replay_grads_export": (
            report["check7_replay_grads_export"]["loss_replay_max_abs"] == 0.0
            and report["check7_replay_grads_export"]["export_reload_max_abs"] == 0.0
        ),
        "deterministic": (
            c8["worker_loss_max_abs"] == 0.0
            and c8["worker_grad_max_abs"] == 0.0
            and c8["resume_loss_max_abs"] == 0.0
            and c8["resume_param_max_abs"] == 0.0
        ),
        "memory_ok": c8["train_peak_gib"] < 20.0 and c8["synth_224band_224px_train_gib"] < 24.0,
    }
    report["passed"] = all(report["checks"].values())
    write(DEST, "gate0_verified", report)
    print("\n=== STAGE 77 CHECKS ===", json.dumps(report["checks"], indent=2), flush=True)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    verify_all(workers=args.workers)

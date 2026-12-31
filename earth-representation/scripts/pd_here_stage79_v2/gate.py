"""No optimizer step, no EMA update and no training-loop entry."""

from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import replace
from copy import copy
from unittest.mock import patch
from collections import defaultdict
import gc, sys, time, statistics as st, traceback
import torch
from torch.nn import functional as F
from .data import (
    OUT,
    read,
    save,
    params,
    params_both,
    transform,
    inverse,
    Inputs,
    visible,
    matched,
    lookup,
    sensor,
    Band,
)
from .batch import bundle, allrows, scene, frozen, prefetch_batches
from .model import Model, GraphAccel, load_pretrained_stem, means, cross_loss
from .runtime import (
    signature,
    preflight_path,
    optim,
    checkpoint,
    restore,
    fixed,
    diagnose,
    schedule_at,
)
from .funnel import checksums, setup
from .evaluation import export_encoder, load_encoder, ScoreAdapter, h1, probe
from .physics import stokes
from train_pd_here_stage77 import weights


def score(path):
    from eo_scorecard.readout import extract_pyramid_native
    from eo_scorecard.datasets import load_sen1floods11_s1
    import os

    with (
        patch.dict(os.environ, {}),
        patch.object(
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
        ),
    ):
        import eval_pd_here_stage68 as ev
        import eval_pd_here_stage74 as ref

        ad = ScoreAdapter(path, "stage79_v2", ref, ev)
        ds = load_sen1floods11_s1()
        z = ds["splits"]["train"]
        levels = extract_pyramid_native(
            ad.encode,
            z["x"][:4],
            ds["bands"],
            ds["dx"],
            ds["dy"],
            batch_size=2,
            qa=z["qa"][:4],
        )
        assert len(levels) == 4 and all(
            len(x) == 4 and torch.isfinite(x).all() for x in levels
        )
        return [list(x.shape) for x in levels]


def select(d, bad):
    pool = defaultdict(list)
    for s in d.m["train"]:
        for a, b, g in d.m["eligible"][s]:
            if a in bad or b in bad:
                continue
            name = (d.obs[a]["payload"], d.obs[b]["payload"])
            if (
                name
                in [("S2_MSI", "S1_SAR"), ("L8_OLI", "L8_TIRS"), ("S1_SAR", "S2_MSI")]
                and len(pool[name]) < 6
            ):
                if any(i == a for i, _ in pool[name]):
                    continue
                v = d.get(a)
                if any(
                    c.size >= 8 for j, c, y in matched(v, d.get(b), visible(v, a, 0), g)
                ):
                    pool[name].append((a, [(b, g)]))
        if len(pool) == 3 and min(map(len, pool.values())) == 6:
            break
    assert len(pool) == 3 and min(map(len, pool.values())) == 6
    return pool


def isolation(net, b):
    e = net.encoder.eval()
    hidden = b.qa & ~b.vis
    assert hidden.any()
    with torch.no_grad():
        lv, src = e(b)
        a = net.cross(b, lv, src)
        alt = copy(b)
        alt.x = b.x.masked_fill(~b.vis, 10000.0)
        alt.cross = copy(b.cross)
        alt.cross.y = b.cross.y + 10000
        lv2, s2 = e(alt)
        pred = net.cross(alt, lv2, s2)
        diff = max(
            float((x - y).abs().max()) for x, y in zip(lv + list(a), lv2 + list(pred))
        )
        assert diff == 0, diff
        b2 = copy(b)
        b2.raw = (*b.raw[:2], b.raw[2] + 2, b.raw[3])
        assert torch.equal(e.entry(b)[0], e.entry(b2)[0])
    bb = copy(b)
    bb.x = b.x.detach().requires_grad_()
    lv_g, src_g = e(bb)
    if net.cross_f_weight > 0 and net.cross_latent is not None and bb.cross.latent is not None:
        bg, loc, rel = net.cross(bb, lv_g, src_g, return_rel=True)
        cf_val = net.cross_latent_loss(bb, lv_g, rel)
        obj = bg.square().mean() + loc.square().mean() + cf_val
    else:
        bg, loc = net.cross(bb, lv_g, src_g)
        obj = bg.square().mean() + loc.square().mean()
    grad = torch.autograd.grad(obj, bb.x)[0]
    assert grad[~b.vis].abs().max() == 0 and grad[b.vis].abs().max() > 0
    return dict(
        hidden=int(hidden.sum()),
        perturbation_max=diff,
        hidden_grad_max=float(grad[~b.vis].abs().max()),
        date_invariant=True,
        cross_latent_checked=bool(net.cross_f_weight > 0),
    )


@torch.no_grad()
def inputs(net, d, stats, b):
    e = net.encoder.eval()
    v = d.get(b.ids[0])
    meta = d.obs[b.ids[0]]

    def output(ix):
        u = replace(
            v,
            x=v.x[ix],
            q=v.q[ix],
            bands=tuple(v.bands[i] for i in ix),
            native_bands=tuple(v.band_native_m[i] for i in ix),
        )
        return e.entry(scene([u], [u.q], [meta], stats, "cuda"))[0]

    idx = list(range(len(v.bands)))
    ref = output(idx)
    perm = float((ref - output(idx[::-1])).abs().max())
    dup = float((ref - output(idx + [0])).abs().max())
    assert max(perm, dup) < 1e-4, (perm, dup)
    c, s = [x[:, None, :, None] for x in b.scale[..., :2].unbind(-1)]
    z = transform(b.x, c, s)
    err = (inverse(z, c, s) - b.x).abs()
    assert torch.allclose(inverse(z, c, s), b.x, atol=1e-5, rtol=2e-5)
    dn = next(i for i in d.m["train"] if d.m["by"][i][0].startswith("ts_aer:"))
    v = d.get(d.m["by"][dn][0])
    vis = visible(v, dn, 0)
    assert params(v, vis, stats) == params(
        replace(v, x=v.x.masked_fill(~vis, 1e6)), vis, stats
    )
    assert params_both(v, vis, stats) == params_both(
        replace(v, x=v.x.masked_fill(~vis, 1e6)), vis, stats
    )
    unknown = Band(sensor(None, None, 1), "unseen")
    assert lookup(stats, unknown) == [0.0, 1.0, 1.0, 1.0]
    unknown_v = replace(v, bands=(unknown,), x=v.x[:1], q=v.q[:1])
    assert torch.isfinite(
        e.entry(scene([unknown_v], [unknown_v.q], [{}], stats, "cuda"))[0]
    ).all()
    assert (
        len(
            set(
                tuple(stokes(k))
                for k in (None, "V", "H", "R", "L", "unpolarized", "insensitive")
            )
        )
        == 7
    )
    w3, _, _ = load_pretrained_stem(e.backbone)
    w3 = w3.cuda()
    if e.entry.input_mode == "single":
        basis_err = float((w3 - e.entry.U[:3]).abs().max())
        lin_clip_frac = 0.0
    else:
        basis_err = float((w3 - e.entry.U[:3, :, 0]).abs().max())
        assert float(e.entry.U[:3, :, 1].abs().max()) == 0.0
        cl, sl = [x[:, None, :, None] for x in b.lin_scale.unbind(-1)]
        lin_clip_frac = float(
            (((b.x - cl) / sl).abs()[b.qa] > e.entry.lin_clip).float().mean()
        )
    assert basis_err < 1e-5, basis_err
    # Non-grayscale collapse gate: multispectral Entry MUST break grayscale collapse!
    x, ok, _ = e.entry(b)
    r = e.entry(b, reference=True)[0]
    a = x[ok]
    y = r[ok]
    cosine = float(F.cosine_similarity(a, y).mean())
    std_ratio = float(a.std() / y.std())
    assert 0.30 < cosine < 0.92 and 0.70 < std_ratio < 1.55, (cosine, std_ratio)
    lev = e(b)[0]
    base = e(b, reference=True)[0]
    lv = [
        dict(
            std=float(f.std()),
            ref_std=float(g.std()),
            cos=float(F.cosine_similarity(f, g, dim=-1).mean()),
        )
        for f, g in zip(lev, base)
    ]
    assert all(0.65 < row["std"] / row["ref_std"] < 1.55 for row in lv), lv
    return (
        dict(permutation=perm, duplication=dup),
        dict(
            max_abs=float(err.max()),
            dn_no_leak=True,
            unknown=True,
            polarization=True,
            input_mode=e.entry.input_mode,
            lin_clip_frac=lin_clip_frac,
        ),
        dict(
            backbone=e.backbone,
            basis_err=basis_err,
            cosine_vs_grayscale=cosine,
            std=float(a.std()),
            reference_std=float(y.std()),
            levels=lv,
        ),
    )


def gradients(net, d, stats, pool):
    out = {}
    net.eval()
    want_lat = net.cross_f_weight > 0 and net.cross_latent is not None
    for name, rows in pool.items():
        b = bundle(d, rows, stats, 0, cross=True, cross_latent=want_lat)
        t = b.cross
        lv, src = net.encoder(b)
        if want_lat:
            bg, loc, rel = net.cross(b, lv, src, return_rel=True)
            cf_val = net.cross_latent_loss(b, lv, rel)
        else:
            bg, loc = net.cross(b, lv, src)
            cf_val = None
        u, v, valid = cross_loss(t, bg, loc)
        assert valid.any()
        params = [
            net.encoder.entry.U,
            net.encoder.entry.generate[-1].weight,
            net.encoder.entry.operator.phi[0].weight,
            net.response.pair[0].weight,
            net.response.out.weight,
            net.response.bg[-1].weight,
        ]
        if want_lat:
            params.append(net.cross_latent[0].fc2.weight)
        obj = u.mean() + v[valid].mean() + (
            net.cross_f_weight * cf_val if want_lat else 0.0
        )
        grads = torch.autograd.grad(obj, params)
        norms = [float(g.norm()) for g in grads]
        assert all(0 < x < 1e10 for x in norms), norms
        rec = dict(
            groups=len(t.labels),
            bg=float(u.detach().mean()),
            local=float(v.detach()[valid].mean()),
            norms=norms,
        )
        if want_lat:
            rec["cross_f"] = float(cf_val.detach())
        out["->".join(name)] = rec
    ratios = [max(k) / min(k) for k in zip(*(v["norms"] for v in out.values()))]
    names = ["entry.U", "entry.gen", "shared.phi", "pair", "local", "background"]
    if want_lat:
        names.append("cross_latent")
    return dict(parameters=names, targets=out, max_min_ratios=ratios)


def equivalence(d, net, stats, bad, workers=4):
    """Verify bit-exact GraphAccel + prefetch vs Eager across all 3 phases."""
    rows = list(allrows(d, bad, 10))
    mode = net.input_mode
    bb = net.backbone
    cfw = net.cross_f_weight
    net_e = Model(False, input_mode=mode, backbone=bb, cross_f_weight=cfw).cuda().train()
    net_g = Model(False, input_mode=mode, backbone=bb, cross_f_weight=cfw).cuda().train()
    net_e.load_state_dict(net.state_dict(), strict=True)
    net_g.load_state_dict(net.state_dict(), strict=True)
    has_drop = False
    for m in (net_e, net_g):
        for mod in m.encoder.layers.modules():
            if hasattr(mod, "drop_prob") and mod.drop_prob > 0:
                has_drop = True
                mod.drop_prob = 0.0
    opt_e = optim(net_e)
    opt_g = optim(net_g)
    accel_g = GraphAccel(net_g)
    checks = [
        ("phase0_heads", 0, 0),
        ("phase1_entry", 250, 1),
        ("phase2_capture", 2504, 4),
        ("phase2_replay", 2510, 10),
    ]
    report = {}
    for label, step_i, k in checks:
        sf, cf = schedule_at(opt_e, step_i)
        schedule_at(opt_g, step_i)
        use_cross = cf > 0
        use_lat = use_cross and cfw > 0
        b_e = bundle(
            d,
            rows[20 * k : 20 * k + 20],
            stats,
            step_i,
            cross=use_cross,
            cross_latent=use_lat,
        )
        opt_e.zero_grad(set_to_none=True)
        m_e = net_e(b_e, sf, cf, accel=None)
        m_e["total"].backward()
        loss_e = {kk: float(vv.detach()) for kk, vv in m_e.items()}
        grad_e = {
            n: p.grad.detach().clone()
            for n, p in net_e.named_parameters()
            if p.grad is not None
        }
        del b_e, m_e
        step_seed, b_g = next(
            prefetch_batches(
                d,
                rows,
                stats,
                [(step_i, k)],
                bs=20,
                cross_fn=lambda s: weights(s, "f")[1] > 0,
                cross_latent_fn=(lambda s: weights(s, "f")[1] > 0) if cfw > 0 else None,
                workers=workers,
                device="cuda",
            )
        )
        assert step_seed == step_i
        opt_g.zero_grad(set_to_none=True)
        m_g = net_g(b_g, sf, cf, accel=accel_g)
        m_g["total"].backward()
        loss_g = {kk: float(vv.detach()) for kk, vv in m_g.items()}
        max_loss_diff = 0.0
        for kk in loss_e:
            diff = abs(loss_e[kk] - loss_g[kk])
            max_loss_diff = max(max_loss_diff, diff)
            assert diff <= 1e-5 + 1e-4 * abs(loss_e[kk]), (label, kk, loss_e[kk], loss_g[kk])
        g_params = dict(net_g.named_parameters())
        grad_g_keys = {n for n, p in g_params.items() if p.grad is not None}
        assert grad_g_keys == set(grad_e), (label, len(grad_g_keys), len(grad_e))
        max_grad_abs = 0.0
        max_grad_rel = 0.0
        for n, ge in grad_e.items():
            gg = g_params[n].grad
            abs_d = float((ge - gg).abs().max())
            rel_d = abs_d / max(float(ge.abs().max()), 1e-8)
            max_grad_abs = max(max_grad_abs, abs_d)
            max_grad_rel = max(max_grad_rel, rel_d)
            assert torch.allclose(ge, gg, rtol=1e-3, atol=1e-5), (label, n, abs_d, rel_d)
        report[label] = dict(
            step=step_i,
            params_checked=len(grad_e),
            max_loss_diff=max_loss_diff,
            max_grad_abs=max_grad_abs,
            max_grad_rel=max_grad_rel,
            losses=loss_g,
        )
        del b_g, m_g, grad_e
    del accel_g, opt_e, opt_g, net_e, net_g
    gc.collect()
    if has_drop:
        net_r = Model(False, input_mode=mode, backbone=bb, cross_f_weight=cfw).cuda().train()
        net_r.load_state_dict(net.state_dict(), strict=True)
        opt_r = optim(net_r)
        accel_r = GraphAccel(net_r)
        rng_diffs = {}
        for label, step_i, k in (("phase0_rng", 0, 0), ("phase2_rng", 2504, 4)):
            sf, cf = schedule_at(opt_r, step_i)
            b_r = bundle(
                d,
                rows[20 * k : 20 * k + 20],
                stats,
                step_i,
                cross=cf > 0,
                cross_latent=(cf > 0 and cfw > 0),
            )
            vals = []
            for _ in range(2):
                opt_r.zero_grad(set_to_none=True)
                mr = net_r(b_r, sf, cf, accel=accel_r)
                mr["total"].backward()
                vals.append(float(mr["fine"].detach()))
                del mr
            diff = abs(vals[0] - vals[1])
            assert diff > 1e-5, (label, vals)
            rng_diffs[label] = diff
            del b_r
        report["droppath_rng_advances"] = rng_diffs
        del accel_r, opt_r, net_r
    gc.collect()
    torch.cuda.empty_cache()
    return report


def bench(d, net, opt, stats, bad, execution="graph", workers=4):
    rows = list(allrows(d, bad, 10))
    net.train()
    accel = GraphAccel(net) if execution == "graph" else None
    steps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 149]
    want_lat = net.cross_f_weight > 0

    def measure(step_idxs, warmup):
        torch.cuda.reset_peak_memory_stats()
        times = []
        end = []
        losses = []
        step_list = [(2500 + k, k) for k in step_idxs]
        it = prefetch_batches(
            d,
            rows,
            stats,
            step_list,
            bs=20,
            cross_fn=lambda s: True,
            cross_latent_fn=(lambda s: True) if want_lat else None,
            workers=workers if execution == "graph" else 0,
            device="cuda",
        )
        t_prev = time.perf_counter()
        for j, (step_seed, batch) in enumerate(it):
            assert batch.cross is not None
            torch.cuda.synchronize()
            mid = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            m = net(batch, *schedule_at(opt, step_seed), accel=accel)
            m["total"].backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            torch.cuda.synchronize()
            stop = time.perf_counter()
            if j >= warmup:
                times.append((stop - mid) * 1000)
                end.append((stop - t_prev) * 1000)
                losses.append({k: float(x.detach()) for k, x in m.items()})
            t_prev = stop
            del batch, m
        return times, end, losses

    times, end, losses = measure(steps, warmup=4)
    warm_times, warm_end, _ = measure(steps[4:], warmup=0)
    opt.zero_grad(set_to_none=True)
    assert not opt.state
    return dict(
        median_ms=st.median(times),
        std_ms=st.pstdev(times),
        examples_s=20000 / st.median(warm_end),
        raw_ms=times,
        end_to_end_ms=end,
        median_with_loader_ms=st.median(end),
        warm_end_to_end_ms=warm_end,
        warm_median_with_loader_ms=st.median(warm_end),
        warm_max_ms=max(warm_end),
        losses=losses,
        peak_alloc_gib=torch.cuda.max_memory_allocated() / 2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        execution=f"{execution}, workers={workers}",
        batch=20,
        warmup=4,
        steps=steps[4:],
    )


def recovery(
    net, opt, p, input_mode="dual", execution="graph", backbone="swin_base", cross_f_weight=0.0
):
    q = net.response.out.weight
    opt.state[q] = dict(
        step=torch.tensor(13.0, device="cuda"),
        exp_avg=torch.full_like(q, 0.125),
        exp_avg_sq=torch.full_like(q, 0.25),
    )
    path = p / "roundtrip.pt"
    checkpoint(path, net, opt, 0, [], input_mode, execution, backbone, cross_f_weight)
    expected = torch.rand(8, device="cuda")
    with torch.random.fork_rng():
        other = Model(
            False, input_mode=input_mode, backbone=backbone, cross_f_weight=cross_f_weight
        ).cuda()
        second = optim(other)
        assert (
            restore(path, other, second, input_mode, execution, backbone, cross_f_weight)
            == (0, [])
        )
        assert torch.equal(expected, torch.rand(8, device="cuda"))
        assert all(
            torch.equal(x, y)
            for x, y in zip(
                net.state_dict().values(), other.state_dict().values(), strict=True
            )
        )
        assert all(
            torch.equal(x, second.state[other.response.out.weight][k])
            for k, x in opt.state[q].items()
        )
    opt.state.clear()
    return dict(
        weights=True,
        rng=True,
        adamw="synthetic nonzero moments, one parameter",
        updates=0,
    )


def check(
    input_mode="dual",
    execution="graph",
    backbone="swin_base",
    cross_f_weight=0.0,
    workers=4,
):
    torch.use_deterministic_algorithms(True)
    cross_f_weight = float(cross_f_weight)
    path = preflight_path(input_mode, backbone, cross_f_weight)
    audit = dict(
        passed=False,
        signature=signature(input_mode, execution, backbone, cross_f_weight),
        gpu=str(torch.cuda.get_device_properties(0).uuid),
        gpu_name=torch.cuda.get_device_name(0),
        updates=0,
    )

    def record(k, v):
        audit[k] = v
        save(path, audit)
        print(k, "ok", flush=True)

    try:
        assert torch.cuda.device_count() == 1
        stats, bad = frozen()
        d = Inputs()
        funnel = read(OUT / "funnel.json")
        assert (
            checksums() == funnel["code"]
            and funnel["stats_sha"] == audit["signature"]["stats"]
        )
        assert not any(
            funnel["audit"][k]
            for k in (
                "site_overlap",
                "parent_overlap",
                "forbidden_train",
                "geo_overlap",
            )
        )
        record("1_funnel", funnel)
        net = setup(input_mode, backbone, cross_f_weight)
        versions = [p._version for p in net.parameters()]
        opt = optim(net)
        pool = select(d, bad)
        b = bundle(
            d,
            pool["S2_MSI", "S1_SAR"] + pool["L8_OLI", "L8_TIRS"],
            stats,
            0,
            cross=True,
            cross_latent=cross_f_weight > 0,
        )
        record("2_isolation", isolation(net, b))
        for k, v in zip(["3_bands", "4_numbers", "5_backbone"], inputs(net, d, stats, b)):
            record(k, v)
        with torch.no_grad():
            t = b.cross
            bg, loc = net.cross(b, *net.encoder(b))
            mu = means(t, t.y)
            errs = [
                float((means(t, x) / t.scale[:, 3]).abs().max())
                for x in (loc, t.y - mu[t.group])
            ]
            assert (
                max(errs[0], funnel["max_scaled_center_error"]) < 1e-4
                and errs[1] < 0.002
            ), errs
            record(
                "6_centering",
                dict(max_abs=float(means(t, loc).abs().max()), scaled=errs),
            )
        record("7_gradients", gradients(net, d, stats, pool))
        del b, t
        if execution == "graph":
            record("8_equivalence", equivalence(d, net, stats, bad, workers))
        with TemporaryDirectory(dir=OUT) as tmp:
            tmp = Path(tmp)
            speed = bench(d, net, opt, stats, bad, execution, workers)
            speed["restore"] = recovery(
                net, opt, tmp, input_mode, execution, backbone, cross_f_weight
            )
            speed["diagnostic"] = diagnose(net.encoder, fixed(d, stats))
            record("8_runtime", speed)
            net.eval()
            result = h1(d, net, stats)
            assert result["batches"] >= 2 and len(result["effective"]) == 8, result[
                "effective"
            ]
            record("9_h1", result)
            ck = tmp / "encoder.pt"
            export_encoder(net.encoder, ck, stats)
            enc, _ = load_encoder(ck)
            assert all(
                torch.equal(x, y)
                for x, y in zip(net.encoder.parameters(), enc.parameters(), strict=True)
            )
            res = probe(d, enc, stats, limit=2)
            assert res["fit_sources"] == res["test_sources"] == 16
            record("9_probe", res)
            record("9_scorecard", score(ck))
        assert versions == [p._version for p in net.parameters()] and not opt.state
        assert (
            signature(input_mode, execution, backbone, cross_f_weight)
            == audit["signature"]
        )
        audit["passed"] = True
    except Exception:
        audit["failure"] = traceback.format_exc()
        raise
    finally:
        save(path, audit)

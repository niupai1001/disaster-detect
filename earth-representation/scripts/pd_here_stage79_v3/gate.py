"""Gate 0. The real frozen validation Scorecard and spectral contrasts are mandatory."""

import gc
import math
import statistics
import subprocess
import sys
import time
from copy import copy
from pathlib import Path

import torch

from .batch import bundle, frozen, prefetch_batches, scene
from .census import lock
from .data import DEST, Inputs, read, save, sha
from .evaluation import export_encoder, load_encoder
from .health import contrasts, criteria, diagnose, panel, sensitivity
from .model import GraphAccel, Model
from .runtime import (
    BS,
    REFERENCE_VAL,
    coverage,
    gate_dir,
    gradients,
    optim,
    schedule,
    signature,
    validate_card,
    weights,
)


@torch.no_grad()
def inputs(d, net, stats, bad):
    out = {}
    pool = {}
    for site in d.m["train"]:
        for i in d.m["by"][site]:
            p = d.obs[i]["payload"]
            if (
                p in ("S2_MSI", "S1_SAR", "L8_OLI", "L8_TIRS")
                and p not in pool
                and i not in bad
            ):
                pool[p] = i
        if len(pool) == 4:
            break
    enc = net.encoder.eval()
    for p, i in pool.items():
        v = d.get(i)
        b = scene([v], [v.q], [d.obs[i]], stats, "cuda", identity=d.use_ids)

        def sub(ix, b=b):
            a = copy(b)
            for k in ("x", "qa", "vis"):
                setattr(a, k, getattr(b, k)[:, :, ix])
            a.raw = tuple(x if j == 2 else x[:, ix] for j, x in enumerate(b.raw))
            a.scale = b.scale[:, ix]
            return a

        ent = enc.entry
        traces = []
        hook = ent.proj.register_forward_hook(
            lambda m, args, y, traces=traces: traces.append(y)
        )
        tok = ent(b)[0]
        hook.remove()

        def rms(x):
            return float(x.square().mean().sqrt())

        order = list(range(len(v.bands)))
        e = float((tok - ent(sub(order[::-1]))[0]).abs().max())
        assert e < 2e-5, e
        sp = sub(order)
        sp.vis[:, ::2, 0] = False
        empty = sub(order)
        empty.vis.zero_()
        assert torch.equal(enc.tokens(empty)[0], enc.mask.expand(1, 56, 56, -1))
        row = {
            "n": len(order),
            "perm": e,
            "duplicate": rms(tok - ent(sub(order + [0]))[0]),
            "sparse": rms(tok - ent(sp)[0]),
            "pre": rms(traces[0]),
            "post": rms(tok),
            "C0": rms(enc(b)[0][0]),
        }
        ref = ent(b, reference=True)[0]
        torch.testing.assert_close(tok, ref, atol=2e-5, rtol=2e-5)
        row["projection_error"] = float((tok - ref).abs().max())
        row["measured_curves"] = int(b.raw[1][..., 4].sum())
        out[p] = row
    assert len(out) == 4
    return out


def bench(d, net, stats, bad):
    net.train()
    from .sampling import Streams
    from .runtime import layer_norms

    d.exclude = True
    streams = Streams(d, read(DEST / "availability.json")["grid"], True)
    rows = streams.single(10)
    batch_index = 0
    subset = rows[:BS]
    pairs = {2750: streams.pairs(0)}
    graph = GraphAccel(net)
    result = {}
    for mode in ("u", "j_nocj", "j_cj"):
        b = bundle(
            d,
            subset,
            stats,
            2750,
            pair_rows=pairs[2750] if mode != "u" else None,
            cross=mode != "u",
            cross_latent=mode == "j_cj",
        )
        if mode == "j_cj":
            assert all(len(x[-1]) for x in b.paired.latent.maps)
        # Replay the scheduled batch through real CPU worker / CUDA transfer.
        torch.manual_seed(7903)

        def step(batch, accel, diag=False, mode=mode):
            net.zero_grad(set_to_none=True)
            calls = []
            if diag:
                hook = net.encoder.register_forward_hook(
                    lambda mod, inp, out: calls.append((inp, out))
                )
            m = net(
                batch,
                *weights(2750, mode),
                accel,
                cross_scale=0.5 if mode == "j_cj" else 0.0,
            )
            if diag:
                hook.remove()
                expected_calls = 1 if mode == "u" else 2
                assert len(calls) == expected_calls, (mode, len(calls))
            diag = gradients(net, m) if diag and mode != "u" else {}
            if diag:
                batch = batch.paired
                diag["physical_gradients"] = {
                    k: layer_norms(net, m[k])
                    for k in ("fine", "deep_2", "deep_3", "band_local", "cross_y")
                }
                from .runtime import controller, measure

                diag["controller_probe"] = measure(
                    net, m, controller(), 2751, 0.5, 0.5 if mode == "j_cj" else 0.0
                )
                assert all(
                    math.isfinite(x) and x > 0
                    for x in diag["physical_gradients"]["fine"]
                )
                assert len(batch.loaded) == BS
                features, desc = calls[-1][1]
                diag["online_forwards"] = len(calls)
                with torch.no_grad():
                    shuffled = [f.flip(1) for f in features]
                    peers = []
                    for i, a in enumerate(batch.ids):
                        va = d.get(a)
                        match = next(
                            (
                                j
                                for j, k in enumerate(batch.ids)
                                if d.obs[k]["site_id"] != d.obs[a]["site_id"]
                                and d.obs[k]["payload"] == d.obs[a]["payload"]
                                and d.get(k).pitch == va.pitch
                                and d.get(k).n == va.n
                                and d.get(k).band_native_m == va.band_native_m
                                and torch.equal(batch.qa[j], batch.qa[i])
                            ),
                            None,
                        )
                        if match is not None:
                            for f, g in zip(features, shuffled):
                                g[i].copy_(f[match])
                            peers.append([i, match])
                    diag["shuffle"] = dict(
                        matched=peers, fallback="within_scene_reverse"
                    )
                    t = batch.cross
                    pred, query = net.cross(batch, features, desc)
                    original = t.y
                    t.y = torch.full_like(original, float("nan"))
                    pred2, q2 = net.cross(batch, features, desc)
                    assert torch.equal(pred, pred2) and torch.equal(query, q2)
                    t.y = original
                    from .model import value_loss

                    with torch.autocast(
                        "cuda", dtype=torch.bfloat16, enabled=batch.x.is_cuda
                    ):
                        shuf_deep = net.readout(shuffled, deep_only=True)
                    y = net.response.predict_cross(
                        t,
                        batch,
                        shuf_deep.float(),
                        net.encoder.entry.operator(t.raw).float(),
                    )
                    diag["shuffle_y"] = float(value_loss(t, y, len(batch.x)))
                    if mode == "j_cj":
                        diag["shuffle_z"] = float(
                            net.latent(batch, shuffled, desc, None, len(batch.x))
                        )
            if diag:
                for key in ("cross_y", "cross_f"):
                    if key in m:
                        grad = torch.autograd.grad(
                            m[key], net.encoder.entry.generate.weight, retain_graph=True
                        )[0]
                        assert torch.isfinite(grad).all() and grad.norm() > 0, key
                        gs = torch.autograd.grad(
                            m[key], features, retain_graph=True, allow_unused=True
                        )
                        live = [(f, g) for f, g in zip(features, gs) if g is not None]
                        path = torch.autograd.grad(
                            [f for f, g in live],
                            [
                                net.encoder.entry.generate.weight,
                                net.encoder.layers[-1].blocks[-1].mlp.fc2.weight,
                            ],
                            [g for f, g in live],
                            retain_graph=True,
                        )
                        diag[key] = [float(t.norm()) for t in path]
                        assert all(
                            torch.isfinite(t).all() and t.norm() > 0 for t in path
                        )
            m["total"].backward()
            return m, diag

        with torch.random.fork_rng():
            m, diag = step(b, None, True)
            m = {k: x.detach() for k, x in m.items()}
            ref = {
                k: p.grad.cpu() for k, p in net.named_parameters() if p.grad is not None
            }
            assert all(torch.isfinite(g).all() for g in ref.values())
        _, b = next(
            prefetch_batches(
                d,
                rows,
                stats,
                [(2750, batch_index)],
                pair_rows=pairs,
                cross_fn=lambda _, mode=mode: mode != "u",
                cross_latent_fn=lambda _, mode=mode: mode == "j_cj",
            )
        )
        torch.cuda.reset_peak_memory_stats()
        test, _ = step(b, graph)
        test = {k: x.detach() for k, x in test.items()}
        for k in ("fine", "deep", "self_f"):
            if mode != "u":
                assert float(test[k]) == result["u"]["loss"][k]
        if mode == "j_cj":
            for k in ("cross_y",):
                assert float(test[k]) == result["j_nocj"]["loss"][k]
        assert set(ref) == {k for k, p in net.named_parameters() if p.grad is not None}
        ge = max(
            float((ref[k] - p.grad.cpu()).abs().max())
            for k, p in net.named_parameters()
            if k in ref
        )
        le = max(float((m[k] - test[k]).detach().abs()) for k in m)
        assert ge == le == 0, (ge, le, {k: float((m[k] - test[k]).abs()) for k in m})
        del ref
        times = []
        for _ in range(6):
            torch.cuda.synchronize()
            start = time.perf_counter()
            step(b, graph)
            torch.cuda.synchronize()
            times.append(1000 * (time.perf_counter() - start))
        result[mode] = {
            "gradient_max": ge,
            "loss_max": le,
            "finite_tensors": sum(p.grad is not None for p in net.parameters()),
            "loss": {k: float(x.detach()) for k, x in m.items()},
            "ms": times[1:],
            "median": statistics.median(times[1:]),
            "alloc": torch.cuda.max_memory_allocated() / 2**30,
            "reserved": torch.cuda.max_memory_reserved() / 2**30,
            "grad": diag,
            "coverage": coverage(d, getattr(b, "paired", b)),
        }
        print(mode, result[mode], flush=True)
    return result


def cold(d, net, stats, bad):
    net.train()
    ids = [
        i
        for s in d.m["train"]
        for i in d.m["by"][s]
        if d.obs[i]["payload"] == "L8_TIRS" and i not in bad
    ][:2]
    b = bundle(d, [(i, []) for i in ids], stats, 73, cross=False)
    b.vis[0].zero_()
    b.hole[0].fill_(True)
    opt = optim(net)
    schedule(opt, 0, 14000)
    with torch.random.fork_rng():
        m = net(b, 0, 0)
        m["total"].backward()
        ref = {k: p.grad.cpu() for k, p in net.named_parameters() if p.grad is not None}
        loss = float(m["total"].detach())
        del m
    opt.zero_grad(set_to_none=True)
    acc = GraphAccel(net)
    m = net(b, 0, 0, acc)
    m["total"].backward()
    assert float(m["total"].detach()) == loss and all(
        torch.isfinite(x).all()
        and torch.equal(x, dict(net.named_parameters())[k].grad.cpu())
        for k, x in ref.items()
    )
    del m, acc
    opt.zero_grad(set_to_none=True)
    schedule(opt, 500, 14000)
    assert not opt.state
    return {
        "loss": loss,
        "gradients": len(ref),
        "thermal": True,
        "empty": True,
        "graph_error": 0,
    }


def csv_integrity():
    from build_sensor_physics import audit
    from .descriptors import resolve
    from .physics import spectrum

    errors = audit()
    assert len(errors) == 57 and max(errors.values()) < 1
    diff = {}
    for p in ("S2A", "S2B", "S2C", "S2_MSI_FAMILY"):
        a, b = [
            spectrum(resolve(p, n, "reflectance")[0].physics)[0] for n in ("B04", "B08")
        ]
        diff[p] = float(abs(a - b).max())
    assert min(diff.values()) > 0.5
    return dict(center_error_nm=errors, b4_b8_fourier=diff)


@torch.no_grad()
def dual_paths(d, net, stats, bad):
    from .evaluation import ScoreAdapter
    from .descriptors import platform

    adapter = ScoreAdapter.__new__(ScoreAdapter)
    adapter.enc = net.teacher
    adapter.meta = {"stats": stats}
    output = {}
    need = {"S2A", "S2B", "L8_OLI", "S1_SAR", "NAIP"}
    for site in d.m["train"]:
        for i in d.m["by"][site]:
            meta = d.obs[i]
            p = platform(meta)
            if p not in need or i in bad:
                continue
            v = d.get(i)
            if v.n != 224:
                continue
            a = scene([v], [v.q], [meta], stats, "cuda", identity=d.use_ids)
            captured = []
            layout = (p, v.band_names, v.unit, v.calibration, None)
            actual = adapter.encode(
                v.x[None],
                v.band_names,
                v.pitch,
                v.pitch,
                v.q[None],
                grid=v.pitch,
                layouts=[layout],
                metadata=[meta],
                capture=captured,
            )
            b = captured[0]

            def diff(x, y):
                return float((x.double() - y.double()).abs().max())

            ent = net.teacher.entry
            w, u = [ent.kernels(ent.operator(t.raw)) for t in (a, b)]
            z = dict(
                obs=i,
                pixels=diff(a.x, b.x),
                qa=diff(a.qa, b.qa),
                scale=diff(a.scale, b.scale),
                raw=max(diff(x, y) for x, y in zip(a.raw, b.raw)),
                kernel=diff(w, u),
                kernel_cos=float(
                    torch.nn.functional.cosine_similarity(
                        w.double().flatten(), u.double().flatten(), dim=0
                    )
                ),
                levels=[diff(x, y) for x, y in zip(actual, net.teacher(a, True)[0])],
            )
            assert (
                max(z[k] for k in ("pixels", "qa", "raw", "scale")) == 0
                and max(z["kernel"], *z["levels"]) < 1e-6
                and round(z["kernel_cos"], 6) == 1
            ), z
            output[p] = z
            need.remove(p)
        if not need:
            break
    assert not need, need
    return output


def check(mode="phys", seed=73, arch="base", entry_mode="single"):
    if not __debug__:
        raise RuntimeError("Gate requires all assertions")
    folder = gate_dir(mode, seed, arch, entry_mode)
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "preflight.json"
    report = {
        "version": 17,
        "arch": arch,
        "entry_mode": entry_mode,
        "updates": 0,
        "seed": seed,
        "descriptor": mode,
        "passed": False,
    }
    save(path, report)
    torch.use_deterministic_algorithms(True)
    c = read(DEST / "census.json")
    assert c["version"] == 17 and c["index"] == sha(DEST / "index.json")
    assert c["lock"] == lock() and c["geometry"] == sha(
        Path(__file__).with_name("geometry.py")
    )
    assert not any(
        c["audit"][k]
        for k in ("site_overlap", "parent_overlap", "forbidden_train", "geo_overlap")
    )
    sig = signature(arch, entry_mode)
    report.update(
        signature=sig,
        gpu=torch.cuda.get_device_name(),
        floors={k: 0.8 * v for k, v in REFERENCE_VAL.items()},
    )
    save(path, report)
    d = Inputs()
    assert d.m["eligible"] == read(DEST / "index.json")["eligible"]
    d.use_ids = mode == "id"
    stats, bad = frozen()
    torch.manual_seed(seed)
    net = Model(True, mode, arch, entry_mode).cuda().eval()
    assert not any("patch_embed" in k for k in net.state_dict())
    versions = [p._version for p in net.parameters()]
    report["parameters"] = sum(p.numel() for p in net.encoder.parameters())
    from .health import audit, audit_ok
    import hashlib, traceback

    report["initial"] = {
        k: hashlib.sha256(p.detach().cpu().numpy().tobytes()).hexdigest()
        for k, p in net.named_parameters()
        if not k.startswith("teacher.")
    }
    report["id_params"] = sum(
        p.numel() for k, p in net.encoder.named_parameters() if ".ids." in k
    )
    checks = report["checks"] = {}

    def record(key, fn, predicate=lambda x: True):
        try:
            report[key] = fn()
            checks[key] = "pass" if predicate(report[key]) else "fail"
        except Exception:
            checks[key] = "fail"
            report[key + "_error"] = traceback.format_exc()
            print(report[key + "_error"], flush=True)
        save(path, report)

    record("csv_integrity", csv_integrity)
    record("dual_paths", lambda: dual_paths(d, net, stats, bad))
    health = report["health"] = {}
    amp = report["sensitivity"] = {}
    for name in ("S2_MSI", "S1_SAR", "L8_TIRS"):
        b = panel(d, stats, bad, name)
        z = diagnose(net.teacher, b, True)
        health[name] = dict(**z, ids=b.ids, ok=criteria(name, z))
        if name == "S1_SAR":
            with torch.no_grad():
                ent = net.teacher.entry
                w = ent.kernels(ent.operator(b.raw)).flatten(2)
                report["vv_vh_cos"] = torch.nn.functional.cosine_similarity(
                    w[:, 0], w[:, 1]
                ).tolist()
        if name != "S1_SAR":
            amp[name] = sensitivity(
                net.teacher, b, *((0.05, 0.30) if name == "S2_MSI" else (290.0, 310.0))
            )
        assert b.panel_hash == sig["fixed_panels"][name]
        record(name, lambda: audit(net.teacher, b, d, stats, name), audit_ok)
        b = None
    report["health_reference"] = (
        "pass" if all(z["ok"] for z in health.values()) else "fail"
    )
    checks["amplitude"] = (
        "pass"
        if all(
            v[k + "_rms_diff"] >= 0.05 and v[k + "_cos_distance"] > 1e-6
            for rows in amp.values()
            for v in rows.values()
            for k in ("tok", "C2")
        )
        else "fail"
    )
    record("inputs", lambda: inputs(d, net, stats, bad))
    import json

    def sanity():
        z = contrasts(net.teacher, d, stats, bad)
        report["contrasts"] = z
        json.dumps(z, allow_nan=False)
        return len(z["sites"]) == 32 and z["max_scene_mean_cos"] < 0.99

    record("contrasts_sanity", sanity, bool)
    record("cold", lambda: cold(d, net, stats, bad))
    record("benchmark", lambda: bench(d, net, stats, bad))
    print(checks, flush=True)
    assert versions == [p._version for p in net.parameters()]
    ck = folder / "ema_0.pt"
    export_encoder(net.teacher, ck, stats, 0)
    check_enc, meta = load_encoder(ck, device="cpu")
    assert meta["step"] == 0 and meta["input_mode"] == mode
    assert all(
        torch.equal(net.teacher.state_dict()[k].cpu(), x)
        for k, x in check_enc.state_dict().items()
    )
    report["export_sha"] = sha(ck)
    with torch.no_grad():
        b = panel(d, stats, bad, "S2_MSI")
        check_enc.cuda()
        expected = net.teacher(b, True)[0]
        assert all(torch.equal(x, y) for x, y in zip(expected, check_enc(b, True)[0]))
        b.raw[2][:, [0, 1, 6, 7]] = 0
        assert all(torch.equal(x, y) for x, y in zip(expected, check_enc(b, True)[0]))
        checks["export"] = "pass"
        b = None
    save(path, report)
    del check_enc
    net = d = None
    gc.collect()
    torch.cuda.empty_cache()
    # The child fits only the official frozen readout. Do not open held-out
    # cross-sensor pairs or select checkpoints by any test score.
    child = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parents[1] / "eval_stage79_v3.py"),
            "validation",
            str(ck),
        ],
        check=False,
    )
    from .runtime import partitions

    report["partitions"] = partitions()
    checks["split"] = "pass" if len(report["partitions"]) == 10 else "fail"
    record("validation_integrity", lambda: validate_card(folder))
    if child.returncode:
        checks["validation_integrity"] = "fail"
    report["child_exit"] = child.returncode
    if child.returncode == 0:
        rows = read(folder / "scorecard.json")["tasks"]
        report["task_status"] = {
            k: "pass" if k in rows and rows[k]["val_mean"] >= floor else "fail"
            for k, floor in report["floors"].items()
        }
    if (folder / "scorecard.json").exists():
        report["card_sha"] = sha(folder / "scorecard.json")
    if signature(arch, entry_mode) != sig or report["export_sha"] != sha(ck):
        raise RuntimeError("Code, data or encoder changed during validation")
    report["passed"] = all(z == "pass" for z in checks.values())
    save(path, report)
    if not report["passed"]:
        raise RuntimeError(str(checks))
    print("PASS", path, flush=True)


def inspect_environment():
    """Read-only checklist for the original Windows experiment installation."""
    import os
    from importlib.util import find_spec

    from eo_scorecard.datasets import CHESAPEAKE_CACHE, PANGAEA_CACHE, SEN1FLOODS_RAW
    from pd_here_stage76 import DEST as STAGE76

    from .data import OUT, ROOT
    from .model import SWIN_PATH, SWIN_SHA

    sys.path.extend(
        str(path)
        for path in (
            ROOT / "training-runs/pd_here/stage1_benchmark_suite",
            ROOT / "src/pd_here_s60",
        )
    )
    checks = {
        "CUDA": torch.cuda.is_available(),
        "bfloat16": torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
    }
    for name in (
        "eval_pd_here_stage68",
        "eval_pd_here_stage74",
        "evaluate_retrieval_300",
        "rasterio",
    ):
        checks[name] = find_spec(name) is not None
    paths = [
        OUT / "manifest.json",
        STAGE76 / "catalog.json",
        STAGE76.parent / "stage75_eo30k/split_5k_v1.json",
        STAGE76.parent / "stage65/panel.json",
        STAGE76.parent / "stage6_preflight/pairs_frozen_v2_ready.json",
        ROOT / "data/raw/chesapeake_naip/chesapeake_geobench_v02_reconversion",
        SEN1FLOODS_RAW / "data/flood_events/HandLabeled/S1Hand",
        ROOT / "data/raw/mados/splits",
        ROOT / "data/raw/hls_burn_scars/training",
        ROOT / "training-runs/pd_here/public_tests_baseline7/hls_official/split.json",
    ]
    checks.update({str(p.relative_to(ROOT)): p.exists() for p in paths})
    env = os.environ.get("LOCALAPPDATA")
    checks["LOCALAPPDATA/pd_here_mmap/cohort3478_0e06975b5611/meta.pt"] = (
        bool(env)
        and (Path(env) / "pd_here_mmap/cohort3478_0e06975b5611/meta.pt").is_file()
    )
    checks[str(SWIN_PATH.relative_to(ROOT)) + " (SHA256)"] = (
        SWIN_PATH.is_file() and sha(SWIN_PATH) == SWIN_SHA
    )
    for name, ok in checks.items():
        print("OK" if ok else "MISSING", name)
    return all(checks.values())

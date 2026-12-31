"""Gate 0. The real frozen validation Scorecard and spectral contrasts are mandatory."""

import gc
import statistics
import subprocess
import sys
import time
from copy import copy
from pathlib import Path

import torch

from .batch import allrows, bundle, frozen, prefetch_batches, scene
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
    rows = list(allrows(d, bad, 10))
    # Use one identical set of sources in every arm, with value and latent support.
    for batch_index in range(len(rows) // BS):
        subset = rows[batch_index * BS : (batch_index + 1) * BS]
        trial = bundle(
            d, subset, stats, 2750, device="cpu", cross=True, cross_latent=True
        )
        if (
            trial.cross is not None
            and trial.latent is not None
            and all(len(x[-1]) for x in trial.latent.maps)
        ):
            break
    else:
        raise ValueError("No batch covers all required supervision paths")
    del trial
    graph = GraphAccel(net)
    result = {}
    for mode in ("u", "j_nocj", "j_cj"):
        b = bundle(
            d, subset, stats, 2750, cross=mode != "u", cross_latent=mode == "j_cj"
        )
        if mode == "j_cj":
            assert all(len(x[-1]) for x in b.latent.maps)
        # Replay the scheduled batch through real CPU worker / CUDA transfer.
        torch.manual_seed(7903)

        def step(batch, accel, diag=False, mode=mode):
            net.zero_grad(set_to_none=True)
            m = net(batch, *weights(2750, mode), accel)
            diag = gradients(net, m) if diag and mode != "u" else {}
            if diag:
                for key in ("cross_y", "cross_f"):
                    if key in m:
                        grad = torch.autograd.grad(
                            m[key], net.encoder.entry.generate.weight, retain_graph=True
                        )[0]
                        assert torch.isfinite(grad).all() and grad.norm() > 0, key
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
        assert ge == le == 0, (ge, le)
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
            "coverage": coverage(d, b),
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
    schedule(opt, 1250, 14000)
    assert not opt.state
    return {
        "loss": loss,
        "gradients": len(ref),
        "thermal": True,
        "empty": True,
        "graph_error": 0,
    }


def check(mode="phys", seed=73):
    if not __debug__:
        raise RuntimeError("Gate requires all assertions")
    folder = gate_dir(mode, seed)
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "preflight.json"
    report = {"updates": 0, "seed": seed, "descriptor": mode, "passed": False}
    save(path, report)
    torch.use_deterministic_algorithms(True)
    c = read(DEST / "census.json")
    assert c["lock"] == lock() and c["geometry"] == sha(
        Path(__file__).with_name("geometry.py")
    )
    assert not any(
        c["audit"][k]
        for k in ("site_overlap", "parent_overlap", "forbidden_train", "geo_overlap")
    )
    sig = signature()
    report.update(
        signature=sig,
        gpu=torch.cuda.get_device_name(),
        floors={k: 0.8 * v for k, v in REFERENCE_VAL.items()},
    )
    save(path, report)
    d = Inputs()
    d.use_ids = mode == "id"
    stats, bad = frozen()
    torch.manual_seed(seed)
    net = Model(True, mode).cuda().eval()
    assert not any("patch_embed" in k for k in net.state_dict())
    versions = [p._version for p in net.parameters()]
    report["parameters"] = sum(p.numel() for p in net.encoder.parameters())
    health = report["health"] = {}
    amp = report["sensitivity"] = {}
    for name in ("S2_MSI", "S1_SAR", "L8_TIRS"):
        b = panel(d, stats, bad, name)
        z = diagnose(net.teacher, b, True)
        health[name] = dict(**z, ids=b.ids, ok=criteria(name, z))
        if name != "S1_SAR":
            amp[name] = sensitivity(
                net.teacher, b, *((0.05, 0.30) if name == "S2_MSI" else (290.0, 310.0))
            )
        del b
    report["inputs"] = inputs(d, net, stats, bad)
    report["contrasts"] = contrasts(net.teacher, d, stats, bad)
    save(path, report)
    print(report["contrasts"], flush=True)
    if not (
        all(x["ok"] for x in health.values())
        and report["contrasts"]["ok"]
        and all(
            v[k + "_rms_diff"] >= 0.05 and v[k + "_cos_distance"] > 1e-6
            for rows in amp.values()
            for v in rows.values()
            for k in ("tok", "C2")
        )
    ):
        raise RuntimeError(f"Failed representation checks. See {path}")
    report["cold"] = cold(d, net, stats, bad)
    report["benchmark"] = bench(d, net, stats, bad)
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
    save(path, report)
    del check_enc, net, d
    gc.collect()
    torch.cuda.empty_cache()
    # The child fits only the official frozen readout. Do not open held-out
    # cross-sensor pairs or select checkpoints by any test score.
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parents[1] / "eval_stage79_v3.py"),
            "validation",
            str(ck),
        ],
        check=True,
    )
    report["validation"] = validate_card(folder)
    report["card_sha"] = sha(folder / "scorecard.json")
    if signature() != sig or report["export_sha"] != sha(ck):
        raise RuntimeError("Code, data or encoder changed during validation")
    report["passed"] = True
    save(path, report)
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
        CHESAPEAKE_CACHE,
        SEN1FLOODS_RAW / "data/flood_events/HandLabeled/S1Hand",
        *(PANGAEA_CACHE / (name + ".pt") for name in ("sen1floods11", "hls", "mados")),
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

"""GPU 0 integration tests for the unified Stage 76 preset."""

import ctypes
import gc
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

import torch
import train_pd_here_stage76 as old
from pd_here import DEST, SHA, h1, train
from pd_here.spec import STAGE76, build, config, groups, identity, load_encoder, save

OUT = DEST.parent / "stage76_p1"
BASE = DEST.parent / "stage76"
RUN = BASE / "s76_5k16_f"
HUBER = replace(STAGE76, cross_loss_mode="huber_unc")
KEYS = ("fine", "deep", "self_f", "cross_x", "cross_f")


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def batch(data, epoch, workers=4):
    return next(
        train.lean_batches(
            data,
            data.plan(epoch),
            epoch,
            workers,
            end=1,
            latent=epoch >= 5,
            need_pair=epoch >= 5,
        )
    )


def late(data):
    net = build(STAGE76, False)
    net.load_state_dict(load(RUN / "resume.pt")["net"])
    net.cuda().train()
    opt = groups(net, STAGE76)
    # Replay one common RNG stream across paired single-backward measurements.
    old.seed()
    norms = {mode: [] for mode in ("legacy", "student_t", "huber_unc")}
    scale = []
    for i, pkg in enumerate(
        train.lean_batches(data, data.plan(15), 15, workers=4, end=12)
    ):
        net.spec = STAGE76
        with torch.random.fork_rng(devices=[0]):
            legacy = old.step(net, opt, pkg, 3750 + i, 4000, update=False)
        with torch.random.fork_rng(devices=[0]):
            student = train.step(net, opt, pkg, 3750 + i, 4000, update=False)
        diff(legacy, student)
        net.spec = HUBER
        huber = train.step(net, opt, pkg, 3750 + i, 4000, update=False)
        grad = net.head.film.out.weight.grad
        assert grad[0].abs().max() > 0
        scale.append(float(grad[1].abs().max()))
        for mode, metrics in zip(norms, (legacy, student, huber), strict=True):
            norms[mode].append(float(metrics["grad_norm"]))
    first = {k: v[0] for k, v in norms.items()}
    means = {k: sum(v) / len(v) for k, v in norms.items()}
    assert max(scale) == 0 and len(scale) == 12
    assert (
        abs(first["student_t"] - 45.43434) < 1e-5
        and abs(first["huber_unc"] - 3.09505) < 1e-5
    )
    assert (
        abs(means["student_t"] - 24.6344) < 1e-4
        and abs(means["huber_unc"] - 5.3991) < 1e-4
    )
    return {
        "method": "single backward, pre-clip, train mode, no update",
        "checkpoint": str(RUN / "resume.pt"),
        "start": 3750,
        "mask_seed_start": 226000,
        "seed": 73,
        "first": first,
        "mean_12": means,
        "per_batch": norms,
        "scale_grad_max": max(scale),
        "legacy_student_max_abs": 0.0,
    }


def run(tasks):
    old.seed()
    data = train.CompactData()
    for task in tasks:
        print(task, flush=True)
        result = globals()[task](data)
        print(result, flush=True)
        (OUT / (task + ".json")).write_text(
            json.dumps({"code": identity(), "result": result}, allow_nan=False)
        )
        gc.collect()
        torch.cuda.empty_cache()


def diff(a, b):
    assert a.keys() == b.keys()
    for k, x in a.items():
        y = b[k]
        assert (x is None) == (y is None), k
        if x is not None:
            assert torch.equal(x, y), (k, float((x - y).abs().max()))
    return 0.0


def products(data):
    from eo_scorecard.datasets import load_chesapeake_naip, load_sen1floods11_s1
    from eo_scorecard.readout import extract_pyramid_native
    from eval_eo_scorecard import FrozenEncoderAdapter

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

    result = {}
    for path in ("ema_ep00.pt", "s78_5k16_f/ema_last.pt"):
        result[path] = load_encoder(DEST / path)[1]["step"]
    net = build(STAGE76).cuda()
    ck = BASE / "ema_ep00.pt"
    path = save(net, OUT, 0)
    result["ep00"] = diff(load(path)["model"], load(ck)["model"])
    ref = FrozenEncoderAdapter(ck, "stage76", bridge, ev)
    auto = FrozenEncoderAdapter(path, "auto", bridge, ev)
    for name, loader in [("S1", load_sen1floods11_s1), ("NAIP", load_chesapeake_naip)]:
        ds = loader()
        z = ds["splits"]["train"]

        def features(ad, ds=ds, z=z):
            qa = z.get("qa")
            return dict(
                enumerate(
                    extract_pyramid_native(
                        ad.encode,
                        z["x"][:2],
                        ds["bands"],
                        ds["dx"],
                        ds["dy"],
                        qa=None if qa is None else qa[:2],
                    )
                )
            )

        result[name] = diff(features(ref), features(auto))
    return result


def audit(data):
    from copy import copy

    from eval_stage77_h1 import evaluate

    mini = copy(data)
    mini.split = {**data.split, "h1": data.split["h1"][:2]}
    net = build(STAGE76, False)
    net.load_state_dict(load(RUN / "resume.pt")["net"])
    net.cuda().eval()
    expected = evaluate(mini, net, legacy_stage76=True)
    assert expected["groups"]
    for spec in (STAGE76, HUBER):
        net.spec = spec
        assert h1.evaluate(mini, net) == expected
    panel = copy(data)
    panel.split = {
        **data.split,
        "h1": [
            g
            for g in data.split["h1"]
            if any(e[0] == "B" and e[3] for e in g["edges"].values())
        ],
    }
    assert len(panel.split["h1"]) == 40
    got = h1.evaluate(panel, net)["groups"]
    frozen = json.loads((RUN / "h1_cond.json").read_bytes())["groups"]
    keys = [k for k in frozen if k.startswith("B/")]
    assert keys
    for k in keys:
        assert got[k] == frozen[k], (
            k,
            [
                (m, x, frozen[k]["mean"].get(m))
                for m, x in got[k]["mean"].items()
                if x != frozen[k]["mean"].get(m)
            ][:3],
        )
    return {"two_sites_both_modes": 0.0, "panel_B_40": 0.0, "groups": keys}


def grads(net):
    return {k: p.grad for k, p in net.named_parameters()}


def parity(data):
    from pd_here_stage73.batch import peers, prepare

    net = build(STAGE76).cuda().train()
    ref = old.create("f")
    opt = groups(net, STAGE76)
    assert [
        (g["peak"], g["start"], g["weight_decay"], g["fused"]) for g in opt.param_groups
    ] == [(x, s, 0.04, True) for x, s in [(3e-5, 5), (6e-5, 1), (2e-4, 0)]]
    result = {"groups": [len(g["params"]) for g in opt.param_groups]}
    pkg = batch(data, 10)
    with torch.no_grad():
        with torch.random.fork_rng(devices=[0]):
            a, b, *_ = old.single_losses(ref, pkg[0], True)
        x, y, *_ = train.single_losses(net, pkg[0], True)
        result["levels"] = diff(dict(enumerate(a)), dict(enumerate(x)))
        result["deep_map"] = diff({"deep": b}, {"deep": y})
    raw = []
    clip = torch.nn.utils.clip_grad_norm_

    def capture(params, *args, **kw):
        params = list(params)
        raw.append(
            {i: p.grad.clone() for i, p in enumerate(params) if p.grad is not None}
        )
        return clip(params, *args, **kw)

    with patch.object(torch.nn.utils, "clip_grad_norm_", capture):
        with torch.random.fork_rng(devices=[0]):
            r = old.step(ref, old.make_opt(ref), pkg, 2500, 4000)
        m = train.step(net, opt, pkg, 2500, 4000)
    result["full_grad"] = diff(*raw)
    result["clipped_grad"] = diff(grads(net), grads(ref))
    result["step"] = diff(r, m)
    result["losses"] = {k: float((r[k] - m[k]).abs()) for k in KEYS}
    for name in ("encoder", "teacher", "head", "readout"):
        result[name] = diff(
            getattr(ref, name).state_dict(), getattr(net, name).state_dict()
        )
    panel = train.frozen_panel()
    pb = prepare([peers(panel, "s2_landsat", k)[0] for k in range(16)], 0, full=True)
    with torch.random.fork_rng(devices=[0]):
        stats = old.fixed_probe(net.teacher, panel)
    assert stats == train._fixed_probe_cached(net.teacher, pb)
    result["fixed_probe"] = 0.0
    return result


def graph(data):
    net = build(STAGE76).cuda().train()
    ref = old.create("f")
    opt = groups(net, STAGE76)
    ropt = old.make_opt(ref)
    accel = train.GraphAccel(net)
    results = {}
    for ep in (0, 1, 5, 10):
        pkg = batch(data, ep)
        with torch.random.fork_rng(devices=[0]):
            r = old.step(ref, ropt, pkg, ep * 250, 4000, False)
        m = train.step(net, opt, pkg, ep * 250, 4000, False, accel=accel)
        delta = {k: abs(float(r[k]) - float(m[k])) for k in KEYS if k in r}
        print(ep, delta, flush=True)
        assert all(d == 0 or (k == "cross_f" and d < 1e-3) for k, d in delta.items())
        results[str(ep + 1)] = delta
        if ep < 2 or ep == 10:
            net.arm = "u" if ep == 10 else "f"
            controls = []
            for spec in (STAGE76, HUBER):
                net.spec = replace(spec, arm=net.arm)
                with torch.random.fork_rng(devices=[0]):
                    val = train.step(net, opt, pkg, ep * 250, 4000, False, accel=accel)
                controls.append(
                    {
                        **val,
                        **{
                            k: g.clone() for k, g in grads(net).items() if g is not None
                        },
                    }
                )
            results[f"control_{net.arm}_{ep + 1}"] = diff(*controls)
            net.spec = STAGE76
    return results


def memory():
    # PROCESS_MEMORY_COUNTERS_EX, x64
    counters = (ctypes.c_size_t * 10)()
    size = ctypes.sizeof(counters)
    assert ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.c_void_p(-1), ctypes.byref(counters), size
    )
    return counters[2], counters[9]


def speed(data):
    net = build(HUBER).cuda().train()
    opt = groups(net, HUBER)
    accel = train.GraphAccel(net)
    stream = train.lean_batches(data, data.plan(10), 10, workers=4, end=35)
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for i in range(30):
        if i == 10:
            torch.cuda.synchronize()
            start = time.perf_counter()
        train.step(net, opt, next(stream), 2500 + i, 4000, update=True, accel=accel)
        samples.append(memory())
    torch.cuda.synchronize()
    ms = (time.perf_counter() - start) * 50
    stream.close()
    return {
        "ms_step": ms,
        "s_epoch": ms / 4,
        "alloc_GiB": torch.cuda.max_memory_allocated() / 2**30,
        "reserved_GiB": torch.cuda.max_memory_reserved() / 2**30,
        "WS_GiB": max(x for x, y in samples) / 2**30,
        "private_GiB": max(y for x, y in samples) / 2**30,
        "warmup": 10,
        "steps": 20,
        "workers": 4,
        "gpu": torch.cuda.get_device_name(),
    }


def replay(data):
    net = build(HUBER).cuda().train()
    opt = groups(net, HUBER)
    accel = train.GraphAccel(net)
    plan = data.plan(10)

    def batches(w):
        return train.lean_batches(data, plan, 10, workers=w, end=5)

    samples = []
    for w in (1, 4):
        with torch.random.fork_rng(devices=[0]):
            values = {}
            for i, pkg in enumerate(batches(w)):
                m = train.step(net, opt, pkg, 2500 + i, 4000, False, accel=accel)
                values.update({str(i) + k: v.clone() for k, v in m.items()})
            samples.append(
                {
                    **values,
                    **{k: g.clone() for k, g in grads(net).items() if g is not None},
                }
            )
    result = {"workers_1_4": diff(*samples)}
    sig = (identity(), SHA, config(HUBER))
    with TemporaryDirectory(dir=OUT) as tmp:
        path = Path(tmp) / "resume.pt"
        stream = batches(4)
        train.step(net, opt, next(stream), 2500, 4000, accel=accel)
        train.checkpoint(path, net, opt, 2501, sig, [])
        m = train.step(net, opt, next(stream), 2501, 4000, accel=accel)
        stream.close()
        new = build(HUBER, False).cuda().train()
        newopt = groups(new, HUBER)
        i, *_ = train.restore(path, new, newopt, sig)
        pkg = next(train.lean_batches(data, plan, 10, workers=4, start=1, end=2))
        r = train.step(new, newopt, pkg, i, 4000, accel=train.GraphAccel(new))
        result["resume_loss"] = diff(m, r)
        result["resume_state"] = diff(net.state_dict(), new.state_dict())
    return result


TASKS = ("products", "audit", "parity", "graph", "replay", "speed", "late")


def finish():
    import subprocess

    files = [
        "scripts/pd_here",
        "scripts/train_pd_here.py",
        "scripts/verify_pd_here.py",
        "scripts/eval_pd_here_h1.py",
        "scripts/eval_eo_scorecard.py",
        "scripts/verify_pd_here_stage76.py",
    ]
    subprocess.run(["ruff", "check", *files], check=True)
    report = {
        "code": identity(),
        "split_sha": SHA,
        "gpu": 0,
        "ruff_errors": 0,
        "spec": config(HUBER),
    }
    for key in TASKS:
        item = json.loads((OUT / (key + ".json")).read_bytes())
        assert item["code"] == report["code"]
        report[key] = item["result"]
    report["passed"] = True
    path = OUT / "gate0_verified.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
    tmp.replace(path)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    if not sys.argv[1:]:
        run(TASKS)
        finish()
    elif sys.argv[1:] == ["finish"]:
        finish()
    else:
        assert set(sys.argv[1:]) <= set(TASKS)
        run(sys.argv[1:])

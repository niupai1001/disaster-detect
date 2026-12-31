from .runtime import *
from .evaluation import ScoreAdapter, h1, temporal_delta, probe, load_encoder
from .physics import UNITS
from .batch import scene
from unittest.mock import patch
from tempfile import TemporaryDirectory
from copy import copy
from dataclasses import replace
import sys, gc, statistics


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

        ad = ScoreAdapter(path, "stage79_v3", ref, ev)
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
        b = scene([v], [v.q], [d.obs[i]], stats, "cuda")

        def sub(ix):
            a = copy(b)
            for k in ("x", "qa", "vis"):
                setattr(a, k, getattr(b, k)[:, :, ix])
            a.raw = tuple(x if j == 2 else x[:, ix] for j, x in enumerate(b.raw))
            a.scale = b.scale[:, ix]
            return a

        ent = enc.entry
        traces = []
        hook = ent.proj.register_forward_hook(lambda m, args, y: traces.append(y))
        tok = ent(b)[0]
        hook.remove()

        def rms(x):
            return float(x.square().mean().sqrt())

        order = list(range(len(v.bands)))
        e = float((tok - ent(sub(order[::-1]))[0]).abs().max())
        assert e < 1e-5, e
        sp = sub(order)
        sp.vis[:, ::2, 0] = False
        empty = sub(order)
        empty.vis.zero_()
        assert torch.equal(enc.tokens(empty)[0], enc.mask.expand(1, 56, 56, -1))
        row = dict(
            n=len(order),
            perm=e,
            duplicate=rms(tok - ent(sub(order + [0]))[0]),
            sparse=rms(tok - ent(sp)[0]),
            pre=rms(traces[0]),
            post=rms(tok),
            C0=rms(enc(b)[0][0]),
        )
        if p in ("S2_MSI", "L8_OLI"):
            errors = []
            for j, band in enumerate(v.bands):
                phy = band.physics
                if not phy.srf.samples:
                    continue
                a = np.array(phy.srf.samples)
                x = a[:, 0] * UNITS[phy.srf.unit]
                w = a[:, 2].clip(0) * a[:, 3].clip(0)
                keep = (x > 0) & (w > 0) & np.isfinite(x + w)

                def integral(x, w):
                    h = ent.operator.phi(
                        torch.as_tensor(x, device="cuda", dtype=torch.float32)[:, None]
                    )
                    w = torch.as_tensor(w, device="cuda", dtype=torch.float32)
                    return (h * w[:, None]).sum(0) / w.sum()

                full = integral(np.log(x[keep]), w[keep])
                approx = integral(*b.raw[0][0, j].T)
                errors.append(float((full - approx).norm() / full.norm()))
            assert errors and max(errors) < 0.01
            row["srf_errors"] = errors
            base = enc(b)[0][2]
            b.raw[0].zero_()
            b.raw[1][..., 4] = 0
            row["hidden_srf_C2_delta"] = rms(enc(b)[0][2] - base)
            assert math.isfinite(row["hidden_srf_C2_delta"])
        out[p] = row
    assert len(out) == 4
    return out


def bench(d, net, stats, bad):
    net.train()
    rows = list(allrows(d, bad, 10))
    graph = GraphAccel(net)
    result = {}
    for mode in ("u", "j_nocj", "j_cj"):
        b = bundle(
            d, rows[:20], stats, 2750, cross=mode != "u", cross_latent=mode == "j_cj"
        )
        if mode == "j_cj":
            assert all(len(x[-1]) for x in b.latent.maps)
        # Replay the scheduled batch through real CPU worker / CUDA transfer.
        torch.manual_seed(7903)

        def step(accel, diag=False):
            net.zero_grad(set_to_none=True)
            m = net(b, *weights(2750, mode), accel)
            diag = gradients(net, m) if diag and mode != "u" else {}
            m["total"].backward()
            return m, diag

        with torch.random.fork_rng():
            m, diag = step(None, True)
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
                [(2750, 0)],
                cross_fn=lambda _: mode != "u",
                cross_latent_fn=lambda _: mode == "j_cj",
            )
        )
        torch.cuda.reset_peak_memory_stats()
        test, _ = step(graph)
        test = {k: x.detach() for k, x in test.items()}
        for k in ("fine", "deep", "self_f"):
            if mode != "u":
                assert float(test[k]) == result["u"]["loss"][k]
        if mode == "j_cj":
            for k in ("bg", "loc"):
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
            step(graph)
            torch.cuda.synchronize()
            times.append(1000 * (time.perf_counter() - start))
        result[mode] = dict(
            gradient_max=ge,
            loss_max=le,
            finite_tensors=sum(p.grad is not None for p in net.parameters()),
            loss={k: float(x.detach()) for k, x in m.items()},
            ms=times[1:],
            median=statistics.median(times[1:]),
            alloc=torch.cuda.max_memory_allocated() / 2**30,
            reserved=torch.cuda.max_memory_reserved() / 2**30,
            grad=diag,
            coverage=coverage(d, b),
        )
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
    return dict(loss=loss, gradients=len(ref), thermal=True, empty=True, graph_error=0)


def check():
    torch.use_deterministic_algorithms(True)
    c = read(DEST / "census.json")
    assert c["lock"] == lock() and c["geometry"] == sha(
        Path(__file__).with_name("geometry.py")
    )
    sig = signature()
    assert not any(
        c["audit"][k]
        for k in ("site_overlap", "parent_overlap", "forbidden_train", "geo_overlap")
    )
    report = dict(
        signature=sig,
        updates=0,
        gpu=torch.cuda.get_device_name(),
        census=c,
        passed=False,
    )
    save(DEST / "preflight.json", report)
    d = Inputs()
    stats, bad = frozen()
    legacy = read(OUT / "stats.json")["stats"]
    assert stats.keys() == legacy.keys() and all(
        row[2:] == legacy[k][2:] for k, row in stats.items()
    )
    c0, s0 = torch.tensor([v[:2] for v in stats.values()], device="cuda").T
    x = c0 + s0 * torch.linspace(-8, 8, 129, device="cuda")[:, None]
    rev = inverse(transform(x, c0, s0), c0, s0)
    report["roundtrip_scale_error"] = float(((x - rev).abs() / s0).max())
    assert report["roundtrip_scale_error"] < 1e-4
    from .health import panel, sensitivity

    health = report["health"] = {}
    amp = report["sensitivity"] = {}

    for desc in ["phys", "id"]:
        torch.manual_seed(73)
        net = Model(True, desc).cuda().eval()
        assert not any("patch_embed" in k for k in net.state_dict())
        versions = [p._version for p in net.parameters()]
        report[desc + "_params"] = sum(p.numel() for p in net.encoder.parameters())
        if desc == "phys":
            for name in ("S2_MSI", "S1_SAR", "L8_TIRS"):
                b = panel(d, stats, bad, name)
                z = diagnose(net.teacher, b, True)
                health[name] = dict(**z, ids=b.ids, ok=criteria(name, z))
                if name != "S1_SAR":
                    amp[name] = sensitivity(
                        net.teacher,
                        b,
                        *((0.05, 0.3) if name == "S2_MSI" else (290.0, 310.0)),
                    )
                print(name, z, health[name]["ok"], amp.get(name), flush=True)
                del b
            save(DEST / "preflight.json", report)
            assert all(x["ok"] for x in health.values())
            assert all(
                v[k + "_rms_diff"] >= 0.05 and v[k + "_cos_distance"] > 1e-6
                for rows in amp.values()
                for v in rows.values()
                for k in ("tok", "C2")
            )
            report["inputs"] = inputs(d, net, stats, bad)
            print(report["inputs"], flush=True)
        report[desc + "_cold"] = cold(d, net, stats, bad)
        report[desc] = bench(d, net, stats, bad)
        assert versions == [p._version for p in net.parameters()]
        save(DEST / "partial.json", report)
        net.zero_grad(set_to_none=True)
        net.eval()
        gc.collect()
        torch.cuda.empty_cache()
        if desc == "phys":
            with TemporaryDirectory(dir=DEST) as tmp:
                ck = Path(tmp) / "enc.pt"
                export_encoder(net.teacher, ck, stats)
                enc, _ = load_encoder(ck)
                report["scorecard"] = score(ck)
                print("scorecard", report["scorecard"], flush=True)
                report["h1"] = h1(d, net, stats, True, 2)
                report["temporal"] = temporal_delta(d, net, stats, 2)
                assert report["temporal"] and report["h1"]["batches"] == 2
                print("temporal", report["temporal"], flush=True)
                report["probe"] = probe(d, enc, stats, 2)
                assert report["probe"]["fit_sources"] == 16
                del enc
        if desc == "phys":
            state = {k: x.cpu().clone() for k, x in net.teacher.state_dict().items()}
        del net
        gc.collect()
        torch.cuda.empty_cache()
    assert signature() == sig
    from .model import Encoder

    enc = Encoder(False, "phys")
    enc.load_state_dict(state)
    folder = DEST / "s79v3_ep00_fixed"
    folder.mkdir(exist_ok=True)
    path = folder / "ema_0.pt"
    export_encoder(enc, path, stats, 0)
    check_enc, meta = load_encoder(path, device="cpu")
    assert meta["step"] == 0 and all(
        torch.equal(state[k], x) for k, x in check_enc.state_dict().items()
    )
    report["export_sha"] = sha(path)
    report["passed"] = True
    save(DEST / "preflight.json", report)
    print("PASS", flush=True)

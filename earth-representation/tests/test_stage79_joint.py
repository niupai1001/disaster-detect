"""No network, weights, official data or CUDA needed. These are mechanism checks."""

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

BASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BASE / "scripts"), str(BASE / "src")]

from pd_here_stage68.data import Band, View, radar, sensor, thermal
from pd_here_stage79_v3 import evaluation as ev
from pd_here_stage79_v3 import physics as ph
from pd_here_stage79_v3 import runtime
from pd_here_stage79_v3.batch import allrows, bundle, scene
from pd_here_stage79_v3.data import (
    REFERENCES,
    inverse,
    params,
    save,
    sha,
    transform,
    visible,
)
from pd_here_stage79_v3.geometry import eligible, latent, stratum
from pd_here_stage79_v3.health import contrasts, linear_contrast
from pd_here_stage79_v3.model import Entry, Model

from encoder_v4.data import Attribute, Physics

CENTERS = (0.49, 0.56, 0.665, 0.705, 0.74, 0.783, 0.842, 0.865, 1.61, 2.19)


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    # Even if run on the actual server these tests never touch a registered experiment.
    monkeypatch.setattr(ph, "DEST", tmp_path)
    monkeypatch.setattr(runtime, "DEST", tmp_path)
    ph.vocab.cache_clear()
    ph.identity_map.cache_clear()
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(73)
        yield
    torch.set_num_threads(threads)
    ph.vocab.cache_clear()
    ph.identity_map.cache_clear()


def view(bands=None, pitch=10.0, date="2023-06-12", n=224):
    bands = bands or tuple(Band(sensor(c, 0.03, 10)) for c in CENTERS)
    x = torch.rand(len(bands), n, n)
    return View(x, torch.ones_like(x, dtype=torch.bool), bands, pitch, pitch, date)


def pack(v, meta=None, q=None):
    return scene([v], [v.q if q is None else q], [meta or {}], REFERENCES, "cpu")


def sensor_row(p, date="2023-06-12"):
    return {"payload": p, "acq_date": date, "window_days": 0}


def test_measured_srf_nominal_and_unknown():
    srf = Attribute(
        "observed",
        "nm",
        "test",
        (),
        ((470, 0, 1.0, 2.0), (500, 0, 0.5, 2.0), (570, 0, 0.25, 4.0)),
    )
    p = replace(sensor(0.51, 0.045, 10), srf=srf)
    z, m = ph.spectrum(p)
    direct = np.exp(1j * np.log(np.array([0.47, 0.5, 0.57]))[:, None] * ph.OMEGA)
    np.testing.assert_allclose(
        z, (2 * direct[0] + direct[1] + direct[2]) / 4, atol=1e-12
    )
    assert m[4]
    nominal, fields = ph.spectrum(sensor(0.51, 0.045, 10))
    np.testing.assert_allclose(nominal, np.exp(1j * ph.OMEGA * np.log(0.51)))
    assert not fields[4] and fields[3]
    est = replace(p, srf=replace(p.srf, status="estimated"))
    np.testing.assert_array_equal(ph.spectrum(est)[0], nominal)
    empty, flags = ph.spectrum(Physics())
    assert not any(flags[2:5]) and np.all(empty == 1)
    assert not ph.spectrum(p, False)[1][4]


def test_exact_joint_integral_with_equal_marginals():
    a = [(0.48, -2, 3, -1, 0.5), (0.665, 2, -3, 1, 0.5)]
    b = [(0.665, -2, 3, -1, 0.5), (0.48, 2, -3, 1, 0.5)]
    # Identical per-axis marginals, different couplings.
    expected = np.mean(
        [
            np.exp(
                1j
                * (
                    np.log(u) * ph.OMEGA
                    + x * ph.KXY[:, 0]
                    + y * ph.KXY[:, 1]
                    + dt * ph.OT
                )
            )
            for u, x, y, dt, _ in a
        ],
        0,
    )
    np.testing.assert_allclose(ph.joint_response(a), expected, atol=1e-12)
    assert not np.allclose(ph.joint_response(a), ph.joint_response(b))
    v = view((Band(sensor(0.5, 0.03, 10)),))
    net = Entry("phys")

    def run(nodes):
        out = pack(v, {"joint_response": {"0": nodes}})
        return net(out)[0]

    assert not torch.allclose(run(a), run(b))
    with pytest.raises(ValueError):
        pack(v, {"joint_response": {"0": a}, "temporal_samples": [(0, 1)]})


def test_separable_response_equals_full_product_quadrature():
    srf = Attribute(
        "observed", "um", "test", (), ((0.47, 0, 1.0, 1.0), (0.55, 0, 1.0, 1.0))
    )
    psf = Attribute("observed", "m", "test", (), ((-1, 2, 1.0, 1.0), (1, -2, 1.0, 1.0)))
    p = replace(sensor(0.51, 0.045, 10), srf=srf, psf=psf)
    v = view((Band(p),))
    nodes = [
        (u, x, y, t, 1.0)
        for u in (0.47, 0.55)
        for x, y in ((-1, 2), (1, -2))
        for t in (-5, 3)
    ]
    a = pack(v, {"temporal_samples": [(-5, 1), (3, 1)]})
    b = pack(v, {"joint_response": {0: nodes}})
    torch.testing.assert_close(a.raw[0], b.raw[0])
    z, _ = ph.time_response(v.date, 8, True, (), True)
    u, _ = ph.time_response(v.date, 8, True, (), False)
    np.testing.assert_allclose(z, u * np.sinc(8 * ph.OT / (2 * np.pi)))


def test_dynamic_weights_permutation_mask_and_units():
    v = view()
    a = pack(v)
    entry = Entry("phys")
    tok, ok, d = entry(a)
    w = entry.kernels(d)
    assert w.shape == (1, 10, 128, 17) and ok.all()
    torch.testing.assert_close(
        w.mean(-2), torch.zeros_like(w.mean(-2)), atol=1e-6, rtol=0
    )
    assert (w < 0).any() and (w > 0).any()
    torch.testing.assert_close(tok, entry(a, reference=True)[0], atol=2e-5, rtol=2e-5)
    order = torch.randperm(len(v.bands))
    perm = replace(
        v, x=v.x[order], q=v.q[order], bands=tuple(v.bands[i] for i in order)
    )
    torch.testing.assert_close(tok, entry(pack(perm))[0], atol=2e-5, rtol=2e-5)
    a.raw[-1].fill_(999)
    torch.testing.assert_close(tok, entry(a)[0])
    a.vis[:, :, 1] = False
    first = entry(a)[0]
    a.x[:, :, 1] = float("nan")
    torch.testing.assert_close(first, entry(a)[0])
    a.vis.zero_()
    assert not entry(a)[1].any()
    for alt in (
        replace(v, pitch=20),
        replace(v, native_bands=(30,) * 10),
        replace(v, date="2023-07-12"),
        replace(v, window=8),
        replace(v, date=None),
    ):
        assert not torch.allclose(w, entry.kernels(entry.operator(pack(alt).raw)))
    v = view(thermal())
    a = entry(pack(replace(v, x=v.x.fill_(290.0))))[0]
    b = entry(pack(replace(v, x=v.x.fill_(310.0))))[0]
    assert (a - b).square().mean().sqrt() > 0.05
    radar_d = entry(pack(view(radar())))[2]
    assert not torch.equal(radar_d[0, 0], radar_d[0, 1])


def test_nominal_width_visibility_and_no_srf_fabrication():
    v = view((Band(sensor(0.5, 0.02, 10)),))
    u = replace(v, bands=(Band(sensor(0.5, 0.06, 10)),))
    a, b = pack(v), pack(u)
    torch.testing.assert_close(a.raw[0], b.raw[0])
    op = ph.Operator("phys")
    assert not torch.allclose(op(a.raw), op(b.raw))
    for seed in range(8):
        q = visible(v, "key", seed)
        assert q.any() and not q.all()
        assert torch.equal(q, visible(u, "key", seed))


def test_scaling_inverse_and_dn_no_hidden_leakage():
    ref, soft, offset = torch.tensor(list(REFERENCES.values())).T
    x = offset + soft * torch.linspace(-8.0, 8.0, 100)[:, None]
    torch.testing.assert_close(
        x, inverse(transform(x, ref, soft, offset), ref, soft, offset)
    )
    v = view((Band(sensor(0.56, 0.065, 1), "dn"),))
    q = v.q.clone()
    q[:, :112] = False
    a = params(v, q, REFERENCES)
    b = params(replace(v, x=v.x.masked_fill(~q, 1.0e5)), q, REFERENCES)
    assert a == b and 0 < a[0][1] < 1


def test_direction_and_same_satellite_edges():
    a, b = sensor_row("L8_OLI"), sensor_row("L8_TIRS")
    assert eligible(a, b) and not eligible(a, b, True) and not eligible(b, a, True)
    assert stratum(a, b) == "landsat" and eligible(a, sensor_row("SLSTR_LST"), True)
    assert not eligible(sensor_row("S2_MSI"), b)
    d = NS(
        m={
            "train": ["s"],
            "by": {"s": ["a", "b", "c"]},
            "eligible": {"s": [("a", "b", 100), ("a", "c", 100)]},
        },
        obs={"a": a, "b": b, "c": sensor_row("SLSTR_LST")},
        exclude=True,
    )
    assert list(allrows(d, set(), 0)) == [("a", [("c", 100)])]
    v = view(thermal())
    u = replace(v, date="2023-07-12", pitch=20)
    x, y = pack(v).raw, pack(u).raw
    index = torch.zeros(1, 2, dtype=torch.long)
    ab, ba = ph.relative(x, y, index), ph.relative(y, x, index)
    torch.testing.assert_close(ab[..., :8], -ba[..., :8])
    assert ab[0, 0, 0] > 0 and ab[0, 0, 4] > 0
    assert all(len(row[0]) == 0 for row in latent(u, v, u.q))
    assert all(len(row[0]) > 0 for row in latent(v, u, v.q))
    sparse = v.q.clone()
    sparse[:, :, ::2] = False
    assert all(len(row[0]) == 0 for row in latent(v, replace(v, q=sparse), v.q))


def test_masked_single_band_and_unusable_dn_pair():
    views = {"s": view(thermal()), "d": view((Band(sensor(0.5, 0.05, 1), "dn"),))}
    d = NS(get=views.get, obs={"s": sensor_row("SLSTR_LST"), "d": sensor_row("NAIP")})
    b = bundle(d, [("s", [("d", 160)])], REFERENCES, 73, "cpu", True, False)
    assert b.cross is None and b.vis.any() and (b.qa & ~b.vis).any()


def test_physics_and_identity_share_common_initialization(tmp_path):
    save(tmp_path / "census.json", {"vocab": [["S2_MSI", 0]], "identity_map": {}})
    torch.random.default_generator.manual_seed(71)
    physical = Entry("phys")
    torch.random.default_generator.manual_seed(71)
    ident = Entry("id")
    assert torch.equal(ident.generate.weight, physical.generate.weight)
    v = view((Band(sensor(0.56, 0.06, 10)),))
    a = pack(v, sensor_row("S2_MSI"))
    b = pack(replace(v, bands=(Band(sensor(0.87, 0.06, 10)),)), sensor_row("S2_MSI"))
    a.raw = ph.physical([v], [sensor_row("S2_MSI")], "cpu", identity=True)
    b.raw = ph.physical(
        [replace(v, bands=(Band(sensor(0.87, 0.06, 10)),))],
        [sensor_row("S2_MSI")],
        "cpu",
        identity=True,
    )
    assert a.raw[-1].item() == 1
    torch.testing.assert_close(ident(a)[0], ident(b)[0])
    assert not torch.equal(physical(a)[0], physical(b)[0])


def test_real_backbone_two_targets_gradients_and_export(tmp_path, monkeypatch):
    views = {"a": view(), "b": view(radar()), "c": view(thermal(), date="2023-07-01")}
    views["c"].x.mul_(10).add_(290)
    obs = {
        k: sensor_row(p, v.date)
        for (k, v), p in zip(views.items(), ("S2_MSI", "S1_SAR", "SLSTR_LST"))
    }
    d = NS(get=views.get, obs=obs)
    rows = [("a", [("b", 160.0), ("c", 160.0)])]
    b = bundle(d, rows, REFERENCES, 73, "cpu", True, True)
    assert b.cross.n_dirs == 2 and len(b.latent.src) == 2
    net = Model(False).eval()
    assert not any("patch_embed" in k for k in net.state_dict())
    net.encoder.layers.requires_grad_(False)
    # Keep the final stage live to detect a detached backbone, not just a live input.
    net.encoder.layers[-1].requires_grad_(True)
    calls = []
    hook = net.encoder.register_forward_hook(
        lambda mod, inputs, outputs: calls.append(outputs[0])
    )
    loss = net(b, 0.5, 0.5)
    hook.remove()
    assert len(calls) == 1 and [list(x.shape) for x in calls[0]] == [
        [1, k * k, c] for k, c in zip((56, 28, 14, 7), (128, 256, 512, 1024))
    ]
    assert set(loss) == {"fine", "deep", "self_f", "cross_y", "cross_f", "total"}
    torch.testing.assert_close(
        loss["total"],
        loss["fine"]
        + 0.5 * (loss["deep"] + loss["self_f"] + loss["cross_y"])
        + 0.25 * loss["cross_f"],
    )
    for name, term in loss.items():
        assert torch.isfinite(term)
        if name != "total":
            w, phase = torch.autograd.grad(
                term,
                [
                    net.encoder.entry.generate.weight,
                    net.encoder.entry.operator.phase.weight,
                ],
                retain_graph=True,
            )
            assert all(torch.isfinite(p).all() and p.norm() > 0 for p in (w, phase)), (
                name
            )
    for key in ("cross_y", "cross_f"):
        g = torch.autograd.grad(
            loss[key],
            net.encoder.layers[-1].blocks[-1].mlp.fc2.weight,
            retain_graph=True,
        )[0]
        assert torch.isfinite(g).all() and g.norm() > 0
    loss["total"].backward()
    assert all(p.grad is None for p in net.teacher.parameters())
    with torch.no_grad():
        other = bundle(d, [("a", [])], REFERENCES, 73, "cpu", False)
        assert torch.equal(other.vis, b.vis)
        out = net.encoder(other)[0]
        for f, g in zip(calls[0], out):
            torch.testing.assert_close(f, g)
        assert set(net(other, 0, 0)) == {"fine", "deep", "total"}
    monkeypatch.setattr(ev, "DEST", tmp_path)
    monkeypatch.setattr(ev, "OUT", tmp_path)
    monkeypatch.setattr(ev, "frozen", lambda: (REFERENCES, set()))
    for name in ("manifest", "census"):
        save(tmp_path / (name + ".json"), {})
    file = tmp_path / "step0.pt"
    ev.export_encoder(net.teacher, file, REFERENCES)
    enc, meta = ev.load_encoder(file, device="cpu")
    assert meta["version"] == 5 and meta["step"] == 0
    with torch.no_grad():
        torch.testing.assert_close(enc(other)[0][2], out[2])

    (tmp_path / "manifest.json").unlink()
    (tmp_path / "census.json").unlink()
    deployed, _ = ev.load_encoder(file, device="cpu", for_inference=True)
    single = deployed.encode_views([views["a"]], [obs["a"]])
    with torch.no_grad():
        torch.testing.assert_close(single[2], net.encoder(other, full=True)[0][2])


def test_contrasts_by_site_and_negative_control():
    # Oracle values check diagnostic indexing, valid area, train/test separation and R².
    class Oracle:
        def tokens(self, b, full):
            h = b.x.mean(-1).reshape(-1, 56, 56, 10)
            return h, torch.eye(10).expand(len(h), -1, -1)

        def backbone_forward(self, h):
            return [
                torch.nn.functional.avg_pool2d(h.permute(0, 3, 1, 2), k)
                .flatten(2)
                .transpose(1, 2)
                for k in (1, 2, 4)
            ]

    sites = {str(j): [f"anc_s2:{j}"] for j in range(32)}
    obs = {ids[0]: sensor_row("S2_MSI") for ids in sites.values()}
    d = NS(m={"by": sites, "train": list(sites)}, obs=obs, get=lambda _: view())
    result = contrasts(Oracle(), d, REFERENCES, set(), "cpu")
    assert result["ok"] and result["scores"]["C2"]["nir_swir2"]["lower95"] > 0.999
    blind = linear_contrast(
        [(torch.ones(15, 2), torch.randn(15, 2)) for _ in range(32)]
    )
    assert all(z["lower95"] <= 0 for z in blind.values())


def test_preflight_cannot_reuse_stale_or_failed_scores(monkeypatch):
    folder = runtime.gate_dir("phys", 73)
    with pytest.raises(RuntimeError):
        runtime.require_gate("phys", 73)
    folder.mkdir()
    save(folder / "preflight.json", {"passed": False})
    with pytest.raises(RuntimeError):
        runtime.require_gate("phys", 73)
    monkeypatch.setattr(runtime, "signature", lambda: {"v": 1})
    file = folder / "ema_0.pt"
    file.write_bytes(b"fixture")
    card = {
        "name": folder.name,
        "adapter": "stage79_v3",
        "split": "val",
        "sha256": sha(file),
        "epochs": 40,
        "seeds": runtime.PROBE_SEEDS,
        "tasks": {
            k: {
                "status": "OK",
                "val_mean": v,
                "seeds": runtime.PROBE_SEEDS,
                "val_scores": [v] * 3,
            }
            for k, v in runtime.REFERENCE_VAL.items()
        },
    }
    save(folder / "scorecard.json", card)
    report = {
        "passed": True,
        "seed": 73,
        "export_sha": sha(file),
        "card_sha": sha(folder / "scorecard.json"),
        "updates": 0,
        "signature": runtime.signature(),
        "descriptor": "phys",
        "validation": runtime.validate_card(folder),
    }
    save(folder / "preflight.json", report)
    assert runtime.require_gate("phys", 73) == folder
    for mode, seed in [("phys", 173), ("id", 73)]:
        with pytest.raises(RuntimeError):
            runtime.require_gate(mode, seed)
    card["tasks"]["mados"]["val_mean"] = 0
    card["tasks"]["mados"]["test_mean"] = 100
    save(folder / "scorecard.json", card)
    with pytest.raises(ValueError):
        runtime.validate_card(folder)
    with pytest.raises(RuntimeError):
        runtime.require_gate("phys", 73)


def test_budget_warmup_and_modes():
    assert runtime.weights(0, "u") == runtime.weights(1250, "j_cj") == (0, 0)
    assert runtime.weights(1750, "j_cj") == (0.5, 0)
    assert runtime.weights(4000, "j_cj") == (0.5, 0.5)
    assert runtime.weights(4000, "u") == (0.5, 0)


def test_resampled_scorecard_uses_working_grid_and_native_pitch():
    raw = torch.rand(2, 1, 160, 112)
    seen = []

    def extract(x, bands, dx, dy, mask, *, grid):
        seen.append((dx, dy, grid))
        assert x.shape[-2:] == (224, 224)
        return [x.new_zeros((2, s * s, 4)) for s in (56, 28, 14, 7)]

    levels = ev.extract_scorecard(extract, raw, thermal(), 10.0, 20.0)
    assert len(levels) == 4
    assert seen == [(10.0, 20.0, (5.0, 20.0 * 160 / 224))]


def test_condition_changes_prediction_without_reencoding_or_target_leakage():
    from pd_here_stage79_v3.model import Response

    v = view()
    first = view(thermal(), date="2023-07-02")
    second = replace(first, date="2024-02-05")
    views = {"a": v, "b": first, "c": second}
    d = NS(
        get=views.get,
        obs={
            k: sensor_row("S2_MSI" if k == "a" else "SLSTR_LST", v.date)
            for k, v in views.items()
        },
    )
    batch = bundle(
        d, [("a", [("b", 160.0), ("c", 160.0)])], REFERENCES, None, "cpu", True, False
    )
    ent = Entry("phys")
    head = Response("phys")
    t = batch.cross
    a, b = ent.operator(batch.raw), ent.operator(t.raw)
    q = head.queries(t, batch, a, b)
    assert q.shape == (2, 128) and not torch.allclose(q[0], q[1])
    t.y.fill_(float("nan"))
    torch.testing.assert_close(q, head.queries(t, batch, a, b))


def test_source_hidden_bands_and_padding_never_change_encoder_input():
    v = view()
    t = view(thermal(), n=96)
    q = v.q.clone()
    q[:4] = False
    a = scene([v, t], [q, t.q], [{}, {}], REFERENCES, "cpu")
    entry = Entry("phys")
    padded = entry(a)[0]
    torch.testing.assert_close(padded[1], entry(pack(t))[0][0], atol=2e-5, rtol=2e-5)
    a.x.masked_fill_(~a.vis, float("nan"))
    torch.testing.assert_close(entry(a)[0], padded)
    assert (padded[1] == 0).all(-1).sum() == 56**2 - 24**2


def test_validation_mode_uses_no_test_features(monkeypatch, tmp_path):
    import runpy

    # Run the actual fused three-seed evaluator on tiny feature maps, with no CUDA or server imports.
    from pd_here_stage79_v3 import evaluation

    file = BASE / "scripts/eval_stage79_v3.py"
    calls = []

    def validate(ck, probe):
        calls.append(ck)
        x = [torch.randn(6, 4, 4, 4)]
        mask = torch.randint(2, (6, 4, 4))
        result = probe(
            x,
            mask,
            x,
            mask,
            None,
            None,
            list(range(6)),
            [],
            2,
            -1,
            "fg_iou",
            seeds=(73, 173, 273),
            epochs=1,
            batch_size=3,
        )
        assert "test_mean" not in result and len(result["val_scores"]) == 3

    monkeypatch.setattr(evaluation, "validation_only", validate)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        sys, "argv", [str(file), "validation", str(tmp_path / "ema_0.pt")]
    )
    monkeypatch.setattr(sys, "path", sys.path[:])
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    runpy.run_path(str(file), run_name="__main__")
    assert calls == [tmp_path / "ema_0.pt"]

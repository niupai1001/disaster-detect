"""No network, weights or official data needed. CUDA replay tests require a GPU. These are mechanism checks."""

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
    assert w.shape == (1, 10, entry.d_band, 33) and ok.all()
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
    for stamp in ("2023-07-12", None):
        assert torch.equal(
            w, entry.kernels(entry.operator(pack(replace(v, date=stamp)).raw))
        )
    for alt in (
        replace(v, pitch=20),
        replace(v, native_bands=(30,) * 10),
        replace(v, window=8),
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
        q = visible(v, "key", seed)[0]
        assert q.any() and not q.all()
        assert torch.equal(q, visible(u, "key", seed)[0])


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
    assert not torch.equal(physical(a)[0], physical(b)[0])
    a.raw = ph.physical([v], [sensor_row("S2_MSI")], "cpu", identity=True)
    b.raw = ph.physical(
        [replace(v, bands=(Band(sensor(0.87, 0.06, 10)),))],
        [sensor_row("S2_MSI")],
        "cpu",
        identity=True,
    )
    assert a.raw[-1].item() == 1
    torch.testing.assert_close(ident(a)[0], ident(b)[0])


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
    assert len(calls) == 2 and [list(x.shape) for x in calls[0]] == [
        [1, k * k, c] for k, c in zip((56, 28, 14, 7), (128, 256, 512, 1024))
    ]
    assert [list(x.shape) for x in calls[1]] == [list(x.shape) for x in calls[0]]
    assert set(loss) >= {"fine", "deep", "self_f", "cross_y", "cross_f", "total"}
    torch.testing.assert_close(
        loss["total"],
        loss["fine"]
        + 0.5 * (loss["deep"] + loss["self_f"] + loss["cross_y"])
        + 0.25 * loss["cross_f"] + 0.1*loss["band_local"],
    )
    for name, term in loss.items():
        assert torch.isfinite(term)
        if name in ("fine", "deep", "self_f", "cross_y", "cross_f"):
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
        assert set(net(other, 0, 0)) == {"fine", "deep","deep_2","deep_3","filtered_2","filtered_3","band_local", "total"}
    monkeypatch.setattr(ev, "DEST", tmp_path)
    monkeypatch.setattr(ev, "OUT", tmp_path)
    monkeypatch.setattr(ev, "frozen", lambda: (REFERENCES, set()))
    for name in ("manifest", "census"):
        save(tmp_path / (name + ".json"), {})
    file = tmp_path / "step0.pt"
    ev.export_encoder(net.teacher, file, REFERENCES)
    enc, meta = ev.load_encoder(file, device="cpu")
    assert meta["version"] == 20 and meta["step"] == 0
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

        def condition(self, *args):
            return None

        def backbone_forward(self, h, cond=None):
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
    monkeypatch.setattr(runtime, "signature", lambda *args: {"v": 1})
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
                "registration": dict(
                    samples=1,
                    channels={"unique": 1},
                    rates={},
                    merged_rate=0,
                    sample_counts={},
                    sample_rates={},
                    merged=0,
                    mixed=False,
                ),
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
        "version": 20,
        "arch": "base",
        "entry_mode": "single",
        "passed": True,
        "seed": 73,
        "export_sha": sha(file),
        "card_sha": sha(folder / "scorecard.json"),
        "updates": 0,
        "signature": runtime.signature(),
        "descriptor": "phys",
        "validation_integrity": runtime.validate_card(folder),
        "partitions": runtime.partitions(),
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
    assert runtime.weights(0, "u") == runtime.weights(500, "j_cj") == (0, 0)
    assert runtime.weights(1000, "j_cj") == (0.5, 0)
    assert runtime.weights(2000, "j_cj") == (0.5, 0.5)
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
    torch.nn.init.normal_(head.delta[-1].weight, std=0.1)
    t = batch.cross
    deep = torch.randn(1, 196, 256)
    dst = ent.operator(t.raw)
    y = head.predict_cross(t, batch, deep, dst)
    g0, g1 = t.group == 0, t.group == 1
    assert g0.any() and g1.any() and not torch.allclose(y[g0], y[g1])
    t.y.fill_(float("nan"))
    torch.testing.assert_close(y, head.predict_cross(t, batch, deep, dst))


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


def test_physical_mean_local():
    from pd_here_stage79_v3.model import decode_cross_value, value_loss

    scale = torch.tensor([[300.0, 20.0, 300.0]])
    torch.testing.assert_close(
        decode_cross_value(torch.tensor([0.0, 0.5, -0.5]), scale),
        300.0 + 20.0 * torch.sinh(torch.tensor([0.0, 0.5, -0.5])),
    )

    def calc(err, w):
        t = NS(
            group=torch.zeros(len(err), dtype=torch.long),
            weight=torch.tensor(w),
            scale=scale,
            labels=[("a", "b", 0, "lst")],
            idx=torch.tensor([[0, 0]]),
            n_dirs=1,
            dir_idx=torch.tensor([0]),
            y=torch.full((len(err),), 300.0),
        )
        p = torch.tensor(err, requires_grad=True)
        m = value_loss(t, p, 1, True)
        return m, torch.autograd.grad(m["value_local"], p)[0]

    m, g = calc([0.0, 0.4], [0.75, 0.25])
    assert [
        float(m[x].detach()) for x in ("value_mean", "value_local", "cross_y")
    ] == pytest.approx([0.05, 0.1, 0.15])
    a, x = calc([0.8, 0.8], [0.5, 0.5])
    b, y = calc([0.7, 0.9], [0.5, 0.5])
    torch.testing.assert_close(a["value_mean"], b["value_mean"])
    assert b["value_local"] > a["value_local"] and not torch.equal(x, y)
    torch.testing.assert_close(
        m["value_local"], calc([1.0, 1.4], [0.75, 0.25])[0]["value_local"]
    )
    assert calc([0.8], [1.0])[0]["value_local"] == 0


def test_independent_monitor():
    base = dict(C2_rank=30, C3_rank=20)
    a = dict(C2_rank=9.5, C3_rank=21)
    b = dict(C2_rank=22, C3_rank=5.5)
    for r in (a, b):
        assert runtime.collapsed([r] * 3, base)
        assert not runtime.collapsed([r, r, base], base)
    assert not runtime.collapsed([a, b, a, b], base)
    assert runtime.collapsed([a, b] + [b, b], base)
    # High-initial-rank model dipping to 12.5 stays healthy above absolute floor 6.0.
    ok_dip = dict(C2_rank=16.0, C3_rank=12.5, C3_within_rank=20.0, C3_between_rank=3.5, C3_cos=0.982)
    assert not runtime.collapsed([ok_dip] * 3, base)
    with pytest.raises(FloatingPointError):
        runtime.unhealthy(dict(C2_rank=float("nan")), base, 2)


def test_clock_metadata_and_lsts():
    from pd_here_stage79_v3.data import clock

    v = view(thermal())
    assert clock({}, v)["state"] == "unknown"
    assert clock(dict(window_days=0), v)["state"] == "instant"
    assert clock(dict(acq_date="2020-01-01"), v)["conflict"]
    assert not eligible(
        dict(payload="x", acq_date="2000-01-01", window_days=None), sensor_row("x")
    )
    for k in ("SLSTR_LST", "L8_TIRS", "VIIRS_LST"):
        a = pack(v, dict(payload=k))
        b = pack(
            replace(
                v,
                bands=(Band(sensor(None, None, 100), "lst"),),
                native_bands=ph.natives(v),
            ),
            dict(payload=k),
        )
        assert torch.equal(a.raw[0], b.raw[0]) and not a.raw[1][..., :6].any()
        with pytest.raises(ValueError):
            pack(v, dict(joint_response={"0": [[10, 0, 0, 1, 1]]}))
    assert torch.equal(
        pack(replace(v, date=None), {"temporal_samples": [(2, 1)]}).raw[0],
        pack(v, {"temporal_samples": [(2, 1)]}).raw[0],
    )
    assert not torch.equal(
        pack(v, {"temporal_samples": [(2, 1)]}).raw[0], pack(v).raw[0]
    )


def test_missing_reference_and_identity_fallback(tmp_path):
    v = view()
    v.x.fill_(0.1)
    b = pack(v)
    ent = Entry("phys")
    x = ent(b)[0]
    b.vis[0, 0, 0, 0] = False
    assert not torch.equal(x, ent(b)[0])
    b.x[0, 0, 0, 0] = float("nan")
    assert ent(b)[0].isfinite().all()
    save(
        tmp_path / "census.json",
        dict(
            vocab=[["X", 0], ["X", 1]],
            quantities=["reflectance"] * 2,
            identity_map={ph.registration(v.bands[0]): 0},
        ),
    )
    assert ph.register({}, 0, v.bands[0]) == (-1, "conflict")
    op = ph.Operator("id")
    torch.testing.assert_close(op.fallback[0] @ op.ids.weight, op.ids.weight.mean(0))
    z = torch.randn(2, 128)
    w = torch.randn_like(z)
    a = ph.complex_product(z, w, True)
    b = ph.complex_product(w, z, True)
    torch.testing.assert_close(a[:, :64], b[:, :64])
    torch.testing.assert_close(a[:, 64:], -b[:, 64:])


def test_split_sentinel(tmp_path, monkeypatch):
    from pd_here_stage79_v3 import partitions as pp
    from eo_scorecard import datasets as ds

    monkeypatch.setattr(pp, "DEST", tmp_path)
    monkeypatch.setattr(pp, "ROOT", tmp_path)
    monkeypatch.setattr(pp, "RAW", tmp_path / "raw")

    def sentinel(*a, **kw):
        raise AssertionError("mixed cache")

    monkeypatch.setattr(torch, "load", sentinel)
    for task in (
        "mados",
        "hls",
        "sen1floods11_s2",
        "sen1floods11_s1",
        "chesapeake_naip",
    ):
        with pytest.raises(ValueError, match="forbidden"):
            pp.cache(task, "test")
        with pytest.raises((FileNotFoundError, ValueError)):
            pp.dataset(task, ("train", "val"))
    with pytest.raises(FileNotFoundError):
        ds.load_sen1floods11_s1(splits=("train", "val"))


def test_v8_raw_partition_loader_sentinel(tmp_path, monkeypatch):
    from pd_here_stage79_v3 import partitions as pp
    from eo_scorecard import datasets
    import tifffile
    import json

    monkeypatch.setattr(pp, "DEST", tmp_path / "out")
    monkeypatch.setattr(pp, "ROOT", tmp_path)
    monkeypatch.setattr(pp, "RAW", tmp_path / "raw")
    root = pp.RAW / "hls_burn_scars/training"
    root.mkdir(parents=True)
    index = (
        tmp_path
        / "training-runs/pd_here/public_tests_baseline7/hls_official/split.json"
    )
    index.parent.mkdir(parents=True)
    index.write_text(
        json.dumps({k: [k + "_HLS.S30._merged.tif"] for k in ["train", "val", "test"]})
    )
    for k in ["train", "val"]:
        tifffile.imwrite(
            root / (k + "_HLS.S30._merged.tif"), np.ones((8, 8, 6), dtype="f")
        )
        tifffile.imwrite(
            root / (k + "_HLS.S30..mask.tif"), np.ones((8, 8), dtype="uint8")
        )
    orig = Path.open

    def guard(path, *a, **kw):
        if (
            path.name.startswith("test")
            or "validation" in path.parts
            or path.name == "hls.pt"
        ):
            raise AssertionError(path)
        return orig(path, *a, **kw)

    monkeypatch.setattr(Path, "open", guard)
    for _ in range(2):
        ds = datasets.load_pangaea_official("hls", None, splits=("train", "val"))
        assert set(ds["splits"]) == {"train", "val"} and ds["splits"]["train"][
            "x"
        ].shape == (1, 6, 8, 8)
    with pytest.raises(AssertionError):
        (root / "test_merged.tif").read_bytes()


def test_roles_and_time_context():
    from pd_here_stage79_v3.data import canonical

    a = replace(view(), native_bands=tuple((10 + j, 20 + j) for j in range(10)))
    b = view(thermal())
    obs = {
        "a": canonical(sensor_row("S2_MSI")),
        "b": canonical(sensor_row("SLSTR_LST")),
    }
    d = NS(get={"a": a, "b": b}.get, obs=obs)
    scene1 = bundle(
        d, [("a", []), ("b", [("a", 160)])], REFERENCES, None, "cpu", True, True
    )
    for n in (0, 1, 3):
        torch.testing.assert_close(scene1.raw[n][0], scene1.cross.raw[n][:, 0])
    raw = scene1.raw
    idx = torch.tensor([[0, 0]])
    assert torch.equal(raw[1][0, 0, -6:-4], torch.tensor([10.0, 20.0]).log())
    a1 = pack(a).raw
    a2 = pack(replace(a, date=None)).raw
    assert torch.equal(a1[0], a2[0])
    assert not torch.equal(ph.relative(a1, a1, idx), ph.relative(a1, a2, idx))
    for yr in ("2024-01-01", "2024-02-29", "2024-12-31"):
        v = replace(a, date=yr)
        op = ph.Operator("phys")
        assert torch.equal(op(pack(v).raw), op(a2))
    kernel, _ = ph.time_response(None, 8, True, (), True)
    dt = np.linspace(-4, 4, 10001)
    np.testing.assert_allclose(
        kernel,
        np.trapezoid(np.exp(1j * dt[:, None] * ph.OT), dt, axis=0) / 8,
        atol=1e-6,
    )


def test_exclusion_and_h1_rows(monkeypatch):
    from pd_here_stage79_v3.data import canonical

    views = {"a": view(), "b": view(thermal()), "c": view(thermal(), date="2023-06-13")}
    obs = {
        k: canonical(
            dict(
                sensor_row("L8_OLI" if k == "a" else "L8_TIRS", v.date),
                calibration_ok=True,
                site_id="s",
            )
        )
        for k, v in views.items()
    }
    d = NS(
        get=views.get,
        obs=obs,
        exclude=True,
        m=dict(
            B=[],
            h1=["s"],
            edges={"s": [("a", y, True, 160, "quantitative") for y in ["b", "c"]]},
        ),
    )
    b = bundle(d, [("a", [("b", 160), ("c", 160)])], REFERENCES, 73, "cpu", True, True)
    assert b.latent.keys == [("a", "c")] and b.matched == {("a", "c")}
    d.exclude = False
    original = ev.bundle
    monkeypatch.setattr(ev, "bundle", lambda *a: original(*a, device="cpu"))
    net = NS(encoder=lambda b: (), cross=lambda b: (b.cross.y, None))
    report = ev.h1(d, net, REFERENCES)
    assert len(report["metrics"]) == report["edge_count"] == 2
    assert {r["stratum"] for r in report["records"]} == {"landsat", "seen"}
    assert {r["dt_days"] for r in report["records"]} == {0, 1}


@pytest.mark.parametrize("legacy", [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19])
def test_legacy_cannot_load(tmp_path, legacy):
    ck = tmp_path / "old.pt"
    torch.save(
        dict(
            format="pd_here_stage79_joint",
            version=legacy,
            contract=ev.contract(),
            stats=REFERENCES,
        ),
        ck,
    )
    with pytest.raises(ValueError):
        ev.load_encoder(ck, "cpu", for_inference=True)


def test_auxiliary_stokes(tmp_path):
    base = radar()[0]
    bands = tuple(
        replace(base, tx_pol=a, rx_pol=b) for a, b in ("VV", "VH", "HV", "HH", "RL")
    )
    v = view(bands)
    raw = pack(v).raw
    state, pol, _, aux = ph.fields(raw)
    assert pol.size(-1) == 15 and aux.size(-1) == ph.AUX
    assert torch.equal(raw[0], raw[0][:, :1].expand_as(raw[0]))
    assert torch.equal(pol[0, :4, 6], torch.tensor([1.0, -1.0, -1.0, 1.0]))
    assert pol[0, 1, 0] != pol[0, 2, 0] and pol[0, 4, 2] == 1
    e = Entry("phys")
    w = e.kernels(e.operator(raw)).flatten(2)
    assert torch.nn.functional.cosine_similarity(w[:, 0], w[:, 1]).abs() < 0.5
    save(tmp_path / "census.json", {"vocab": [["X", 0]], "identity_map": {}})
    for b in (
        view(),
        view(thermal()),
        view((replace(base, tx_pol=None, rx_pol="insensitive"),)),
        v,
    ):
        identity = b is v
        data = ph.physical([b], [dict(payload="X")], "cpu", identity=identity)
        assert not ph.fields(data)[1].any()
        if identity:
            assert not data[1][..., 42:48].any()
        op = ph.Operator("id" if identity else "phys")
        before = op(data)
        with torch.no_grad():
            op.pol_phase.weight.zero_()
        assert torch.equal(op(data), before)


@pytest.mark.parametrize("dim", [128, 256])
def test_isotropic(dim):
    for mode in ("single", "xband_integral"):
        e = Entry("phys", dim, entry_mode=mode)
        g = e.generate.weight.view(e.d_band, 33, 128)
        assert g[:, :16].sum(1).norm(dim=1).gt(0).all()
        assert g[:, :16].std(1).norm(dim=1).gt(0).all()
        raw_pix, raw_m, raw_b = [a.square().mean().sqrt() for a in g.split([16, 16, 1], 1)]
        torch.testing.assert_close(
            torch.stack([raw_m, raw_b]) / raw_pix, torch.tensor([1.0, 1.0])
        )
        scaled = g * e.col_scale.view(1, 33, 1)
        pix, m, b = [a.square().mean().sqrt() for a in scaled.split([16, 16, 1], 1)]
        torch.testing.assert_close(torch.stack([m, b]) / pix, torch.tensor([0.25, 0.25]))
    rx = replace(radar()[0], tx_pol=None)
    assert ph.fields(pack(view((rx,))).raw)[1][0, 0, 3] == -1


def test_architectures(tmp_path, monkeypatch):
    from pd_here_stage79_v3.model import Encoder

    a = pack(view(n=224))
    torch.manual_seed(73)
    base = Encoder(False).eval()
    torch.manual_seed(73)
    mod = Encoder(False, arch="shallow_phys").eval()
    assert len(mod.shallow_mod) == 4
    for k, t in base.state_dict().items():
        assert torch.equal(t, mod.state_dict()[k])
    with torch.no_grad():
        expected = base(a)[0]
        assert torch.equal(base.tokens(a)[0], mod.tokens(a)[0])
    del base
    out = mod(a)[0]
    assert all(torch.equal(x, y) for x, y in zip(expected, out))
    out[-1][:, :, 0].sum().backward()
    assert all(m[1].weight.grad.norm() > 0 for m in mod.shallow_mod)
    assert mod.entry.operator.phase.weight.grad.norm() > 0
    with torch.no_grad():
        for m in mod.shallow_mod:
            m[1].weight.normal_(0, 0.003)
    a.vis[:, :, 0] = False
    with torch.no_grad():
        before = mod(a)[0]
        a.x[:, :, 0] = 999
        a.raw[2][:, 0] += 31
        assert all(torch.equal(x, y) for x, y in zip(before, mod(a)[0]))
    d = mod.tokens(a)[1]
    c = mod.condition(a, d)
    other = d.clone()
    other[:, 0] += 20
    assert torch.equal(c, mod.condition(a, other))
    a.vis = a.vis.flip(2)
    torch.testing.assert_close(c, mod.condition(a, d.flip(1)))
    a.vis.zero_()
    assert not mod.condition(a, d).any()
    del mod, out, d, c, other
    net = Model(True, arch="scratch_wide")
    assert 80e6 < sum(p.numel() for p in net.encoder.parameters()) < 105e6
    ls_params = [
        p
        for k, p in net.encoder.layers.named_parameters()
        if k.endswith((".ls1", ".ls2"))
    ]
    assert len(ls_params) == 20 and all(
        torch.allclose(p, torch.full_like(p, 0.1)) for p in ls_params
    )
    for mod in net.encoder.layers.modules():
        if isinstance(mod, torch.nn.Linear) and mod.bias is not None:
            assert float(mod.bias.detach().abs().max()) == 0.0
    with torch.no_grad():
        assert [tuple(x.shape[1:]) for x in net.encoder(a, True)[0]] == [
            (3136, 256),
            (784, 512),
            (196, 1024),
            (49, 1024),
        ]
    opt = runtime.optim(net)
    by_name = lambda o: {g["name"]: g for g in o.param_groups}
    runtime.schedule(opt, 0, 4000)
    gs = by_name(opt)
    assert gs["heads"]["active"] and gs["heads"]["lr"] == 0.0
    assert not gs["entry"]["active"] and gs["entry"]["lr"] == 0.0
    assert not gs["backbone_shallow"]["active"] and gs["backbone_shallow"]["lr"] == 0.0
    assert not gs["backbone_deep"]["active"] and gs["backbone_deep"]["lr"] == 0.0
    runtime.schedule(opt, 249, 4000)
    assert gs["heads"]["lr"] == pytest.approx(1e-4)
    assert not gs["entry"]["active"] and not gs["backbone_shallow"]["active"]
    runtime.schedule(opt, 499, 4000)
    assert gs["entry"]["active"] and gs["entry"]["lr"] == pytest.approx(1e-4)
    for name in ("backbone_shallow","backbone_deep"):
        assert not gs[name]["active"]
    for i in (500,749,999,11999,12000,13000,13999):
        runtime.schedule(opt,i,14000)
        f=min(1,(i-500)/499,(13999-i)/1999)
        for name in ("backbone_shallow","backbone_deep"):
            assert gs[name]["lr"]==pytest.approx(4e-5*f)
    runtime.schedule(opt, 3999, 4000)
    assert all(g["active"] and g["lr"] == pytest.approx(0.0) for g in opt.param_groups)
    base_opt = runtime.optim(Model(False, arch="base"))
    bg = by_name(base_opt)
    runtime.schedule(base_opt, 499, 4000)
    assert bg["entry"]["active"] and bg["entry"]["lr"] == pytest.approx(1e-4)
    assert not bg["backbone_shallow"]["active"] and not bg["backbone_deep"]["active"]
    runtime.schedule(base_opt, 999, 4000)
    assert bg["backbone_shallow"]["active"] and bg["backbone_shallow"]["lr"] == pytest.approx(4e-5)
    assert bg["backbone_deep"]["active"] and bg["backbone_deep"]["lr"] == pytest.approx(4e-5)
    assert (
        ev.validation_path(tmp_path / "ema_20.pt", 20).name
        == "ema_20_val_scorecard.json"
    )


def test_centered_oracle_and_cv_isolation():
    rows = []
    for i in range(32):
        u = torch.randn(64, 1)
        rows.append((u + i * 10, (u - i * 10).repeat(1, 2)))
    before = linear_contrast(rows)["nir_red"]
    assert before["fixed"]["within"] > 0.9 and before["fixed"]["pooled_within"] < 0
    rows[16:] = [(f, -y * 3) for f, y in rows[16:]]
    after = linear_contrast(rows)["nir_red"]
    assert before["cv"]["within_alpha"] == after["cv"]["within_alpha"]


@pytest.mark.parametrize("arch", ["scratch_wide", "shallow_phys"])
def test_frozen_arch_reload(arch, monkeypatch, tmp_path):
    monkeypatch.setattr(ev, "DEST", tmp_path)
    monkeypatch.setattr(ev, "OUT", tmp_path)
    monkeypatch.setattr(ev, "frozen", lambda: (REFERENCES, set()))
    for name in ("census", "manifest"):
        save(tmp_path / (name + ".json"), {})
    net = ev.Encoder(False, arch=arch).eval()
    f = tmp_path / "ema_20.pt"
    ev.export_encoder(net, f, REFERENCES, 20)
    enc, meta = ev.load_encoder(f, "cpu")
    assert meta["arch"] == arch and meta["step"] == 20
    assert all(
        torch.equal(a, b)
        for a, b in zip(net.parameters(), enc.parameters(), strict=True)
    )
    assert not any(p.requires_grad for p in enc.parameters())


def test_absolute_monitor():
    z = dict(C2_rank=11, C3_rank=7, C2_cos=0.96, C3_cos=0.96)
    assert not runtime.collapsed([z] * 3, None)
    assert not runtime.collapsed([dict(z, C3_cos=0.97)] * 3, None)
    assert not runtime.collapsed([z] * 3, dict(C2_rank=40, C3_rank=20))
    assert runtime.collapsed([dict(z, C2_rank=9.5)] * 3, dict(C2_rank=40, C3_rank=20))
    assert runtime.collapsed([dict(z, C3_rank=5.5)] * 3, dict(C2_rank=40, C3_rank=20))
    w_ok = dict(C2_rank=3.1, C3_rank=2.8, C2_cos=0.48, C3_cos=0.51)
    assert not runtime.collapsed([w_ok] * 3, dict(C2_rank=3.9, C3_rank=4.8), wide=True)
    assert runtime.collapsed(
        [dict(w_ok, C3_rank=1.8)] * 3, dict(C2_rank=3.9, C3_rank=4.8), wide=True
    )
    assert not runtime.collapsed(
        [dict(w_ok, C2_cos=0.97)] * 3, dict(C2_rank=3.9, C3_rank=4.8), wide=True
    )


def test_v11_curves():
    import build_sensor_physics as build
    from pd_here_stage79_v3.descriptors import resolve

    errors = build.audit()
    assert len(errors) == 57 and max(errors.values()) < 1
    for p in ("S2A", "S2B", "S2C", "S2_MSI_FAMILY", "L8_OLI", "L9_OLI2"):
        red = resolve(p, "B04", "reflectance")[0].physics
        nir = resolve(p, "B08" if p.startswith("S2") else "B05", "reflectance")[
            0
        ].physics
        z, m = ph.spectrum(red)
        assert m[4] and max(abs(z - ph.spectrum(nir)[0])) > 0.5
        for fake in (
            replace(red.srf, status="estimated"),
            replace(red.srf, source="derived_gaussian"),
        ):
            assert not ph.spectrum(replace(red, srf=fake))[1][4]


def test_channel_records_and_platforms():
    from pd_here_stage79_v3.descriptors import bind, S2, MADOS, hls, platform

    x = torch.arange(11.0).reshape(11, 1, 1)
    r = bind(x, x > 2, "S2A", ("B01", *S2), "reflectance", 10, {}, "rhorc")
    v = r.select(S2).reorder(tuple(reversed(range(10)))).view()
    assert v.band_names[0] == "B12" and v.platform == "S2A" and v.calibration == "rhorc"
    assert torch.equal(v.x, x[1:].flip(0)) and torch.equal(v.q, v.x > 2)
    assert v.bands[0].physics == r.channels[-1].physics and v.native_bands[0] == 20
    assert MADOS[(443, 492, 560, 665, 704, 740, 783, 833, 865, 1614, 2202)] == "S2A"
    assert MADOS[(442, 492, 559, 665, 704, 739, 780, 833, 864, 1610, 2186)] == "S2B"
    assert hls("HLS.S30.a")[0] == "S2_MSI_FAMILY"
    assert hls("HLS.L30.a")[0] == "OLI_FAMILY"
    with pytest.raises(ValueError):
        hls("HLS.X30.a")
    assert platform(dict(payload="L8_OLI", parent_product="LC09_L2SP")) == "L9_OLI2"
    assert platform(dict(payload="S2_MSI", obs_id="anc_s2:xx:S2C_MSIL2A")) == "S2C"


def test_optical_cache_order():
    from pd_here_stage79_v3.descriptors import optical_ids

    for ids in (
        ("2", "3", "4", "8", "5", "7", "8A", "11", "12"),
        ("2", "3", "4", "5", "7", "8", "8A", "11", "12"),
    ):
        bands = [NS(physics=NS(center=NS(source="S2B_SR_AV_B" + n))) for n in ids]
        assert optical_ids(bands) == tuple("B" + n.zfill(2) for n in ids)


def paired_entries():
    with torch.random.fork_rng(devices=[]):
        single = Entry("phys", entry_mode="single")
    return single, Entry("phys", entry_mode="dual")


def test_equivalent_encoders_and_optimizer():
    with torch.random.fork_rng(devices=[]):
        single = ev.Encoder(False, entry_mode="single").eval()
    dual = ev.Encoder(False, entry_mode="dual").eval()
    e = dual.entry
    assert not e.w0.count_nonzero() and e.w0.shape == (128, 16)
    assert e.generate.weight.data_ptr() != e.generate_mean.weight.data_ptr()
    assert torch.equal(e.generate.weight, e.generate_mean.weight)
    assert all(
        torch.equal(p, dual.state_dict()[k]) for k, p in single.state_dict().items()
    )
    with torch.no_grad():
        b = pack(view())
        assert torch.equal(single.tokens(b)[0], dual.tokens(b)[0])
        assert all(
            torch.equal(a, b) for a, b in zip(single(b)[0], dual(b)[0], strict=True)
        )
    del single, dual
    net = Model(False)
    opt = runtime.optim(net)
    group = next(g for g in opt.param_groups if g["name"] == "entry")
    assert (group["start"], group["warm"], group["peak"], group["weight_decay"]) == (
        250,
        250,
        1e-4,
        0.04,
    )
    assert set(net.encoder.entry.parameters()) <= set(group["params"])
    assert runtime.finite_parameters(net)
    assert runtime.gate_dir("phys", 73, entry_mode="single") != runtime.gate_dir(
        "phys", 73, entry_mode="dual"
    )


@pytest.mark.parametrize("case", ["complete", "hidden", "partial", "empty"])
def test_dual_patch_reference(case):
    e = Entry("phys", entry_mode="dual")
    with torch.no_grad():
        e.generate_mean.weight.uniform_(-0.03, 0.03)
        e.w0.normal_(std=0.01)
    valid = torch.ones(2, 13, 6, dtype=torch.bool)
    if case == "hidden":
        valid[:, :, 2] = False
    if case in ("partial", "empty"):
        valid[:, 1::2, 2:] = False
    if case == "empty":
        valid[:, ::3] = False
    a = torch.randn(2, 13, 6, 33) * 0.25
    a[..., 32] = 1
    a *= valid.unsqueeze(-1)
    d = torch.randn(2, 6, 128)
    wd, wm = e.kernels(d), e.kernels(d, True)
    z = e.dual_response(a, valid, wd, wm)
    ref = e.dual_response(a, valid, wd, wm, True)
    assert (z - ref).abs().max() < 1e-6
    ix = torch.randperm(6)
    perm = e.dual_response(a[:, :, ix], valid[:, :, ix], wd[:, ix], wm[:, ix])
    assert (z - perm).abs().max() < 1e-6
    assert not z[~valid.any(-1)].count_nonzero()
    # Independent oracle uses per-patch means of descriptors and all 33 columns.
    for j in range(13):
        keep = valid[0, j]
        if keep.any():
            x, y = a[0, j, keep], d[0, keep]
            dm = y.mean(0, keepdim=True)
            k = (e.kernels(dm[None], True) + e.kernels((y - dm)[None]))[0]
            out = torch.einsum("bks,bs->k", k, x) / len(x)
            out += (e.w0 - e.w0.mean(0)) @ x.mean(0)[:16]
            assert (z[0, j] - out).abs().max() < 1e-6


def test_dual_one_and_two_channel_closed_form():
    e = Entry("phys", entry_mode="dual")
    a = torch.randn(1, 2, 2, 33)
    wd, wm = [torch.randn(1, 2, 128, 33) * 0.01 for _ in range(2)]
    v = torch.ones(1, 2, 2, dtype=torch.bool)
    z = e.dual_response(a, v, wd, wm)
    common = a.mean(2)[0] @ wm.mean(1)[0].T
    delta = (a[0, :, 0] - a[0, :, 1]) @ (wd[0, 0] - wd[0, 1]).T / 4
    assert (z[0] - common - delta).abs().max() < 1e-6
    one = e.dual_response(a[:, :, :1], v[:, :, :1], wd[:, :1], wm[:, :1], True)
    assert torch.equal(
        one, e.dual_response(a[:, :, :1], v[:, :, :1], wd[:, :1] * 0, wm[:, :1], True)
    )
    assert (one - a[:, :, 0] @ wm[0, 0].T).abs().max() < 1e-6


def test_dual_gradient_and_mask():
    single, e = paired_entries()
    b = pack(view())
    b.vis[:, :, 1] = False
    b.vis[:, ::2, 3:5] = False
    b.vis[:, ::3] = False
    out = e(b)[0]
    assert torch.equal(out, single(b)[0])
    target = torch.randn_like(out) / out.numel() ** 0.5
    (g,) = torch.autograd.grad((single(b)[0] * target).sum(), single.generate.weight)
    m, d, w = torch.autograd.grad(
        (out * target).sum(), (e.generate_mean.weight, e.generate.weight, e.w0)
    )
    assert (g - (m + d)).abs().max() < 1e-5
    assert w.norm() > 0 and torch.isfinite(w).all()
    b.x[:, :, 1] = float("nan")
    b.raw[0][:, 1] *= -2
    assert torch.equal(out, e(b)[0])
    v = torch.ones(1, 3, 2, dtype=torch.bool)
    a = torch.randn(1, 3, 2, 33)
    a[..., :16] = 0
    wt = torch.randn(1, 2, 128, 33)
    z = e.dual_response(a, v, wt, wt)
    assert not torch.autograd.grad(z.square().sum(), e.w0)[0].count_nonzero()


def test_processing_support_without_neural_offset():
    from pd_here_stage79_v3.descriptors import (
        bind,
        processing,
        audit_processing,
        layout_counts,
    )

    for platform in ("S2A", "L8_OLI", "L9_OLI2", "CB4A_MUX", "MODIS_43A4"):
        assert processing(platform, "reflectance", None)[:2] == ("boa", "full")
    assert processing("MODIS_43A4", "reflectance", None).brdf_normalized is True
    assert processing("NAIP", "dn", None).reference_level == "uncalibrated_dn"
    assert processing("S1_SAR", "gamma0", "linear").reference_level == "backscatter"
    assert processing("OLCI_EFR", "radiance", None).reference_level == "sensor_radiance"
    x = torch.rand(1, 224, 224)
    states, raw = [], []
    for cal in ("reflectance", "L1C", "harmonized", "rhorc"):
        r = bind(x, x > 0, "S2A", ("B04",), "reflectance", 10, {}, cal)
        states.append(r.channels[0].processing)
        raw.append(pack(r.view()).raw)
    assert states[1][:2] == ("toa", "none")
    assert states[2][2:] == (True, True, "OLI-like")
    assert states[3][:2] == ("rayleigh_corrected", "rayleigh_only")
    assert all(torch.equal(a, b) for row in raw[1:] for a, b in zip(raw[0], row))
    rows = audit_processing(
        layout_counts([("S2A", ("B04",), "reflectance", "L1C", None)]), []
    )
    assert rows[0]["training_channels"] == 0


def test_high_cosine_requires_sustained_information_loss():
    base = dict(C2_rank=25, C3_rank=25, C3_within_rank=20, C3_between_rank=8)
    warn = dict(base, C3_rank=12.5, C3_cos=0.982)
    assert runtime.warnings_for(warn) == ["C3"]
    assert not runtime.collapsed([warn] * 3, base)
    for key, val in (("C3_within_rank", 4.5), ("C3_between_rank", 1.2)):
        bad = dict(warn, C3_cos=0.996, **{key: val})
        assert (
            runtime.collapse_reason([bad] * 3, base)
            == "Substantive collapse under high cosine"
        )
        assert not runtime.collapsed([bad, warn, bad], base)
    assert runtime.collapsed([dict(base, C2_rank=9.5)] * 3, base)
    assert runtime.collapsed([dict(base, C3_rank=5.5)] * 3, base)
    assert not runtime.finite_record({"aux": [1.0, float("nan")]})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph requires CUDA")
@pytest.mark.parametrize("mode", ["single", "dual", "xband_integral"])
def test_entry_cuda_replay_and_eager(mode):
    # The full GraphAccel/backbone and all objectives are also checked in the real gate.
    e = Entry("phys", entry_mode=mode).cuda()
    # Capture only the numerical kernel generator and aggregation. Descriptor
    # packing stays outside the graph, as in GraphAccel.
    d = torch.randn(2, 5, 128, device="cuda", requires_grad=True)
    valid = torch.rand(2, 64, 5, device="cuda") > 0.25
    a = torch.randn(2, 64, 5, 33, device="cuda") * valid[..., None]

    def step():
        e.zero_grad(set_to_none=True)
        d.grad = None
        wd = e.kernels(d)
        if mode == "xband_integral":
            z = e.xband_integral_response(a, valid, d, wd)
        elif mode == "dual":
            z = e.dual_response(a, valid, wd, e.kernels(d, True))
        else:
            z = e.band_bmm(a, wd) / valid.sum(-1, True).clamp_min(1)
        loss = e.norm(e.proj(z)).abs().mean()
        loss.backward()
        return loss.detach()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            loss = step()
        expected = loss.clone()
        gd = d.grad.clone()
        grads = {
            k: p.grad.clone() for k, p in e.named_parameters() if p.grad is not None
        }
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = step()
        graph.replay()
        assert torch.equal(actual, expected) and torch.equal(gd, d.grad)
        assert grads.keys() == {
            k for k, p in e.named_parameters() if p.grad is not None
        }
        assert all(
            torch.equal(g, dict(e.named_parameters())[k].grad) for k, g in grads.items()
        )
    torch.cuda.current_stream().wait_stream(stream)


def test_xband_integral_no_ridge_shared_rng_permutation_and_edges():
    from pd_here_stage79_v3 import model as m_mod

    # 1. Permanently verify zero 8-slot ridge regression remnants
    assert not hasattr(m_mod, "cholesky_solve_small")
    e = Entry("phys", entry_mode="xband_integral")
    for forbidden in ("route", "slots", "slot_norm"):
        assert not hasattr(e, forbidden)

    # 2. Byte-for-byte identical shared initialization between single and xband_integral
    torch.manual_seed(73)
    m_single = Model(False, "phys", "base", "single")
    torch.manual_seed(73)
    m_xband = Model(False, "phys", "base", "xband_integral")
    sd_s = m_single.state_dict()
    sd_x = m_xband.state_dict()
    shared_keys = [k for k in sd_s if k in sd_x]
    assert len(shared_keys) == len(sd_s)
    assert all(torch.equal(sd_s[k], sd_x[k]) for k in shared_keys)

    # 3. Reference vs fast path, permutation invariance, partial/empty masks, zero-init uniform integral
    valid = torch.ones(2, 13, 6, dtype=torch.bool)
    valid[:, :, 2] = False
    valid[:, 1::2, 4:] = False
    valid[:, ::4] = False
    a = torch.randn(2, 13, 6, 33) * valid[..., None]
    d = torch.randn(2, 6, 128)
    w = e.kernels(d)
    z = e.xband_integral_response(a, valid, d, w, reference=False)
    ref = e.xband_integral_response(a, valid, d, w, reference=True)
    torch.testing.assert_close(z, ref, atol=2e-5, rtol=2e-5)
    ix = torch.randperm(6)
    perm = e.xband_integral_response(a[:, :, ix], valid[:, :, ix], d[:, ix], w[:, ix])
    torch.testing.assert_close(z, perm, atol=2e-5, rtol=2e-5)
    assert torch.isfinite(z).all() and (z[:, ::4] == 0).all()

    # 4. Nonzero gate weights preserve permutation invariance and change output
    with torch.no_grad():
        e.gate_z.weight.normal_(0.0, 0.1)
        e.gate_d.weight.normal_(0.0, 0.1)
    z_g = e.xband_integral_response(a, valid, d, w, reference=False)
    perm_g = e.xband_integral_response(a[:, :, ix], valid[:, :, ix], d[:, ix], w[:, ix])
    torch.testing.assert_close(z_g, perm_g, atol=2e-5, rtol=2e-5)
    assert not torch.allclose(z, z_g)
    # Reset gates to zero-init for gradient test
    with torch.no_grad():
        e.gate_z.weight.zero_()
        e.gate_d.weight.zero_()

    # 5. Single-band (TIRS), dual-pol SAR, and optical forward + all grads finite & nonzero (including gate_z/gate_d at zero init!)
    for v_obs in (view(thermal()), view(radar()), view()):
        b = pack(v_obs)
        tok, ok, desc = e(b)
        assert ok.all() and torch.isfinite(tok).all()
        if len(v_obs.bands) == 2:
            kw = e.kernels(desc).detach().flatten(2)
            assert float(torch.nn.functional.cosine_similarity(kw[:, 0], kw[:, 1]).abs().item()) < 0.7

    e.zero_grad(set_to_none=True)
    b_opt = pack(view())
    tok_opt, _, _ = e(b_opt)
    (tok_opt * torch.randn_like(tok_opt)).mean().backward()
    assert e.operator.pol_phase.weight.grad is None or not e.operator.pol_phase.weight.grad.count_nonzero()
    b_sar = pack(view(radar()))
    tok_sar, _, _ = e(b_sar)
    (tok_sar * torch.randn_like(tok_sar)).mean().backward()
    dead = [
        k
        for k, p in e.named_parameters()
        if p.grad is None or not torch.isfinite(p.grad).all() or p.grad.norm() == 0
    ]
    assert not dead, dead

    # 6. Modifying band 1 wavelength changes physics-distance bias and output
    v0 = view((Band(sensor(0.56, 0.03, 10)), Band(sensor(0.665, 0.03, 10))))
    v1 = replace(v0, bands=(v0.bands[0], Band(sensor(2.19, 0.03, 10))))
    with torch.no_grad():
        assert not torch.allclose(e(pack(v0))[0], e(pack(v1))[0])


@pytest.mark.parametrize("mode", ["single", "dual", "xband_integral"])
def test_audit_patch_entry_fp64_matches_forward_and_fd(mode):
    from pd_here_stage79_v3.data import transform
    from pd_here_stage79_v3.health import _patch_entry_fp64

    e = Entry("phys", entry_mode=mode).eval()
    if mode == "dual":
        with torch.no_grad():
            e.w0.normal_(0.0, 0.05)
    elif mode == "xband_integral":
        with torch.no_grad():
            e.gate_z.weight.normal_(0.0, 0.05)
            e.gate_d.weight.normal_(0.0, 0.05)
    for v_obs in (view(thermal()), view(radar()), view()):
        b = pack(v_obs)
        with torch.no_grad():
            tok, _, desc = e(b, full=True)
            w = e.kernels(desc)
        idx = 0
        mask = b.qa[0, idx]
        x0 = b.x[0, idx].double()
        d0 = desc[0].double()
        w0 = w[0].double()

        def fn(delta):
            z = transform(
                x0 + delta[:, None], *b.scale[0].double().T.unsqueeze(-1)
            ).masked_fill(~mask, 0)
            valid = mask.any(-1, True)
            xv = torch.cat([z, ~mask & valid, valid], -1)
            return _patch_entry_fp64(e, xv, valid, d0, w0)

        delta = torch.zeros(len(mask), dtype=torch.double)
        torch.testing.assert_close(fn(delta).float(), tok[0, idx], atol=2e-5, rtol=2e-5)
        jac = torch.autograd.functional.jacobian(fn, delta)
        eps = 1e-6
        fd = torch.stack(
            [
                (fn(dx) - fn(-dx)) / (2 * eps)
                for dx in torch.eye(len(mask), dtype=torch.double) * eps
            ],
            1,
        )
        torch.testing.assert_close(jac, fd, rtol=2e-5, atol=2e-5)


def test_v14_joint_mask_shared_recon_mask_rms_and_conditioned_jepa():
    # 1. Equal-visibility (~25%) multi-scale spatial + spectral masking across modalities
    v_opt = view()
    v_sar = view(radar())
    v_tir = view(thermal())
    seen_spatial_only = False
    seen_joint_drop = False
    for seed in range(24):
        q_opt = visible(v_opt, "s2", seed)[0]
        assert q_opt.any() and not q_opt.all()
        # Never 0% spatial masking on 224x224 full-grid optical scenes
        assert not q_opt.any(0).all()
        # Sealed exact 3-channel guard
        n_vis_b = int(q_opt.flatten(1).any(1).sum())
        assert n_vis_b != 3
        if n_vis_b == 10:
            seen_spatial_only = True
        else:
            seen_joint_drop = True
        # At least one full 32x32 (C3) cell completely masked
        vis_c3 = torch.nn.functional.avg_pool2d(q_opt.any(0).float()[None, None], 32)
        assert (vis_c3 == 0).any()
        q_tir = visible(v_tir, "tir", seed)[0]
        assert q_tir.any() and not q_tir.all()
        frac_tir = float(q_tir.float().mean())
        assert 0.10 <= frac_tir <= 0.45
        q_sar = visible(v_sar, "sar", seed)[0]
        assert q_sar.any() and not q_sar.all()
    assert seen_spatial_only and seen_joint_drop

    # 2. Unit-RMS mask token and shared dynamic recon kernel
    net = Model(False, "phys", "base", "xband_integral").eval()
    mask_rms = float(net.encoder.mask.detach().square().mean().sqrt())
    assert 0.6 <= mask_rms <= 1.5
    assert isinstance(net.recon, torch.nn.Linear) and net.recon.out_features == 16 * 257

    # 3. Conditioned self_head reacts to missing-band delta and self_scale does not amplify cross_f
    views = {"a": v_opt, "b": v_sar}
    obs = {"a": sensor_row("S2_MSI"), "b": sensor_row("S1_SAR")}
    d = NS(get=views.get, obs=obs)
    b = bundle(d, [("a", [("b", 160.0)])], REFERENCES, 73, "cpu", True, True)
    m1 = net(b, sf=0.5, cf=0.5, self_scale=1.0)
    m4 = net(b, sf=0.5, cf=0.5, self_scale=4.0)
    torch.testing.assert_close(m1["self_f"], m4["self_f"])
    torch.testing.assert_close(m1["cross_f"], m4["cross_f"])
    torch.testing.assert_close(m4["total"] - m1["total"], 1.5 * m1["self_f"])
    ctrl=runtime.controller()
    ver=[p._version for p in net.parameters()]
    assert runtime.measure(net,m1,ctrl,951,.45,.0)=={}
    assert ctrl==runtime.controller()
    assert set(runtime.measure(net,m1,ctrl,1001,.5,.001))=={"s"}
    assert ctrl["lambda_c"]==.5 and ctrl["m_c"] is None
    result=runtime.measure(net,m1,ctrl,2001,.5,.25)
    assert set(result)=={"s","c"} and ver==[p._version for p in net.parameters()]
    independent=net(b,sf=0,cf=0,cross_scale=.3)
    assert "cross_f" in independent and "self_f" not in independent and "cross_y" not in independent


def test_v17_controller(tmp_path):
    from pd_here_stage79_v3 import runtime as rt
    c=rt.controller()
    assert rt.decay_length(14000)==2000 and rt.decay_length(2100)==300
    assert rt.adjust(c,"c",1001,[1,1],[0,1],.5) is None
    assert rt.adjust(c,"c",12001,[1,1],[1,1],.5,True) is None
    assert c==rt.controller()
    rt.adjust(c,"c",2051,[1,1],[10,1],.5)
    assert c["lambda_c"]==.05
    torch.save(c,tmp_path/"state.pt")
    for state in (c,restored:=torch.load(tmp_path/"state.pt",weights_only=True)):
        for step in range(1101,5000,50):
            rt.adjust(state,"s",step,[1,1],[.001,.001],state["lambda_s"])
    assert c==restored and c["lambda_s"]==3 and c["last_step"]==4951


def test_v17_warmup_freeze(monkeypatch):
    monkeypatch.setattr(runtime,"layer_norms",lambda net,x: [x,x])
    m=dict(fine=1.,deep=0.,band_local=0.,self_f=10.,cross_f=10.)
    state=runtime.controller()
    for i in (500,501,951,998):
        assert runtime.measure(None,m,state,i,.4,.0)=={}
        assert state==runtime.controller()
    for i in (999,1001,1951,1998):
        assert set(runtime.measure(None,m,state,i,.5,.49))=={"s"}
        assert state["lambda_c"]==.5 and state["m_c"] is None and state["counts"]["c"]==0
    assert set(runtime.measure(None,m,state,1999,.5,.5))=={"s","c"}
    assert state["lambda_c"]==.05
    from copy import deepcopy
    saved=deepcopy(state)
    assert runtime.measure(None,m,state,12001,.5,.5,12000)=={}
    assert state==saved


def test_v17_band_local():
    from pd_here_stage79_v3.model import spatial_losses
    x=torch.ones(1,3136,2,16)
    q=torch.ones_like(x,dtype=torch.bool)
    b=NS(x=x,qa=q,hole=torch.zeros_like(q[:,:,:1]),drop=torch.tensor([False,True])[None,None,:,None],scale=torch.tensor([[[0.,1.,0.]]*2]))
    p2,p3=[torch.randn(1,n,2,requires_grad=True) for n in (196,49)]
    def terms():return spatial_losses(b,torch.zeros_like(x),p2,p3)
    m=terms()
    assert m["band_local"]>0
    for grad in torch.autograd.grad(m["band_local"],(p2,p3)):
        assert grad[...,1].norm()>0 and grad[...,0].count_nonzero()==0
        assert grad.sum(1).abs().max()<1e-6
    b.hole.fill_(True)
    assert terms()["band_local"]==0
    b.hole.zero_()
    b.qa[:,:,1]=False
    assert terms()["band_local"]==0
    b.qa.fill_(True)
    b.drop.zero_()
    b.hole.fill_(True)
    a=terms()
    assert a["band_local"]==0
    y=torch.asinh(torch.tensor(1.))
    for key,pred in [("fine",torch.zeros_like(x)),("deep_2",p2),("deep_3",p3)]:
        torch.testing.assert_close(a[key],torch.nn.functional.smooth_l1_loss(pred,y.expand_as(pred),beta=.1))


def test_v17_decomposition():
    from pd_here_stage79_v3.model import PhysicalReadout,centered_errors,mode_average
    levels=[torch.randn(1,n*n,8,requires_grad=True) for n in (56,28,14,7)]
    head=PhysicalReadout([8]*4)
    assert not any(isinstance(x,torch.nn.LayerNorm) for x in head.modules())
    f,c2,c3=head(levels)
    assert torch.equal(c2,head(levels,deep_only=True))
    for out,first in [(f,0),(c2,2),(c3,3)]:
        gs=torch.autograd.grad(out.square().sum(),levels,allow_unused=True,retain_graph=True)
        assert all(g is None for g in gs[:first]) and all(g.norm()>0 for g in gs[first:])
    e=torch.randn(1,5,2,requires_grad=True)
    w=torch.tensor([[[1.,1.],[1.,1.],[1.,1.],[.5,.5],[.5,0.]]])
    _,loc,ok,skip=centered_errors(e,w)
    assert ok.all() and skip.tolist()==[[False,True]] and loc[0,1]==0
    g=torch.autograd.grad(loc.sum(),e)[0]
    assert g.abs().max()>0 and g.sum(1).abs().max()<1e-6
    v0=torch.ones(1,requires_grad=True)
    mode_average([(v0,v0>0),(v0*2,v0<0)]).backward()
    assert v0.grad.item()==1


def test_v17_streams():
    from pd_here_stage79_v3.data import DEST,OUT,canonical,read
    from pd_here_stage79_v3.sampling import Streams, bucket
    from pd_here_stage79_v3.geometry import protected
    if not (DEST/"census.json").exists():pytest.skip("needs the real census")
    from pd_here_stage79_v3.geometry import eligible
    m=read(OUT/"manifest.json")
    obs={i:canonical(m["obs"][i]) for site in m["train"] for i in m["by"][site]}
    m["eligible"]={site:[(a,b,g) for a,b,ok,g,_ in m["edges"].get(site,[]) if ok and eligible(obs[a],obs[b])] for site in m["train"]}
    d=NS(m=m,obs=obs,exclude=True)
    grid=read(DEST/"availability.json")["grid"]
    stream=Streams(d,grid,True)
    rows=stream.single(0)
    for i in range(0,len(rows),20):
        cats=[bucket(grid[a][0],d.obs[a]["payload"]) for a,_ in rows[i:i+20]]
        assert [cats.count(k) for k in range(4)]==[10,5,3,2]
    assert rows==Streams(d,grid,False).single(0)
    allowed={(a,b) for key,edges in stream.directions.items() for a,b,_ in edges}
    assert len(allowed)==read(DEST/"census.json")["streams"]["True"]["usable_edges"]
    assert sum(k!=j for k,j in stream.directions)==18
    assert not any(protected(*k) for k in stream.directions)
    seen=set()
    for step in range(12999):
        batch=stream.pairs(step)
        assert len(set(i for i,_ in batch))==20
        xy=[(i,e[0][0]) for i,e in batch]
        assert sum(d.obs[i]["payload"]!=d.obs[j]["payload"] for i,j in xy)==10
        seen.update(xy)
    assert seen==allowed
    assert batch==Streams(d,grid,True).pairs(12998)


def test_v15_unified_response_zero_anchor_and_full_source_cross():
    from copy import copy
    from pd_here_stage79_v3.model import GraphAccel, temporal_delta_features

    # 1. Full-source cross support: b.cross and b.latent are invariant to single-scene masking seed.
    v_opt = view(date="2023-07-02")
    v_same = view(thermal(), date="2023-07-02")
    v_later = view(thermal(), date="2023-07-09")
    views = {"a": v_opt, "b": v_same, "c": v_later}
    obs = {
        "a": sensor_row("S2_MSI", "2023-07-02"),
        "b": sensor_row("SLSTR_LST", "2023-07-02"),
        "c": sensor_row("SLSTR_LST", "2023-07-09"),
    }
    d = NS(get=views.get, obs=obs)
    b1 = bundle(d, [("a", [("b", 160.0), ("c", 160.0)])], REFERENCES, 73, "cpu", True, True)
    b2 = bundle(d, [("a", [("b", 160.0), ("c", 160.0)])], REFERENCES, 99, "cpu", True, True)
    assert not torch.equal(b1.vis, b2.vis)
    torch.testing.assert_close(b1.cross.y, b2.cross.y)
    torch.testing.assert_close(b1.cross.weight, b2.cross.weight)
    assert torch.equal(b1.cross.source, b2.cross.source)

    # 2. Strict zero-anchor temporal gate and exact identity between predict_grid and predict_cross at dt=0.
    net = Model(False, "phys", "base", "single").eval()
    torch.nn.init.normal_(net.response.delta[-1].weight, std=0.2)
    tau, gate = temporal_delta_features(b1.raw, b1.cross.raw, b1.cross.idx)
    assert float(gate[0]) == 0.0 and float(tau[0].abs().max()) == 0.0
    assert float(gate[1]) > 0.5
    # Verify single-cell dt=0 predict_cross equals predict_grid identically, and ignores source raw[0]/raw[1].
    b_self = bundle(d, [("a", [("a", 160.0)])], REFERENCES, None, "cpu", True, False)
    deep = torch.randn(1, 196, 256)
    desc_a = net.encoder.entry.operator(b_self.raw).float()
    grid_pred = net.response.predict_grid(deep, desc_a)  # [1, 196, 10]
    t_self = b_self.cross
    cross_pred = net.response.predict_cross(
        t_self, b_self, deep, net.encoder.entry.operator(t_self.raw).float()
    )
    # Every 160m cell of 10m S2 aligns 1:1 with the 14x14 deep grid tokens.
    for g_idx, (_, _, band_j, _) in enumerate(t_self.labels):
        sel = t_self.group == g_idx
        tok_idx = t_self.mapping[1][1][t_self.source[sel]]
        torch.testing.assert_close(
            cross_pred[sel], grid_pred[0, tok_idx, band_j], atol=1e-5, rtol=1e-5
        )
    # Zero source-sensor leakage: altering source raw[0] and raw[1] does not alter predict_cross.
    b_mod = copy(b_self)
    b_mod.raw = (
        torch.randn_like(b_self.raw[0]),
        torch.randn_like(b_self.raw[1]),
        b_self.raw[2],
        b_self.raw[3],
    )
    cross_pred2 = net.response.predict_cross(
        t_self, b_mod, deep, net.encoder.entry.operator(t_self.raw).float()
    )
    torch.testing.assert_close(cross_pred, cross_pred2)

    # 3. Shared deep response gradients & zero shallow C0/C1 shortcut for cross_y.
    net.train()
    m = net(b1, sf=0.5, cf=0.5, self_scale=2.0)
    for name in ("deep_2","deep_3"):
        grad=torch.autograd.grad(m[name],net.response.head.weight,retain_graph=True)[0]
        assert torch.isfinite(grad).all() and grad.norm()>0
    g_deep_head = torch.autograd.grad(m["deep"], net.response.head.weight, retain_graph=True)[0]
    g_cross_head = torch.autograd.grad(m["cross_y"], net.response.head.weight, retain_graph=True)[0]
    g_cross_coarse = torch.autograd.grad(m["cross_y"], net.readout.coarse_c2[0].weight, retain_graph=True)[0]
    g_cross_shallow = torch.autograd.grad(
        m["cross_y"],
        [net.readout.projs[0].weight, net.readout.projs[1].weight],
        retain_graph=True,
        allow_unused=True,
    )
    assert g_deep_head.norm() > 0 and g_cross_head.norm() > 0 and g_cross_coarse.norm() > 0
    assert all(g is None for g in g_cross_shallow)
    # When dt=0 only, delta receives zero gradient; when dt!=0, delta receives non-zero gradient.
    b_dt0 = bundle(d, [("a", [("b", 160.0)])], REFERENCES, 73, "cpu", True, False)
    m0 = net(b_dt0, sf=0.0, cf=0.5)
    g_delta0 = torch.autograd.grad(m0["cross_y"], net.response.delta[-1].weight, allow_unused=True)[0]
    assert g_delta0 is None or float(g_delta0.abs().max()) == 0.0
    g_delta1 = torch.autograd.grad(m["cross_y"], net.response.delta[-1].weight, retain_graph=False)[0]
    assert g_delta1 is not None and g_delta1.norm() > 0

    # 4. CUDA Graph vs Eager exact bit-equality with two student forwards (masked + full).
    if torch.cuda.is_available():
        torch.use_deterministic_algorithms(True)
        net_gpu = Model(False, "phys", "base", "single").cuda().train()
        bg = bundle(d, [("b", [])], REFERENCES, 73, "cuda", True, True,pair_rows=[("a",[("b",160.),("c",160.)])])
        from copy import deepcopy
        graph_net=deepcopy(net_gpu)
        acc = GraphAccel(graph_net)
        for sf_v,cf_v,wc in ((.5,0.,0.),(.5,.5,0.),(.5,.5,.5)):
            net_gpu.zero_grad(set_to_none=True)
            with torch.random.fork_rng(devices=[0]):
                me = net_gpu(bg, sf=sf_v, cf=cf_v, accel=None,self_scale=2.,cross_scale=wc)
                me["total"].backward()
                ge = {k: p.grad.detach().cpu().clone() for k, p in net_gpu.named_parameters() if p.grad is not None}
                le = {k: float(v.detach()) for k, v in me.items()}
                del me
            net_gpu.zero_grad(set_to_none=True)
            with torch.random.fork_rng(devices=[0]):
                graph_net.zero_grad(set_to_none=True)
                mg = graph_net(bg, sf=sf_v, cf=cf_v, accel=acc,self_scale=2.,cross_scale=wc)
                mg["total"].backward()
                gg = {k: p.grad.detach().cpu().clone() for k, p in graph_net.named_parameters() if p.grad is not None}
                lg = {k: float(v.detach()) for k, v in mg.items()}
                del mg
            assert set(ge) == set(gg)
            assert max(abs(le[k] - lg[k]) for k in le) == 0.0
            assert max(float((ge[k] - gg[k]).abs().max()) for k in ge) == 0.0
        torch.use_deterministic_algorithms(False)





def test_v17_resume_and_fork(tmp_path, monkeypatch):
    # No optimizer update. Exercise the same serialization as resume.pt.
    monkeypatch.setattr(runtime,"signature",lambda *args: {"format":17})
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.cuda,"get_rng_state",lambda:torch.zeros(1))
        monkeypatch.setattr(torch.cuda,"set_rng_state",lambda _:None)
    net=torch.nn.Linear(2,1)
    opt=torch.optim.AdamW([dict(params=list(net.parameters()),active=True)])
    cfg=dict(total_steps=14000,decay_steps=2000,arch="base",entry_mode="single",desc_mode="phys",seed=73,execution="graph")
    c=runtime.controller()
    runtime.adjust(c,"s",2951,[1.,2.],[1.,.5],.5)
    net.monitor=dict(hash="panel",mode="phys",controller=c,exposure={"observation":7})
    path=tmp_path/"state.pt"
    runtime.checkpoint(path,net,opt,3000,cfg,[{"step":3000}])
    expected=torch.rand(4)
    net.monitor["controller"]=runtime.controller()
    for fork in (False,True):
        args=dict(cfg,total_steps=4000,decay_steps=1000) if fork else cfg
        step,h=runtime.restore(path,net,opt,args,False,fork)
        assert step==3000 and h[-1]["step"]==step and net.monitor["controller"]==c
        assert torch.equal(torch.rand(4),expected) and not opt.state
    with pytest.raises(AssertionError):
        runtime.restore(path,net,opt,dict(cfg,total_steps=5000,decay_steps=1000),False,True)
    old=torch.load(path,weights_only=True)
    for version in (15,16,17):
        torch.save(dict(old,version=version),path)
        with pytest.raises(AssertionError):
            runtime.restore(path,net,opt,cfg,False)

def test_v18_centered_gradient_and_filter():
    from pd_here_stage79_v3.model import local18

    x = torch.tensor(
        [0.2, 0.0, -0.5, 0.1, 0.3], dtype=torch.float64, requires_grad=True
    )
    w = torch.tensor([1.0, 2.0, 3.0, 1.0, 10.0], dtype=x.dtype)
    g = torch.tensor([0, 0, 0, 1, 1])
    loss, ok = local18(x, w, g, 2)
    assert ok.tolist() == [True, False]
    (loss * ok).sum().backward()
    assert x.grad.sum().abs() < 1e-12 and not x.grad[-2:].any() and x.grad.norm() > 0


def test_v18_probe_whitelist():
    from pd_here_stage79_v3.probe18 import candidates, allowed

    for k in ("L8_TIRS", "L9_TIRS2", "VIIRS_LST"):
        with pytest.raises(ValueError):
            list(candidates(None, ["no load"], k))
    assert allowed("S2_MSI", "S1_SAR") and allowed("S2_MSI", "SLSTR_LST")


def test_v18_frozen_readout_common_cells():
    from pd_here_stage79_v3.model import FrozenReadout, Operator
    from pd_here_stage79_v3.data import matched

    # Source and target are identical, with unequal QA across channels.
    v = view(n=64)
    v.q[0, 0, 0] = False
    d = NS(
        obs={
            "a": dict(sensor_row("S2_MSI"), site_id="s"),
            "b": dict(sensor_row("L8_OLI"), site_id="s"),
        },
        site_fold={"s": 0},
        get=lambda k: v,
    )
    p = bundle(d, [("a", [("b", 20)])], REFERENCES, None, "cpu", training_pair=True)
    t = p.cross
    assert torch.equal(p.own[t.source, t.idx[t.group, 1]], t.y)
    ref = FrozenReadout(
        dict(
            B_A=torch.zeros(512, 128),
            B_B=torch.randn(512, 128) * 0.01,
            ref_operator=Operator("phys").state_dict(),
        )
    )
    z = torch.randn(1, 196, 512, requires_grad=True)
    a, b = (ref(p, z, k) for k in ("u_eq", "j_fix"))
    torch.testing.assert_close(a, b)
    a.backward()
    assert z.grad.norm() > 0 and all(
        not w.requires_grad and w.grad is None for w in ref.parameters()
    )
    assert "matrix" in dict(ref.named_buffers()) and ref.matrix.grad is None


def test_v18_real_split_and_sampling():
    from pd_here_stage79_v3.calibration import META, split
    from pd_here_stage79_v3.data import DEST, read, Inputs
    from pd_here_stage79_v3.sampling import SiteStreams, PAIRS

    if not META.exists():
        pytest.skip("needs real calibration")
    d = Inputs()
    m = split(d)
    assert m["site_fold"] == read(META)["site_fold"] and not m["shared_parent_products"]
    grid = read(DEST / "availability.json")["grid"]
    a, b = [SiteStreams(d, grid, m["site_fold"]) for _ in range(2)]
    assert a.single(80) == b.single(80)
    assert set(m["excluded"]).isdisjoint(d.obs[k]["site_id"] for k in a.grid)
    for i in range(150):
        rows = a.pairs(i)
        assert rows == b.pairs(i)
        assert len({d.obs[k]["site_id"] for k, _ in rows}) == 10
        assert all(
            (d.obs[x]["payload"], d.obs[y]["payload"]) in PAIRS for x, ((y, g),) in rows
        )


def test_v18_gate_replay_and_fork():
    from pd_here_stage79_v3.data import DEST, read
    from pd_here_stage79_v3.calibration import ORIGIN

    with pytest.raises(ValueError):
        runtime.fork_v17_from(ORIGIN.with_name("step_14000.pt"), None, None)
    DEST = DEST.parent / "stage79_joint_v18"
    if not (DEST / "preflight.json").exists():
        pytest.skip("needs real v18 gate")
    evidence = read(DEST / "preflight.json")
    assert evidence["origin"]["max_diff"] == 0 and evidence["origin"]["rng"]
    assert (
        evidence["origin"]["model_tensors"] >= 393
        and evidence["origin"]["adam_states"] > 0
    )
    for arm in ("j_fix", "u_eq"):
        assert (
            evidence["arms"][arm]["loss_error"]
            == evidence["arms"][arm]["grad_error"]
            == 0
        )


def test_v19_support_geometry_and_legal():
    from pd_here_stage79_v3.support19 import legal, support

    a = view(pitch=10.0, n=224)
    b = view(bands=radar(), pitch=10.0, n=224)
    m = support(a, b)
    assert m is not None and m["coarse"] == 3 and m["fine"] == 3
    assert abs(m["neff"] - 49.0) < 1e-6 and abs(float(m["pi"].sum()) - 1.0) < 1e-6

    # Multi-scale compatible (e.g. OLCI 300m x 40 vs SLSTR 1000m x 12 -> 12km footprint, >= 4 coarse cells).
    olci = view(pitch=300.0, n=40)
    slstr = view(bands=thermal(), pitch=1000.0, n=12)
    ms = support(olci, slstr)
    assert ms is not None and ms["neff"] >= 4.0 and ms["a_coarse"] is False
    # Each fine token assigned exclusively to at most one coarse region.
    assert len(np.unique(ms["col"])) == len(ms["col"])

    # Insufficient footprint overlap (2.24km S2 vs 1000m SLSTR cannot form 4 independent 4km coarse cells).
    assert support(a, slstr) is None

    # Legality rules: cross-payload only, no same-sat Landsat, no sealed pairs.
    s2 = dict(sensor_row("S2_MSI"), site_id="s1")
    s2_late = dict(sensor_row("S2_MSI", "2023-07-12"), site_id="s1")
    s1 = dict(sensor_row("S1_SAR"), site_id="s1")
    l8_oli = dict(sensor_row("L8_OLI"), site_id="s1")
    l8_tirs = dict(sensor_row("L8_TIRS"), site_id="s1")
    assert legal(s2, s1) and legal(s1, s2)
    assert not legal(s2, s2_late)  # no same-payload temporal
    assert not legal(l8_oli, l8_tirs)  # no same-sat Landsat
    assert not legal(s2, l8_tirs)  # sealed pair


def test_v19_centered_shift_invariance_and_zero_sum_grad():
    from pd_here_stage79_v3.model import sum_by
    from pd_here_stage79_v3.xjepa import centered

    idx = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 1])
    pi = torch.tensor([0.2, 0.3, 0.4, 0.1, 0.1, 0.2, 0.2, 0.25, 0.25])
    pred = torch.randn(9, 16, requires_grad=True)
    target = torch.randn(9, 16, requires_grad=True)
    shift = torch.randn(2, 16)

    l1, a1, z1 = centered(pred, target, pi, idx, 2)
    l2, _, _ = centered(pred + shift[idx], target, pi, idx, 2)
    torch.testing.assert_close(l1, l2, atol=1e-6, rtol=1e-6)
    l1.sum().backward()
    assert target.grad is None
    grad_sum = sum_by(pred.grad, idx, 2)
    torch.testing.assert_close(grad_sum, torch.zeros_like(grad_sum), atol=1e-6, rtol=1e-6)


def test_v19_joint19_predictor_and_no_cross_y():
    from pd_here_stage79_v3.xjepa import Joint19, make_pair, spatial_variance

    net = Joint19(False, "phys", "base", "single").train()
    assert net.cross_latent is None
    opt = runtime.optim(net)
    assert any(p is next(net.predictor.parameters()) for g in opt.param_groups if g["name"] == "heads" for p in g["params"])

    s2_v = view(pitch=10.0, n=224)
    s1_v = view(bands=radar(), pitch=10.0, n=224)
    d = NS(
        obs={
            "a": dict(sensor_row("S2_MSI"), site_id="s1"),
            "b": dict(sensor_row("S1_SAR"), site_id="s1"),
        },
        get=lambda k: s2_v if k == "a" else s1_v,
        xjepa=True,
    )
    b = bundle(d, [("a", []), ("b", [])], REFERENCES, 7, "cpu", cross=True, pair_rows=[("a", "b"), ("b", "a")])
    assert hasattr(b, "xpair") and b.cross is None

    # Mode u (wc=0): no xjepa, no predictor grad.
    net.zero_grad(set_to_none=True)
    mu = net(b, 0.5, 0.0)
    assert "xjepa" not in mu and not {"cross_y", "cross_f", "value_mean"}.intersection(mu)
    mu["total"].backward()
    assert all(p.grad is None for p in net.predictor.parameters())

    # Mode j_xjepa (wc=0.5): xjepa active, zero cross_y, teacher independent of condition swap.
    net.zero_grad(set_to_none=True)
    diag = []
    mj = net(b, 0.5, 0.5, diagnostic=diag)
    assert {"single", "xjepa", "total"} <= set(mj)
    assert not {"cross_y", "cross_f", "value_mean"}.intersection(mj)
    svar = spatial_variance(diag, n=2)
    assert svar["pred_spatial_var"] > 0 and svar["teacher_spatial_var"] > 0
    mj["total"].backward()
    assert any(p.grad is not None and p.grad.norm() > 0 for p in net.predictor.parameters())
    assert all(p.grad is None for p in net.teacher.parameters())

    with torch.no_grad():
        d0, d1 = [], []
        net.pair_loss(b.xpair, diagnostic=d0)
        net.pair_loss(b.xpair, diagnostic=d1, swap=lambda t, rel: (t.roll(1, 0), rel.roll(1, 0)))
        for (_, y0, _, _, a0, z0), (_, y1, _, _, a1, z1) in zip(d0, d1, strict=True):
            assert torch.equal(y0, y1) and torch.equal(z0, z1)
            assert float((a0 - a1).abs().max()) > 1e-4


def test_v19_adjust19_four_layer_controller_and_weights():
    assert runtime.weights(1000, "j_xjepa")[1] == 0.0
    assert runtime.weights(1001, "j_xjepa")[1] > 0.0
    assert abs(runtime.weights(1999, "j_xjepa")[1] - 0.5) < 1e-12
    assert runtime.weights(5000, "u")[1] == 0.0

    # Shallow-only active batch (L2=L3=0): controls on L0/L1 without collapsing or raising.
    st = runtime.controller()
    rec = runtime.adjust19(st, 2001, [1.0, 2.0, 2.0, 1.0, 1.0], [0.5, 0.2, 0.4, 0.0, 0.0], 0.5)
    assert rec is not None and rec["active_layers"] == ["L0", "L1"]
    assert 0.05 <= rec["next_weight"] <= 1.5

    # Fast down-weight when peak active ratio exceeds cap=0.30.
    st2 = runtime.controller()
    st2["lambda_c"] = 1.0
    rec2 = runtime.adjust19(st2, 2001, [1.0, 1.0, 1.0, 1.0, 1.0], [0.2, 0.1, 0.6, 0.1, 0.1], 1.0)
    assert abs(rec2["next_weight"] - 0.5) < 1e-6  # 1.0 * (0.30 / 0.60)

    # Upper bound 1.5 and decaying freeze.
    st3 = runtime.controller()
    st3["lambda_c"] = 1.45
    rec3 = runtime.adjust19(st3, 2001, [1.0, 1.0, 1.0, 1.0, 1.0], [0.01, 0.01, 0.01, 0.01, 0.01], 1.0)
    assert rec3["next_weight"] <= 1.5
    assert runtime.adjust19(st3, 12001, [1.0]*5, [0.1]*5, 1.0, decaying=True) is None


def test_v19_real_streams_and_support():
    from pd_here_stage79_v3.data import DEST, Inputs, read
    from pd_here_stage79_v3.geometry import protected
    from pd_here_stage79_v3.sampling19 import Streams19
    from pd_here_stage79_v3.support19 import legal

    if not (DEST / "support20.json").exists():
        pytest.skip("needs real v19 support")
    d = Inputs()
    grid = read(DEST / "availability.json")["grid"]
    a, b = [Streams19(d, grid, True, 73) for _ in range(2)]
    for i in range(60):
        r1, r2 = a.pairs(i), b.pairs(i)
        assert r1 == r2 and len(r1) == 20
        assert len({d.obs[x]["site_id"] for x, _ in r1}) == 20
        for x, y in r1:
            ox, oy = d.obs[x], d.obs[y]
            assert ox["payload"] != oy["payload"]
            assert not protected(ox["payload"], oy["payload"])
            assert legal(ox, oy)


def test_v20_queue_filter_resume_and_capacity(tmp_path):
    from pd_here_stage79_v3.contrast20 import FIFO
    bucket=("S1_SAR",2)
    q=FIFO()
    for i in range(70):
        q.push([(bucket,i,str(i),torch.full((49,2),float(i),requires_grad=True))])
    z,meta=q.data[bucket]
    assert z.shape==(256,2) and not z.requires_grad and meta[0]==(6,"6")
    assert len(q.negatives(bucket,6,"7","8"))==244
    assert q.negatives(("S1_SAR",1),0,"x","y") is None
    torch.save(q.data,tmp_path/"fifo.pt")
    clone=FIFO()
    clone.restore(torch.load(tmp_path/"fifo.pt",weights_only=True),"cpu")
    for f in (clone,q):f.push([(bucket,71,"71",torch.randn(4,2)*0)])
    assert clone.data[bucket][1]==q.data[bucket][1]
    assert torch.equal(clone.data[bucket][0],q.data[bucket][0])


def test_v20_equal_mass_and_controller():
    from pd_here_stage79_v3.contrast20 import contrast
    q=torch.eye(4,requires_grad=True)
    k=torch.eye(4,requires_grad=True)
    a=contrast(q,k,torch.zeros(1,4),torch.ones(4)/4)
    b=contrast(q,k,torch.zeros(256,4),torch.ones(4)/4)
    torch.testing.assert_close(a,b)
    b.backward()
    assert q.grad.norm()>0 and k.grad.norm()>0
    st=runtime.controller()
    rec=runtime.adjust19(st,2001,[1.]*5,[1000.]*5,.5)
    assert 1e-4<=rec["next_weight"]<.05


def test_v20_seeded_sampler_and_cache():
    from pd_here_stage79_v3.data import DEST,Inputs,read,REFERENCES
    from pd_here_stage79_v3.sampling20 import Streams20
    from pd_here_stage79_v3.cache20 import preheat
    from pd_here_stage79_v3.gate20 import equal
    from pd_here_stage79_v3.batch import bundle
    d=Inputs()
    d.contrast=True
    grid=read(DEST/"availability.json")["grid"]
    a,b=[Streams20(d,grid) for _ in range(2)]
    assert a.single(13)==b.single(13)
    d.edges=a.edges
    one=[p for p in d.edges if p[::-1] not in d.edges]
    assert len(one)==27 and all(d.obs[x]["payload"]=="NAIP" for x,y in one)
    for i in range(100):
        pairs=a.pairs(i)
        assert pairs==b.pairs(i) and len({d.obs[x]["site_id"] for x,y in pairs})==10
    pairs=[one[0],*pairs[:9]]
    rows=a.single(0)[:20]
    def get():return bundle(d,rows,REFERENCES,123,"cpu",pair_rows=pairs)
    before=get()
    sub={x:grid[x] for x in [*(x for x,_ in rows),*(x for p in pairs for x in p)]}
    preheat(d,sub,{e for p in pairs for e in (p,p[::-1]) if e in d.edges})
    after=get()
    equal(before,after)
    assert (1,0) not in [(r[0],r[1]) for r in after.xpair.arrows]


@pytest.mark.parametrize("mode",["route_a","route_b"])
def test_v20_targets_and_fixed_candidates(mode):
    from pd_here_stage79_v3.data import DEST,Inputs,read
    from pd_here_stage79_v3.contrast20 import Joint20,pack
    from pd_here_stage79_v3.probe20 import swap_stats
    d=Inputs()
    pairs=sorted({d.obs[x]["payload"]:(x,y) for x,y in read(DEST/"support20.json")["edges"]}.values())[:2]
    b=pack(d,pairs,directed=True)
    m=Joint20(mode,False).eval()
    diag=[]
    loss=m.pair_loss(b,diagnostic=diag).mean()
    assert all(q.requires_grad and k.requires_grad==(mode=="route_b") for q,k,bank,pi in diag)
    loss.backward()
    assert m.predictor.g.out.weight.grad.norm()>0
    if mode=="route_a":
        assert all(p.grad is None for p in m.g_ema.parameters())
        m.queue.push(m.pending)
        proof=swap_stats(m,b,[1,0])[0]
        assert proof["candidate_diff"]==0 and proof["query_diff"]>0
    else:
        assert m.g_ema is None

def test_v20_checkpoint_roundtrip_queue_controller_rng(tmp_path,monkeypatch):
    from pd_here_stage79_v3.contrast20 import FIFO
    if not torch.cuda.is_available():
        pytest.skip("CUDA checkpoint")
    monkeypatch.setattr(runtime,"signature",lambda *args:{"format":20})
    net=torch.nn.Linear(3,2).cuda()
    net.monitor=dict(hash="panel",mode="phys",controller=runtime.controller())
    net.queue=FIFO()
    net.queue.push([(("S2",3),"s","parent",torch.eye(3,device="cuda"))])
    args=dict(arch="base",entry_mode="single",desc_mode="phys",seed=73,execution="graph",pair_mode="route_a")
    opt=torch.optim.AdamW([dict(params=net.parameters(),active=True)])
    path=tmp_path/"resume.pt"
    runtime.checkpoint(path,net,opt,2000,args,[{"step":2000}])
    expected=torch.rand(3,device="cuda")
    net.monitor["controller"]["lambda_c"]=1e-4
    net.queue=FIFO()
    assert runtime.restore(path,net,opt,args,False)==(2000,[{"step":2000}])
    assert torch.equal(expected,torch.rand(3,device="cuda"))
    assert net.monitor["controller"]["lambda_c"]==.5
    assert torch.equal(net.queue.data["S2",3][0],torch.eye(3,device="cuda"))
    with pytest.raises(AssertionError):
        runtime.restore(path,net,opt,dict(args,pair_mode="route_b"),False)

"""Zero-update Step-0 gate for Joint v19 pure physical-conditioned Cross-JEPA."""

from collections import defaultdict
import math
from pathlib import Path
import random
import statistics
import time

import torch

from .batch import frozen, prefetch_batches
from .data import DEST, REFERENCES, V17, Inputs, read, save, sha
from .evaluation import export_encoder, load_encoder
from .geometry import protected
from .model import GraphAccel, sum_by
from .runtime import (
    BS,
    all_layer_norms,
    controller,
    measure19,
    optim,
    partitions,
    schedule,
    signature,
)
from .sampling19 import Streams19
from .support19 import legal
from .xjepa import Joint19, centered, make_pair, spatial_variance


def _verify_edges(d, support_doc, plan_doc):
    train = set(d.m["train"])
    h1 = set(d.m["h1"])
    assert train.isdisjoint(h1) and len(train) == 3000
    edges = support_doc["edges"]
    by_dir = defaultdict(list)
    for a, b in edges:
        x, y = d.obs[a], d.obs[b]
        assert x["site_id"] in train and x["site_id"] not in h1
        assert x["site_id"] == y["site_id"]
        assert x["payload"] != y["payload"], "same-payload temporal edge leaked"
        assert not protected(x["payload"], y["payload"]), "sealed pair leaked"
        assert legal(x, y), "ineligible or same-sat Landsat edge leaked"
        by_dir[f"{x['payload']}->{y['payload']}"].append((a, b))
    active_dirs = sorted(by_dir)
    assert len(active_dirs) == 16, f"Expected 16 active directions, got {len(active_dirs)}"
    assert set(active_dirs) == set(plan_doc["exposures"]), "sampling plan mismatch"
    assert all(v > 0 for v in plan_doc["exposures"].values())
    return by_dir


def _verify_step0_parity(net, stats):
    v17_ep0 = V17 / "s79joint_ep00_base_single_phys_73/ema_0.pt"
    ref = torch.load(v17_ep0, map_location="cpu", weights_only=True)
    sd = net.encoder.state_dict()
    assert set(sd) == set(ref["encoder"])
    max_diff = max(
        float((sd[k].cpu().float() - ref["encoder"][k].float()).abs().max()) for k in sd
    )
    assert max_diff == 0.0, f"Step-0 encoder mismatch vs v17: {max_diff}"
    t_sd = net.teacher.state_dict()
    teacher_diff = max(
        float((sd[k].cpu().float() - t_sd[k].cpu().float()).abs().max()) for k in sd
    )
    assert teacher_diff == 0.0 and net.cross_latent is None
    export_path = DEST / "ema_0.pt"
    export_encoder(net.teacher, export_path, stats, 0)
    reloaded, meta = load_encoder(export_path, device="cpu")
    r_sd = reloaded.state_dict()
    reload_diff = max(
        float((sd[k].cpu().float() - r_sd[k].float()).abs().max()) for k in sd
    )
    assert reload_diff == 0.0 and meta["version"] == 19
    return dict(
        v17_reference=str(v17_ep0),
        v17_reference_sha=sha(v17_ep0),
        export_path=str(export_path),
        export_sha=sha(export_path),
        encoder_tensors=len(sd),
        max_diff_vs_v17=max_diff,
        teacher_diff=teacher_diff,
        reload_diff=reload_diff,
    )


def _audit_directions(d, net, by_dir):
    report = {}
    for key in sorted(by_dir):
        edge = by_dir[key][0]
        pair = make_pair(d, [edge], "cuda")
        net.zero_grad(set_to_none=True)
        diag_buf = []
        loss_vec = net.pair_loss(pair, diagnostic=diag_buf)
        loss = loss_vec.mean()
        val = float(loss.detach())
        assert math.isfinite(val) and val > 0.0, (key, val)
        gn = all_layer_norms(net, loss)
        assert all(math.isfinite(x) for x in gn), (key, gn)
        assert len(pair.maps) == 1
        u, v, f = pair.maps[0]
        n_regions = int(len(f[0]))
        pi = f[1]
        neff = float(1.0 / pi.square().sum())
        assert neff >= 4.0 - 1e-5, (key, neff)
        assert gn[0] > 0.0 and gn[1 + u] > 0.0, (key, u, gn)
        for lv in range(u + 1, 4):
            assert gn[1 + lv] == 0.0, (key, u, lv, gn)
        report[key] = dict(
            edge=list(edge),
            level=f"C{u}->C{v}",
            regions=n_regions,
            neff=neff,
            loss=val,
            grad_norms=gn,
            spatial=spatial_variance(diag_buf, n=1),
        )
        net.zero_grad(set_to_none=True)
    return report


def _verify_centering_and_condition(net, xpair):
    n = len(xpair.dirs)
    net.zero_grad(set_to_none=True)
    diag_orig = []
    with torch.no_grad():
        loss_orig = net.pair_loss(xpair, diagnostic=diag_orig)
        diag_swap = []
        loss_swap = net.pair_loss(
            xpair,
            diagnostic=diag_swap,
            swap=lambda t, rel: (t.roll(1, 0), rel.roll(1, 0)),
        )
    # 1. Exact spatial-shift invariance and zero-sum gradient on real predictions.
    max_shift_loss_diff = 0.0
    max_grad_sum = 0.0
    gen = torch.Generator(device="cuda").manual_seed(1901)
    for pred, y, pi, idx, _, _ in diag_orig:
        p0 = pred.detach().clone().requires_grad_(True)
        shift = torch.randn((n, pred.size(-1)), generator=gen, device=pred.device)
        l1, _, _ = centered(p0, y, pi, idx, n)
        with torch.no_grad():
            l2, _, _ = centered(p0.detach() + shift[idx], y, pi, idx, n)
        max_shift_loss_diff = max(max_shift_loss_diff, float((l1 - l2).abs().max()))
        l1.sum().backward()
        grad_sum = sum_by(p0.grad, idx, n)
        max_grad_sum = max(max_grad_sum, float(grad_sum.abs().max()))
    assert max_shift_loss_diff < 1e-6, max_shift_loss_diff
    assert max_grad_sum < 1e-6, max_grad_sum

    # 2. Teacher independence + multiplicative target physical condition sensitivity.
    teacher_diff = 0.0
    pred_diffs = []
    for (_, y0, _, _, a0, z0), (_, y1, _, _, a1, z1) in zip(
        diag_orig, diag_swap, strict=True
    ):
        teacher_diff = max(
            teacher_diff,
            float((y0 - y1).abs().max()),
            float((z0 - z1).abs().max()),
        )
        rel_diff = float((a0 - a1).norm() / a0.norm().clamp_min(1e-12))
        pred_diffs.append(rel_diff)
    assert teacher_diff == 0.0, teacher_diff
    mean_pred_rel_diff = sum(pred_diffs) / len(pred_diffs)
    loss_diff = float((loss_orig - loss_swap).abs().mean())
    assert mean_pred_rel_diff > 1e-3 and loss_diff > 0.0, (mean_pred_rel_diff, loss_diff)
    return dict(
        max_shift_loss_diff=max_shift_loss_diff,
        max_grad_sum=max_grad_sum,
        teacher_swap_diff=teacher_diff,
        centered_pred_swap_rel_diff=mean_pred_rel_diff,
        loss_swap_mean_abs_diff=loss_diff,
        spatial_orig=spatial_variance(diag_orig, n=n),
        spatial_swap=spatial_variance(diag_swap, n=n),
    )


def check():
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(73)
    random.seed(73)
    d = Inputs()
    d.xjepa = True
    stats, bad = frozen()
    census = read(DEST / "census.json")
    support_doc = read(DEST / "support19.json")
    plan_doc = read(DEST / "sampling_plan.json")
    assert sha(DEST / "support19.json") == census["support_sha"]
    assert (
        len(partitions()) == 10
        and partitions()
        == read(V17 / "s79joint_ep00_base_single_phys_73/preflight.json")["partitions"]
    )
    by_dir = _verify_edges(d, support_doc, plan_doc)

    net = Joint19(True, "phys", "base", "single").cuda().train()
    parity = _verify_step0_parity(net, stats)
    print("parity", parity["max_diff_vs_v17"], parity["encoder_tensors"], flush=True)

    opt = optim(net)
    schedule(opt, 2001, 14000, 2000)
    states = [p._version for p in net.parameters()]

    dir_audit = _audit_directions(d, net, by_dir)
    print("directions", len(dir_audit), "all_nonzero_grad=True", flush=True)

    grid = read(DEST / "availability.json")["grid"]
    streams = Streams19(d, grid, True, seed=73)
    single_rows = streams.single(13)
    pair_rows = {2001: streams.pairs(1000)}
    assert len(pair_rows[2001]) == 20
    _, batch = next(
        prefetch_batches(
            d,
            single_rows,
            stats,
            [(2001, 51)],
            bs=BS,
            pair_rows=pair_rows,
            cross_fn=lambda _: True,
            cross_latent_fn=lambda _: False,
            workers=0,
        )
    )
    assert len(batch.x) == 20 and len(batch.xpair.dirs) == 20
    math_proof = _verify_centering_and_condition(net, batch.xpair)
    print("math_proof", math_proof["max_shift_loss_diff"], math_proof["max_grad_sum"], flush=True)

    accel = GraphAccel(net, pair_size=20)
    rng = (torch.get_rng_state(), torch.cuda.get_rng_state())
    arms = {}
    for arm in ("u", "j_xjepa"):
        torch.set_rng_state(rng[0])
        torch.cuda.set_rng_state(rng[1])
        ws, wc = (0.5, 0.0) if arm == "u" else (0.5, 0.5)

        def step(graph, diag_buf=None):
            net.zero_grad(set_to_none=True)
            m = net(batch, ws, wc, graph, diagnostic=diag_buf)
            m["total"].backward()
            return {k: float(v.detach()) for k, v in m.items()}

        with torch.random.fork_rng():
            net.zero_grad(set_to_none=True)
            diag_buf = [] if wc > 0 else None
            m_ctrl = net(batch, ws, wc, None, diagnostic=diag_buf)
            ctrl_state = controller()
            ctrl_diag = measure19(net, m_ctrl, ctrl_state, 2001, ws, wc, 12000)
            svar = spatial_variance(diag_buf, n=20) if diag_buf else {}
            del m_ctrl
        if arm == "j_xjepa":
            assert "c" in ctrl_diag and ctrl_diag["c"] is not None
            assert 0.05 <= ctrl_diag["c"]["next_weight"] <= 1.5
            assert len(ctrl_diag["c"]["active_layers"]) >= 1

        with torch.random.fork_rng():
            eager = step(None)
            grads = {
                k: p.grad.cpu() for k, p in net.named_parameters() if p.grad is not None
            }
        assert not any(
            k.startswith(("teacher.", "response.delta", "response.latent"))
            for k in grads
        )
        if arm == "u":
            assert not any(k.startswith("predictor.") for k in grads)
        else:
            for req in ("predictor.psi.", "predictor.phi.", "predictor.q."):
                assert any(k.startswith(req) for k in grads), req
        assert all(torch.isfinite(v).all() for v in grads.values())

        torch.cuda.reset_peak_memory_stats()
        graph = step(accel)
        assert set(grads) == {
            k for k, p in net.named_parameters() if p.grad is not None
        }
        grad_err = max(
            float((grads[k] - p.grad.cpu()).abs().max())
            for k, p in net.named_parameters()
            if k in grads
        )
        loss_err = max(abs(eager[k] - graph[k]) for k in graph)
        print(arm, "loss_err=", loss_err, "grad_err=", grad_err, graph, flush=True)
        assert loss_err == 0.0 and grad_err == 0.0
        del grads

        times = []
        for _ in range(11):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            step(accel)
            torch.cuda.synchronize()
            times.append(1000.0 * (time.perf_counter() - t0))
        arms[arm] = dict(
            loss=graph,
            loss_error=loss_err,
            grad_error=grad_err,
            controller=ctrl_diag,
            spatial=svar,
            median_ms=statistics.median(times[1:]),
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        )

    assert arms["u"]["loss"]["total"] == arms["j_xjepa"]["loss"]["single"]
    assert states == [p._version for p in net.parameters()], "Optimizer update detected"

    preflight = dict(
        version=19,
        updates=0,
        passed=True,
        seed=73,
        parity=parity,
        export_sha=parity["export_sha"],
        support_sha=sha(DEST / "support19.json"),
        sampling_sha=sha(DEST / "sampling_plan.json"),
        census_sha=sha(DEST / "census.json"),
        partitions=partitions(),
        directions=dir_audit,
        math_proof=math_proof,
        arms=arms,
        signature=signature(),
    )
    save(DEST / "preflight.json", preflight)

    cwd = str(Path(__file__).resolve().parents[2])
    delivery = dict(
        version=19,
        passed=True,
        updates=0,
        cwd=cwd,
        preflight_sha=sha(DEST / "preflight.json"),
        export_sha=parity["export_sha"],
        support_sha=preflight["support_sha"],
        sampling_sha=preflight["sampling_sha"],
        eligible_edges=support_doc["eligible"],
        loaded_edges=support_doc["loaded"],
        active_directions=len(dir_audit),
        station_count=plan_doc["station_count"],
        commands=dict(
            gpu0_j_xjepa="python -B scripts/train_stage79_v3.py --name s79joint_v19_j_xjepa --pair-mode j_xjepa --total-steps 14000",
            gpu1_u="python -B scripts/train_stage79_v3.py --name s79joint_v19_u --pair-mode u --total-steps 14000",
        ),
        parity=parity,
        math_proof=math_proof,
        arms=arms,
    )
    save(DEST / "delivery_report.json", delivery)
    print("GATE19 PASSED (updates=0)", flush=True)

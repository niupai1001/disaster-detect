"""Isolated tests. No updates or writes to archived v20 evidence."""

import os
import sys
from pathlib import Path

if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
    raise RuntimeError("v20b tests require CUDA_VISIBLE_DEVICES=1")
import torch
import pytest
from torch.nn import functional as F

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "scripts"), str(root / "src")]
from pd_here_stage79_v3 import runtime
from pd_here_stage79_v3.contrast20 import contrast
from pd_here_stage79_v3.v20b import runtime_b as rb
from pd_here_stage79_v3.v20b.model_b import in_batch


def test_parent_signature():
    assert torch.cuda.device_count() == 1
    assert (
        runtime.signature()
        == runtime.read(runtime.DEST / "preflight.json")["signature"]
    )
    assert len(rb.signature_b()) == 6


def features(n):
    g = torch.Generator().manual_seed(73)
    return {
        k: (
            F.normalize(torch.randn(4, 16, generator=g), dim=-1).requires_grad_(),
            torch.full((4,), 0.25),
        )
        for k in range(n)
    }


def test_batch_negatives_no_cross_gradient():
    bucket = ("S1", 2)
    rows = [
        (0, 1, bucket, 1, "t", "s"),
        (2, 3, bucket, 2, "yes", "z"),
        (4, 5, bucket, 1, "same_site", "w"),
        (6, 7, bucket, 3, "t", "o"),
        (8, 9, bucket, 4, "s", "a"),
        (10, 11, ("S1", 1), 5, "other_level", "b"),
        (12, 13, ("S2", 2), 6, "other_payload", "c"),
    ]
    x = features(14)
    diag = []
    loss = in_batch(rows, x, diag)
    q, k, bank, pi = diag[0]
    assert torch.equal(bank, x[3][0]) and not bank.requires_grad
    assert torch.equal(loss[0], contrast(q, k, bank, pi))
    loss[0].backward()
    assert q.grad.norm() > 0 and k.grad.norm() > 0
    assert all(
        t.grad is None or t.grad.count_nonzero() == 0
        for i, (t, _) in x.items()
        if i >= 2
    )
    # Subsequent batches cannot see a key from this one.
    solo = []
    y = in_batch(rows[:1], x, solo)
    assert solo[0][2] is None and torch.equal(y[0], contrast(q, k, None, pi))


def test_symmetric_both_arrows():
    x = features(2)
    arrows = [(0, 1, ("S1", 2), 1, "x", "y"), (1, 0, ("S2", 2), 1, "y", "x")]
    a, b = in_batch(arrows, x)
    for z in (a, b):
        grads = torch.autograd.grad(z, [x[0][0], x[1][0]], retain_graph=True)
        assert all(torch.isfinite(g).all() and g.norm() > 0 for g in grads)


def test_warmup_ticks():
    assert rb.controller()["lambda_c"] == 0.05
    assert rb.weights(1000)[1] == 0 and 0 < rb.weights(1001)[1] < 0.002
    assert rb.weights(1499)[1] == rb.weights(1500)[1] == 0.5
    assert [i for i in range(2001) if rb.cross_tick(i)] == list(range(1200, 2001, 25))
    assert [i for i in range(2001, 14000) if rb.cross_tick(i)] == list(
        range(2001, 12000, 50)
    )
    assert all(rb.weights(i)[0] == runtime.weights(i, "u")[0] for i in range(14000))


def test_early_guard(monkeypatch):
    state = rb.controller()
    monkeypatch.setattr(runtime, "all_layer_norms", lambda net, x: [x] * 5)
    m = dict(single=1.0, xjepa=50.0)
    assert rb.measure_b(None, m, state, 1199, 0, 0.02) == {}
    rec = rb.measure_b(None, m, state, 1200, 0, 0.02)["c"]
    assert rec["max_active_ratio"] == 1 and rec["next_weight"] == pytest.approx(0.015)
    assert state["counts"]["c"] == 1
    assert rb.measure_b(None, m, state, 12000, 0, 0.02) == {}


def test_resume_exact(tmp_path):
    net = torch.nn.Linear(2, 3).cuda()
    opt = torch.optim.AdamW([dict(params=net.parameters(), active=True)])
    args = dict(
        arch="base",
        entry_mode="single",
        desc_mode="phys",
        seed=73,
        execution="graph",
        pair_mode="route_b",
        b_signature=rb.signature_b(),
    )
    state = rb.controller()
    runtime.adjust19(state, 1200, [1.0] * 5, [20.0] * 5, 0.02)
    net.monitor = dict(hash="panel", mode="phys", controller=state)
    path = tmp_path / "resume.pt"
    weights = net.weight.detach().clone()
    runtime.checkpoint(path, net, opt, 1200, args, [dict(step=1200)])
    assert torch.load(path, weights_only=True, map_location="cpu")["fifo"] == {}
    ref = torch.rand(5, device="cuda")
    with torch.no_grad():
        net.weight.zero_()
    net.monitor["controller"] = rb.controller()
    assert runtime.restore(path, net, opt, args, False) == (1200, [dict(step=1200)])
    assert torch.equal(net.weight, weights) and torch.equal(
        torch.rand(5, device="cuda"), ref
    )
    assert net.monitor["controller"] == state
    with pytest.raises(AssertionError):
        runtime.restore(path, net, opt, dict(args, b_signature={}), False)

"""Read-only parent checks and an isolated zero-update Gate 0 for B."""

import gc
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path

import torch

from ..batch import bundle, frozen, prefetch_batches, transfer
from ..cache20 import preheat
from ..contrast20 import pack
from ..data import DEST, Inputs, read, save, sha
from ..gate20 import _verify_edges, equal
from ..model import GraphAccel
from ..runtime import (
    all_layer_norms,
    optim,
    partitions,
    require_gate19,
    schedule,
    signature,
)
from ..sampling20 import Streams20
from ..xjepa import Joint19
from .model_b import JointB
from .runtime_b import controller, measure_b, signature_b


def check():
    assert (
        os.environ.get("CUDA_VISIBLE_DEVICES") == "1" and torch.cuda.device_count() == 1
    )
    original = require_gate19()
    assert signature() == read(DEST / "preflight.json")["signature"]
    d = Inputs()
    d.contrast = True
    stats, _ = frozen()
    grid = read(DEST / "availability.json")["grid"]
    doc = read(DEST / "support20.json")
    plan = read(DEST / "sampling_plan.json")
    by = _verify_edges(d, doc, plan)
    streams = Streams20(d, grid)
    d.edges = streams.edges
    singletons = [(x, y) for x, y in streams.edges if (y, x) not in streams.edges]
    assert len(singletons) == 27 and all(
        d.obs[x]["payload"] == "NAIP" for x, y in singletons
    )
    assert len(pack(d, singletons, "cpu").arrows) == 27
    rows = streams.single(13)
    tasks = [(j, j % 150) for j in range(2001, 2037)]
    pairs = {j: streams.pairs(j - 1001) for j, _ in tasks}

    def cpu():
        return bundle(d, rows[1020:1040], stats, 2001, "cpu", pair_rows=pairs[2001])

    raw = cpu()
    print("preheating", flush=True)
    cache = preheat(d, grid, streams.edges)
    test = cpu()
    equal(raw, test)
    del raw
    batch = transfer(test)
    print("cache", cache, flush=True)
    old = DEST.parent / "stage79_joint_v19" / "s79joint_v19_u" / "step_0.pt"
    ref = torch.load(old, map_location="cpu", weights_only=True, mmap=True)
    assert ref["version"] == 19 and ref["step"] == 0
    torch.manual_seed(73)
    base = Joint19(False, "phys", "base", "single")
    base.load_state_dict(ref["net"])
    base.cuda().train()
    torch.cuda.manual_seed(73)
    u = float(base(batch, 0.5, 0.0)["total"].detach())
    del base
    arms = {}
    for mode in ("route_b",):
        gc.collect()
        torch.cuda.empty_cache()
        torch.manual_seed(73)
        random.seed(73)
        net = JointB().cuda().train()
        for k, t in net.state_dict().items():
            if not k.startswith(("predictor.", "g_ema.")):
                assert torch.equal(t.cpu(), ref["net"][k]), k
        ref0 = torch.load(
            DEST / "ema_0.pt", weights_only=True, map_location="cpu", mmap=True
        )
        assert ref0["version"] == 20 and ref0["step"] == 0
        sd = net.encoder.state_dict()
        equal({k: t.cpu() for k, t in sd.items()}, ref0["encoder"])
        equal(net.teacher.state_dict(), sd)
        parity = dict(
            encoder_tensors=len(sd),
            v19_diff=0.0,
            v20_diff=0.0,
            export_sha=sha(DEST / "ema_0.pt"),
        )
        assert parity["encoder_tensors"] == 338
        opt = optim(net)
        schedule(opt, 2001, 14000, 2000)
        states = [p._version for p in net.parameters()]
        print(mode, "parity", parity, flush=True)
        directions = {}
        for direction, edges in sorted(by.items()):
            p = pack(d, [edges[0]], "cuda", directed=True)
            loss = net.pair_loss(p).mean()
            norms = all_layer_norms(net, loss)
            assert (
                math.isfinite(sum(norms))
                and max(norms[1:]) > 0
                and 0 < float(loss.detach()) < math.inf
            )
            directions[direction] = dict(
                loss=float(loss.detach()), grad=norms, regions=len(p.maps[0][3][0])
            )
            del loss
        print("directions", len(directions), flush=True)
        accel = GraphAccel(net, pair_size=20)

        def step(b, graph, net=net):
            net.zero_grad(set_to_none=True)
            m = net(b, 0.5, 0.05, graph)
            m["total"].backward()
            return {k: float(v.detach()) for k, v in m.items()}

        with torch.random.fork_rng():
            diag = []
            m = net(batch, 0.5, 0.05, diagnostic=diag)
            control = measure_b(net, m, controller(), 2001, 0.5, 0.05)
            assert not hasattr(net, "queue")
            remote = sum(z is not None for _, _, z, _ in diag)
            assert remote and all(
                q.requires_grad
                and k.requires_grad
                and (z is None or not z.requires_grad)
                for q, k, z, _ in diag
            )
            print("entry,L0..3", control["c"]["ratios"], "remote", remote, flush=True)
            assert control["c"]["max_active_ratio"] < 0.30
            del diag
            del m
        torch.cuda.manual_seed(73)
        with torch.random.fork_rng():
            eager = step(batch, None)
            grads = {
                k: p.grad.cpu() for k, p in net.named_parameters() if p.grad is not None
            }
        assert not any(k.startswith(("teacher.", "g_ema.")) for k in grads)
        assert all(torch.isfinite(v).all() for v in grads.values())
        torch.cuda.reset_peak_memory_stats()
        graph = step(batch, accel)
        assert set(grads) == {
            k for k, p in net.named_parameters() if p.grad is not None
        }
        grad_err = max(
            float((grads[k] - p.grad.cpu()).abs().max())
            for k, p in net.named_parameters()
            if k in grads
        )
        loss_err = max(abs(eager[k] - graph[k]) for k in graph)
        print(mode, graph, "errors", grad_err, loss_err, "single", u, flush=True)
        assert loss_err == grad_err == 0 and graph["single"] == u
        del grads
        times = []
        for _ in range(11):
            torch.cuda.synchronize()
            start = time.perf_counter()
            step(batch, accel)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
        e2e = []
        wait_ms = []
        stream = prefetch_batches(d, rows, stats, tasks, pair_rows=pairs, device="cpu")
        for _ in range(6):
            _, b = next(stream)
            step(transfer(b), accel)
        torch.cuda.synchronize()
        t0 = prev = time.perf_counter()
        for j, b in stream:
            wait_ms.append((time.perf_counter() - prev) * 1000)
            step(transfer(b), accel)
            torch.cuda.synchronize()
            now = time.perf_counter()
            e2e.append(1000 * (now - prev))
            prev = now
        assert (
            len(e2e) == 30
            and states == [p._version for p in net.parameters()]
            and not opt.state
        )
        arms[mode] = dict(
            loss=graph,
            loss_error=loss_err,
            grad_error=grad_err,
            directions=directions,
            controller=control,
            median_ms=statistics.median(times[1:]),
            e2e_median_ms=statistics.median(e2e),
            e2e_mean_ms=(prev - t0) * 1000 / 30,
            e2e_ms=e2e,
            cpu_wait_ms=wait_ms,
            cpu_wait_median_ms=statistics.median(wait_ms),
            cpu_wait_fraction=sum(wait_ms) / sum(e2e),
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        )
        print(
            mode,
            "times",
            arms[mode]["median_ms"],
            arms[mode]["e2e_mean_ms"],
            flush=True,
        )
        del step, net, accel, opt
    assert (
        signature()
        == original["signature"]
        == read(DEST / "preflight.json")["signature"]
    )
    preflight = dict(
        version=20,
        updates=0,
        passed=True,
        seed=73,
        parity=parity,
        v19_sha=sha(old),
        single_reference=u,
        cache=cache,
        cache_error=0,
        variant="v20b",
        gpu=1,
        device=torch.cuda.get_device_name(0),
        remote_arrows=remote,
        b_signature=signature_b(),
        parent_unchanged=True,
        single_error=0.0,
        lambda_c=0.05,
        export_sha=parity["export_sha"],
        support_sha=sha(DEST / "support20.json"),
        sampling_sha=sha(DEST / "sampling_plan.json"),
        partitions=partitions(),
        plan=plan,
        arms=arms,
        signature=signature(),
    )
    save(DEST / "preflight_v20b.json", preflight)
    command = (
        "$env:CUDA_VISIBLE_DEVICES='1'; $env:PYTHONDONTWRITEBYTECODE='1'; $env:CUBLAS_WORKSPACE_CONFIG=':4096:8'; "
        "$env:JOINT_LEGACY='N:/Users/yzh/Disater/earth-representation/scripts'; "
        f"& '{sys.executable}' -B scripts/train_v20b.py --name s79joint_v20b_route_b --pair-mode route_b --total-steps 14000 --seed 73"
    )
    save(
        DEST / "delivery_report_v20b.json",
        dict(
            preflight,
            cwd=str(Path.cwd()),
            gpu1_route_b=command,
            preflight_sha=sha(DEST / "preflight_v20b.json"),
        ),
    )
    print("GATE20b passed", flush=True)

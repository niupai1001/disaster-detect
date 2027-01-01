"""Zero-update Step-0 gate for Joint v20 paired contrast."""

import math
import random
import statistics
import time
from collections import defaultdict

import torch

from .batch import frozen, prefetch_batches
from .data import DEST, V17, Inputs, read, save, sha
from .evaluation import export_encoder, load_encoder
from .geometry import protected
from .model import GraphAccel
from .runtime import (
    all_layer_norms,
    controller,
    measure19,
    optim,
    partitions,
    schedule,
    signature,
)
from .support19 import legal
from .xjepa import Joint19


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
    assert len(active_dirs) == 16, (
        f"Expected 16 active directions, got {len(active_dirs)}"
    )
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
    assert reload_diff == 0.0 and meta["version"] == 20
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


import gc

from .batch import bundle, transfer
from .cache20 import preheat
from .contrast20 import Joint20, pack
from .probe20 import extract32, swap_stats
from .sampling20 import Streams20


def equal(a, b):
    if torch.is_tensor(a):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            equal(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        for x, y in zip(a, b, strict=True):
            equal(x, y)
    elif hasattr(a, "__dict__"):
        equal(vars(a), vars(b))
    else:
        assert a == b


def check():
    d = Inputs()
    d.contrast = True
    stats, _ = frozen()
    grid = read(DEST / "availability.json")["grid"]
    doc = read(DEST / "support20.json")
    plan = read(DEST / "sampling_plan.json")
    by = _verify_edges(d, doc, plan)
    streams = Streams20(d, grid)
    d.edges = streams.edges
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
    for mode in ("route_a", "route_b"):
        gc.collect()
        torch.cuda.empty_cache()
        torch.manual_seed(73)
        random.seed(73)
        net = Joint20(mode).cuda().train()
        for k, t in net.state_dict().items():
            if not k.startswith(("predictor.", "g_ema.")):
                assert torch.equal(t.cpu(), ref["net"][k]), k
        parity = _verify_step0_parity(net, stats)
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
        net.teacher.eval()
        keys = [
            k
            for k in sorted(grid)
            if d.obs[k]["payload"] == "S2_MSI" and len(d.get(k).bands) == 10
        ][:32]
        assert len(keys) == 32
        x = extract32(d, keys, net.teacher)
        y = extract32(d, keys, net.teacher, 1)
        diff = max(float((x[k] - y[k]).abs().max()) for k in keys)
        print("probe32", diff, flush=True)
        assert diff == 0, diff
        if mode == "route_a":
            net.eval()
            with torch.no_grad():
                net.pair_loss(batch.xpair)
            net.queue.push(net.pending)
            swap = swap_stats(
                net, batch.xpair, list(range(1, len(batch.xpair.arrows))) + [0]
            )[0]
            net.train()
            assert swap["query_diff"] > 1e-5
        else:
            with torch.no_grad():
                net.pair_loss(batch.xpair)
            net.queue.push(net.pending)
        accel = GraphAccel(net, pair_size=20)

        def step(b, graph, net=net):
            net.zero_grad(set_to_none=True)
            m = net(b, 0.5, 0.5, graph)
            m["total"].backward()
            return {k: float(v.detach()) for k, v in m.items()}

        with torch.random.fork_rng():
            m = net(batch, 0.5, 0.5)
            control = measure19(net, m, controller(), 2001, 0.5, 0.5, 12000)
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
            net.queue.push(net.pending)
        torch.cuda.synchronize()
        t0 = prev = time.perf_counter()
        for j, b in stream:
            wait_ms.append((time.perf_counter() - prev) * 1000)
            step(transfer(b), accel)
            net.queue.push(net.pending)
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
    assert diff == 0, diff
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
        probe32_error=diff,
        swap=swap,
        export_sha=parity["export_sha"],
        support_sha=sha(DEST / "support20.json"),
        sampling_sha=sha(DEST / "sampling_plan.json"),
        partitions=partitions(),
        plan=plan,
        arms=arms,
        signature=signature(),
    )
    save(DEST / "preflight.json", preflight)
    save(DEST / "delivery_report.json", preflight)
    print("GATE20 passed", flush=True)

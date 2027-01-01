"""Zero-update gate at the pinned pre-decay continuation point."""

import statistics, time, random
import torch
from .calibration import ORIGIN, META, pinned, digest, split
from .runtime import (
    optim,
    fork_v17_from,
    readout18,
    signature,
    partitions,
    diagnostic18,
)
from .sampling import SiteStreams
from .batch import prefetch_batches
from .model import GraphAccel, Model, forward18
from .data import DEST, Inputs, REFERENCES, read, save


def verify_fork(net, opt):
    ck = pinned(ORIGIN)
    assert torch.equal(ck["cpu"], torch.get_rng_state()) and torch.equal(
        ck["cuda"], torch.cuda.get_rng_state()
    )
    assert ck["random"] == random.getstate()
    for k, v in net.state_dict().items():
        assert torch.equal(v.cpu(), ck["net"][k]), k
    state = opt.state_dict()
    assert state["param_groups"] == ck["opt"]["param_groups"]
    for k, rec in ck["opt"]["state"].items():
        for name, val in rec.items():
            assert torch.equal(val, state["state"][k][name].cpu())
    return dict(
        model_tensors=len(ck["net"]),
        encoder_tensors=len(net.encoder.state_dict()),
        adam_states=len(state["state"]),
        max_diff=0,
        rng=True,
    )


def norms(net, m):
    groups = [net.encoder.entry] + [l.blocks[-1] for l in net.encoder.layers]
    groups = [list(g.parameters()) for g in groups]

    def grad(loss):
        g = iter(
            torch.autograd.grad(
                loss, sum(groups, []), retain_graph=True, allow_unused=True
            )
        )
        return torch.stack(
            [
                sum(
                    (
                        r.float().square().sum()
                        for r in [next(g) for _ in group]
                        if r is not None
                    ),
                    loss.new_zeros(()),
                ).sqrt()
                for group in groups
            ]
        )

    u = grad(m["single"])
    a = grad(m["aux"])
    assert a[-1] == 0 and a[3] > 0 and u[3] > 0
    return dict(
        single=u.tolist(), aux=a.tolist(), ratio=(a / u.clamp_min(1e-12)).tolist()
    )


def check():
    d = Inputs()
    ref, meta = readout18()
    assert split(d)["site_fold"] == meta["site_fold"]
    grid = read(DEST / "availability.json")["grid"]

    def streams():
        return SiteStreams(d, grid, meta["site_fold"])

    plan = streams().plan()
    save(DEST / "sampling_plan.json", plan)
    print("sampling", plan["sites"], plan["edges"], flush=True)
    net = Model(False).cuda().train()
    opt = optim(net)
    assert fork_v17_from(ORIGIN, net, opt)[0] == 12000
    proof = verify_fork(net, opt)
    print(proof, flush=True)
    states = [p._version for p in net.parameters()]
    s = streams()

    def batches():
        return prefetch_batches(
            d,
            s.single(80),
            REFERENCES,
            [(12000 + i, i) for i in range(32)],
            pair_rows={12000 + i: s.pairs(i) for i in range(32)},
        )

    ratios = []
    for i, b in batches():
        assert len(b.x) == 20 and len(b.paired.x) == 10
        assert len({d.obs[x]["site_id"] for x in b.paired.ids}) == 10
        assert all(
            d.obs[x]["site_id"] in meta["site_fold"] for x in b.ids + b.paired.ids
        )
        m = forward18(net, b, ref, "j_fix", 1.0)
        ratios.append(norms(net, m))
        del m
    median = statistics.median(x["ratio"][3] for x in ratios)
    weight = min(2.0, max(0.02, 0.15 / median))
    print("lambda", weight, flush=True)
    meta.update(
        lambda_aux=weight,
        gradient_audit=dict(
            median=median,
            layers=["entry", "L0_last", "L1_last", "L2_last", "L3_last"],
            batches=ratios,
        ),
    )
    results = {}
    accel = GraphAccel(net, pair_size=10)
    rng = (torch.get_rng_state(), torch.cuda.get_rng_state())
    for arm in ("u_eq", "j_fix"):
        torch.set_rng_state(rng[0])
        torch.cuda.set_rng_state(rng[1])

        def step(graph):
            net.zero_grad(set_to_none=True)
            m = forward18(net, b, ref, arm, weight, graph)
            m["total"].backward()
            return {k: float(v.detach()) for k, v in m.items()}

        with torch.random.fork_rng():
            diag = diagnostic18(net, forward18(net, b, ref, arm, weight))
        with torch.random.fork_rng():
            eager = step(None)
            grads = {
                k: p.grad.cpu() for k, p in net.named_parameters() if p.grad is not None
            }
        assert not any(
            k.startswith(
                ("cross_latent", "response.delta", "response.latent", "teacher.")
            )
            for k in grads
        )
        assert all(p.grad is None and not p.requires_grad for p in ref.parameters())
        torch.cuda.reset_peak_memory_stats()
        graph = step(accel)
        assert set(grads) == {
            k for k, p in net.named_parameters() if p.grad is not None
        }
        diff = max(
            float((grads[k] - p.grad.cpu()).abs().max())
            for k, p in net.named_parameters()
            if k in grads
        )
        err = max(abs(eager[k] - graph[k]) for k in graph)
        print(arm, err, diff, graph, flush=True)
        assert err == diff == 0 and all(torch.isfinite(v).all() for v in grads.values())
        del grads
        times = []
        for _ in range(11):
            torch.cuda.synchronize()
            start = time.perf_counter()
            step(accel)
            torch.cuda.synchronize()
            times.append(1000 * (time.perf_counter() - start))
        results[arm] = dict(
            loss=graph,
            loss_error=err,
            grad_error=diff,
            diag=diag,
            median_ms=statistics.median(times[1:]),
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        )
    assert results["u_eq"]["loss"]["single"] == results["j_fix"]["loss"]["single"]
    assert states == [p._version for p in net.parameters()]
    from .data import V17

    assert (
        len(partitions()) == 10
        and partitions()
        == read(V17 / "s79joint_ep00_base_single_phys_73/preflight.json")["partitions"]
    )
    assert read(DEST / "support18.json")["counts"] == {"valid": plan["edges"]}
    save(META, meta)
    save(
        DEST / "preflight.json",
        dict(
            version=18,
            updates=0,
            passed=True,
            origin=proof,
            arms=results,
            lambda_aux=weight,
            gradient_audit=meta["gradient_audit"],
            partitions=partitions(),
            metadata_sha=digest(META),
            signature=signature(),
            sampling_sha=digest(DEST / "sampling_plan.json"),
        ),
    )

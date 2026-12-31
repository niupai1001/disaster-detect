"""Deterministic 4000-step schedule and checkpoint I/O. No update at import."""

import torch, math, random, time, statistics as st, numpy as np
from pathlib import Path
from .data import sha, OUT, save, read, Inputs
from .model import Model, GraphAccel
from .batch import bundle, allrows, frozen, prefetch_batches
from .evaluation import export_encoder
from train_pd_here_stage77 import weights, schedule
from pd_here_stage73.diagnostics import erank

TOTAL = 4000
BS = 20
STEPS = 150


def preflight_path(input_mode="dual", backbone="swin_base", cross_f_weight=0.0):
    tag = f"{backbone}_{input_mode}"
    if float(cross_f_weight) > 0:
        tag += f"_cj{str(float(cross_f_weight)).replace('.', 'p')}"
    return OUT / f"preflight_{tag}.json"


def signature(
    input_mode="dual", execution="graph", backbone="swin_base", cross_f_weight=0.0
):
    base = Path(__file__).parent
    return dict(
        code={
            f.name: sha(f)
            for f in [
                *sorted(base.glob("*.py")),
                base.parent / "train_stage79_v2.py",
                base.parent / "gate79_v2.py",
            ]
        },
        stats=sha(OUT / "stats.json"),
        split=sha(OUT / "manifest.json"),
        steps=TOTAL,
        batch=BS,
        seed=73,
        input_mode=input_mode,
        backbone=backbone,
        cross_f_weight=float(cross_f_weight),
        execution=execution,
    )


def optim(net):
    entry = [*net.encoder.entry.parameters(), net.encoder.mask]
    backbone = [*net.encoder.layers.parameters(), *net.encoder.exits.parameters()]
    head = [
        *net.readout.parameters(),
        *net.response.parameters(),
        *net.recon.parameters(),
        *net.self_head.parameters(),
    ]
    if net.cross_latent is not None:
        head.extend(net.cross_latent.parameters())
    assert (
        len(set(map(id, entry + backbone + head)))
        == len(entry + backbone + head)
        == sum(1 for k, _ in net.named_parameters() if not k.startswith("teacher."))
    )
    groups = [
        dict(name=k, params=p, lr=lr, peak=lr, start=e)
        for k, p, lr, e in [
            ("backbone", backbone, 3e-5, 5),
            ("entry", entry, 6e-5, 1),
            ("heads", head, 2e-4, 0),
        ]
    ]
    return torch.optim.AdamW(groups, fused=True, weight_decay=0.04)


def schedule_at(opt, i):
    # P1A functions operate in virtual epochs of 250 steps, independent of new loader.
    schedule(opt, i, TOTAL)
    return weights(i, "f")


def checkpoint(
    path,
    net,
    opt,
    i,
    h,
    input_mode="dual",
    execution="graph",
    backbone="swin_base",
    cross_f_weight=0.0,
):
    tmp = path.with_suffix(".tmp")
    torch.save(
        dict(
            net=net.state_dict(),
            opt=opt.state_dict(),
            signature=signature(input_mode, execution, backbone, cross_f_weight),
            step=i,
            history=h,
            cpu=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state(),
            random=random.getstate(),
        ),
        tmp,
    )
    tmp.replace(path)


def restore(
    path,
    net,
    opt,
    input_mode="dual",
    execution="graph",
    backbone="swin_base",
    cross_f_weight=0.0,
):
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    assert ck["signature"] == signature(input_mode, execution, backbone, cross_f_weight)
    net.load_state_dict(ck["net"], strict=True)
    opt.load_state_dict(ck["opt"])
    for g in opt.param_groups:
        for p in g["params"]:
            p.requires_grad_(g.get("active", True))
    torch.set_rng_state(ck["cpu"])
    torch.cuda.set_rng_state(ck["cuda"])
    random.setstate(ck["random"])
    return ck["step"], ck["history"]


def fixed(d, stats):
    ids = [i for s in d.m["train"] for i in d.m["by"][s] if i.startswith("anc_s2:")][
        :16
    ]
    assert len(ids) == 16
    return bundle(d, [(i, []) for i in ids], stats, None, cross=False)


@torch.no_grad()
def diagnose(enc, b):
    was = enc.training
    enc.eval()
    levels = enc(b, True)[0]
    enc.train(was)
    result = {}
    for lv in (2, 3):
        x = levels[lv]
        z = torch.nn.functional.normalize(x, dim=-1).mean(1)
        gram = z @ z.T
        result[f"C{lv}_cos"] = float(
            (gram.sum() - gram.trace()) / (len(z) * (len(z) - 1))
        )
        result[f"C{lv}_rank"] = float(erank(x.flatten(0, 1)))
    return result


def run(
    name,
    resume=False,
    input_mode="dual",
    execution="graph",
    backbone="swin_base",
    cross_f_weight=0.0,
    workers=4,
):
    # Explicitly called only by the training CLI, never by Gate 0.
    assert torch.cuda.device_count() == 1
    cross_f_weight = float(cross_f_weight)
    gate = read(preflight_path(input_mode, backbone, cross_f_weight))
    sig = signature(input_mode, execution, backbone, cross_f_weight)
    gpu_name = torch.cuda.get_device_name(0)
    gpu_uuid = str(torch.cuda.get_device_properties(0).uuid)
    assert (
        gate["passed"]
        and gate["signature"] == sig
        and gate.get("gpu_name") == gpu_name
    ), (gate.get("passed"), gate.get("gpu_name"), gpu_name)
    assert name.startswith("s79v2_") and Path(name).name == name
    folder = OUT / name
    folder.mkdir(exist_ok=resume)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(73)
    random.seed(73)
    d = Inputs()
    stats, bad = frozen()
    net = (
        Model(
            True,
            input_mode=input_mode,
            backbone=backbone,
            cross_f_weight=cross_f_weight,
        )
        .cuda()
        .train()
    )
    opt = optim(net)
    panel = fixed(d, stats)
    path = folder / "resume.pt"
    i, history = (
        restore(path, net, opt, input_mode, execution, backbone, cross_f_weight)
        if resume
        else (0, [])
    )
    if not resume:
        save(
            folder / "config.json",
            dict(**sig, gpu=gpu_uuid, gpu_name=gpu_name, workers=workers),
        )
        export_encoder(net.teacher, folder / "ema_ep00.pt", stats)
    accel = GraphAccel(net) if execution == "graph" else None
    cross_fn = lambda s: weights(s, "f")[1] > 0
    cross_latent_fn = (
        (lambda s: weights(s, "f")[1] > 0) if cross_f_weight > 0 else None
    )
    while i < TOTAL:
        epoch = i // STEPS
        rows = list(allrows(d, bad, epoch))
        assert len(rows) == 3000
        start_j = i % STEPS
        remaining = min(STEPS - start_j, TOTAL - i)
        step_list = [(i + k, start_j + k) for k in range(remaining)]
        torch.cuda.reset_peak_memory_stats()
        ep_t0 = time.perf_counter()
        step_ms = []
        t_prev = ep_t0
        for step_seed, b in prefetch_batches(
            d,
            rows,
            stats,
            step_list,
            bs=BS,
            cross_fn=cross_fn,
            cross_latent_fn=cross_latent_fn,
            workers=workers,
            device="cuda",
        ):
            assert step_seed == i
            sf, cf = schedule_at(opt, i)
            opt.zero_grad(set_to_none=True)
            loss = net(b, sf, cf, accel=accel)
            loss["total"].backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            with torch.no_grad():
                m = 0.996 + 0.002 * (1 - math.cos(math.pi * i / (TOTAL - 1)))
                torch._foreach_lerp_(
                    list(net.teacher.parameters()),
                    list(net.encoder.parameters()),
                    1 - m,
                )
            i += 1
            now = time.perf_counter()
            step_ms.append((now - t_prev) * 1000.0)
            t_prev = now
            history.append(
                dict(
                    step=i,
                    epoch=epoch + 1,
                    **{k: float(v.detach()) for k, v in loss.items()},
                )
            )
            del loss, b
            if i % 25 == 0:
                save(
                    folder / "progress.json",
                    dict(
                        **history[-1],
                        run_name=name,
                        gpu_uuid=gpu_uuid,
                        step_median_ms=st.median(step_ms[-25:]),
                    ),
                )
        torch.cuda.synchronize()
        ep_sec = time.perf_counter() - ep_t0
        peak_gib = torch.cuda.max_memory_allocated() / 2**30
        diag_online = diagnose(net.encoder, panel)
        diag_ema = diagnose(net.teacher, panel)
        history[-1].update(
            online=diag_online,
            ema=diag_ema,
            epoch_seconds=ep_sec,
            step_median_ms=st.median(step_ms),
            step_mean_ms=st.mean(step_ms),
            peak_alloc_gib=peak_gib,
        )
        checkpoint(
            path,
            net,
            opt,
            i,
            history,
            input_mode,
            execution,
            backbone,
            cross_f_weight,
        )
        save(folder / "history.json", history)
        save(
            folder / "status.json",
            dict(
                step=i,
                epoch=epoch + 1,
                total_steps=TOTAL,
                input_mode=input_mode,
                backbone=backbone,
                cross_f_weight=cross_f_weight,
                execution=execution,
                gpu=gpu_uuid,
                epoch_seconds=ep_sec,
                step_median_ms=st.median(step_ms),
                peak_alloc_gib=peak_gib,
                status="DONE" if i == TOTAL else "RUNNING",
            ),
        )
        last = history[-1]
        print(
            f"[ep {epoch + 1:02d} step {i:4d}/{TOTAL}] "
            f"tot={last['total']:.4f} fine={last['fine']:.4f} "
            f"sf={last.get('self_f', 0.0):.4f} bg={last.get('bg', 0.0):.4f} "
            f"loc={last.get('loc', 0.0):.4f} cf={last.get('cross_f', 0.0):.4f} "
            f"med={last['step_median_ms']:.1f}ms ep_sec={ep_sec:.1f} "
            f"vram={peak_gib:.2f}GiB C2={diag_ema['C2_cos']:.3f}/{diag_ema['C2_rank']:.1f} "
            f"C3={diag_ema['C3_cos']:.3f}/{diag_ema['C3_rank']:.1f}",
            flush=True,
        )
    for label, enc in [("ema", net.teacher), ("online", net.encoder)]:
        export_encoder(enc, folder / (label + "_last.pt"), stats, i)

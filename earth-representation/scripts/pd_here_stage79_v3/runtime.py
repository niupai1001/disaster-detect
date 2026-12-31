import torch, math, random, time
from pathlib import Path
from .data import *
from .batch import frozen, allrows, prefetch_batches, bundle
from .model import Model, GraphAccel
from .census import lock
from .health import diagnose, criteria
from .evaluation import export_encoder
from .geometry import stratum
from collections import Counter

BS = 20


def signature():
    base = Path(__file__).parent
    return dict(
        lock=lock(),
        stats_v3=sha(DEST / "stats_v3.json"),
        census=sha(DEST / "census.json"),
        code={
            p.name: sha(p)
            for p in [
                *base.glob("*.py"),
                *base.parent.glob("*stage79_v3.py"),
                base.parent / "gate79_v3.py",
            ]
        },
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
            ("backbone", backbone, 1e-5, 1250),
            ("entry", entry, 2e-4, 0),
            ("heads", head, 2e-4, 0),
        ]
    ]
    return torch.optim.AdamW(groups, fused=True, weight_decay=0.04)


def fixed(d, stats):
    ids = [i for s in d.m["train"] for i in d.m["by"][s] if i.startswith("anc_s2:")][
        :16
    ]
    assert len(ids) == 16
    return bundle(d, [(i, []) for i in ids], stats, None, cross=False)


def weights(i, mode):
    z = 0.5 * min(1, max(0, (i - 1250) / 499))
    p = 0.0 if mode == "u" else 0.5 * min(1, max(0, (i - 1750) / 999))
    return z, p


def schedule(opt, i, total):
    for g in opt.param_groups:
        j = i - g["start"]
        if g.get("active") != (j >= 0):
            for p in g["params"]:
                p.requires_grad_(j >= 0)
            g["active"] = j >= 0
        if g["name"] == "backbone" and j < 500:
            g["lr"] = g["peak"] * max(0, j) / 499
        else:
            start = 1749 if g["name"] == "backbone" else 0
            g["lr"] = (
                g["peak"]
                * (1 + math.cos(math.pi * (i - start) / max(1, total - 1 - start)))
                / 2
            )


def gradients(net, m):
    a = m["fine"] + 0.5 * m["deep"] + 0.5 * m["self_f"]
    b = m["bg"] + m["loc"] + 0.5 * m.get("cross_f", 0)
    out = {}
    for name, mod in [("entry", net.encoder.entry), ("backbone", net.encoder.layers)]:
        ps = list(mod.parameters())
        x, y = [
            torch.autograd.grad(z, ps, retain_graph=True, allow_unused=True)
            for z in (a, b)
        ]
        u, v = [
            sum(g.float().square().sum() for g in gs if g is not None).sqrt()
            for gs in (x, y)
        ]
        dot = sum(
            (g * h).sum() for g, h in zip(x, y) if g is not None and h is not None
        )
        out[name] = [float(u), float(v), float(dot / (u * v).clamp_min(1e-20))]
    return out


def checkpoint(path, net, opt, i, args, history):
    tmp = path.with_suffix(".tmp")
    torch.save(
        dict(
            signature=signature(),
            step=i,
            config=args,
            history=history,
            net=net.state_dict(),
            opt=opt.state_dict(),
            cpu=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state(),
            random=random.getstate(),
        ),
        tmp,
    )
    tmp.replace(path)


def restore(path, net, opt, args, prefix):
    ck = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    assert ck["signature"] == signature()
    old = ck["config"]
    for k in ("desc_mode", "total_steps", "seed", "execution"):
        assert old[k] == args[k]
    if prefix:
        assert ck["step"] == 1250 and ck["history"][-1]["teacher_synced"]
    else:
        assert old == args
    net.load_state_dict(ck["net"])
    opt.load_state_dict(ck["opt"])
    for g in opt.param_groups:
        for p in g["params"]:
            p.requires_grad_(g["active"])
    torch.set_rng_state(ck["cpu"])
    torch.cuda.set_rng_state(ck["cuda"])
    random.setstate(ck["random"])
    return ck["step"], ck["history"]


def coverage(d, b):
    t = b.cross
    out = Counter()
    if t is None and getattr(b, "latent", None) is None:
        return {}
    for a, y in b.matched:
        out[stratum(d.obs[a], d.obs[y])] += 1
    for a, y in getattr(getattr(b, "latent", None), "keys", []):
        out["latent_" + stratum(d.obs[a], d.obs[y])] += 1
    out["sources"] = len({a for a, y in b.matched}) / len(b.ids)
    out["value_cells"] = len(t.y) if t else 0
    out["matched_rate"] = len(b.matched) / max(1, len(b.loaded))
    if getattr(b, "latent", None) is not None:
        for l, row in enumerate(b.latent.maps, 2):
            out[f"C{l}_cells"] = len(row[-1])
            out[f"C{l}_rate"] = len(set(row[-1].tolist())) / max(1, len(b.loaded))
    return dict(out)


def run(name, stop_at, init_prefix, resume, **args):
    gate = read(DEST / "preflight.json")
    assert gate["passed"] and gate["signature"] == signature()
    assert (
        Path(name).name == name
        and name.startswith("s79v3_")
        and not (resume and init_prefix)
    )
    folder = DEST / name
    folder.mkdir(exist_ok=resume)
    total = args["total_steps"]
    end = stop_at or total
    mode = args["pair_mode"]
    assert 0 < end <= total and total > 1250
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args["seed"])
    random.seed(args["seed"])
    d = Inputs()
    d.exclude = args["exclude_same_sat_landsat"]
    stats, bad = frozen()
    net = Model(True, args["desc_mode"]).cuda().train()
    opt = optim(net)
    schedule(opt, 0, total)
    panel = fixed(d, stats)
    path = folder / "resume.pt"
    i, h = (
        restore(init_prefix or path, net, opt, args, bool(init_prefix))
        if (resume or init_prefix)
        else (0, [])
    )
    accel = GraphAccel(net) if args["execution"] == "graph" else None

    def snap():
        export_encoder(net.teacher, folder / f"ema_{i}.pt", stats, i)
        checkpoint(folder / f"step_{i}.pt", net, opt, i, args, h)

    def track():
        return dict(
            step=i,
            online=diagnose(net.encoder, panel),
            ema=diagnose(net.teacher, panel),
        )

    def fail(reason):
        checkpoint(folder / "blocked.pt", net, opt, i, args, h)
        save(folder / "history.json", h)
        save(folder / "status.json", dict(step=i, total=total, blocked=reason))
        raise RuntimeError(reason)

    if not resume:
        save(folder / "start_geometry.json", track())
        snap()
    while i < end:
        ep = i // 150
        rows = list(allrows(d, bad, ep))
        tasks = [(j, j % 150) for j in range(i, min(end, (ep + 1) * 150))]
        for j, b in prefetch_batches(
            d,
            rows,
            stats,
            tasks,
            cross_fn=lambda j: weights(j, mode)[1] > 0,
            cross_latent_fn=lambda j: mode == "j_cj",
        ):
            assert i == j
            schedule(opt, i, total)
            sf, cf = weights(i, mode)
            opt.zero_grad(set_to_none=True)
            m = net(b, sf, cf, None if cf and i % 250 == 1 else accel)
            diag = gradients(net, m) if "bg" in m and i % 250 == 1 else {}
            m["total"].backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(
                    list(net.teacher.parameters()),
                    list(net.encoder.parameters()),
                    0.004 - 0.002 * (1 - math.cos(math.pi * i / (total - 1))),
                )
            i += 1
            h.append(
                dict(
                    step=i,
                    coverage=coverage(d, b),
                    grad=diag,
                    **{k: float(z.detach()) for k, z in m.items()},
                )
            )
            del m
            if i % 150 == 0 or i in (100, 250, 1250, 4000, 8000, 14000, end):
                h[-1].update(track())
                if i == 1250:
                    z = h[-1]["online"]
                    if not (
                        z["C2_rank"] >= 10
                        and z["C3_rank"] >= 6
                        and z["C2_cos"] < 0.97
                        and z["C3_cos"] < 0.97
                    ):
                        fail("Unhealthy online prefix before teacher sync")
                    h[-1]["ema_before_sync"] = h[-1]["ema"]
                    net.teacher.load_state_dict(net.encoder.state_dict(), strict=True)
                    h[-1]["ema"] = diagnose(net.teacher, panel)
                    h[-1]["teacher_synced"] = True
                if i % 150 == 0 and i - 300 > 1250:
                    last = [h[i - 1 - j]["online"] for j in (0, 150, 300)]
                    if all(z["C2_rank"] < 10 and z["C3_rank"] < 6 for z in last):
                        fail("Online rank collapse for three consecutive epochs")
            if i in (1250, 4000, 8000, 14000, total):
                snap()
            if i % 750 == 0 or i in (1250, 4000, 8000, 14000, end):
                checkpoint(path, net, opt, i, args, h)
        save(folder / "history.json", h)
        save(folder / "status.json", dict(step=i, total=total))
        print(i, h[-1], flush=True)
    export_encoder(net.teacher, folder / "ema_last.pt", stats, i)

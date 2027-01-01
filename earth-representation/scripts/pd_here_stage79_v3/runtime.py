import math
import random
from collections import Counter
from pathlib import Path

import torch

from .batch import frozen, prefetch_batches
from .census import lock
from .data import DEST, Inputs, read, save, sha
from .evaluation import export_encoder, contract
from .geometry import stratum, lineage
from .health import diagnose
from .model import GraphAccel, Model

from .sampling import Streams

BS = 20


def panel_hash(payload):
    import hashlib
    from .data import OUT

    m = read(OUT / "manifest.json")
    bad = set(read(DEST / "availability.json")["empty"])
    ids = []
    for s in m["train"]:
        for i in m["by"][s]:
            if (
                i not in bad
                and m["obs"][i]["payload"] == payload
                and (payload != "S2_MSI" or i.startswith("anc_s2:"))
            ):
                ids.append(i)
                break
        if len(ids) == 16:
            break
    return hashlib.sha256(repr(ids).encode()).hexdigest()


def signature(arch="base", entry_mode="single"):
    base = Path(__file__).parent
    return {
        "lock": lock(),
        "availability": sha(DEST / "availability.json"),
        "format": 18,
        "index": sha(DEST / "index.json"),
        "arch": arch,
        "entry_mode": entry_mode,
        "contract": contract(arch, entry_mode),
        "fixed_panels": {p: panel_hash(p) for p in ("S2_MSI", "S1_SAR", "L8_TIRS")},
        "budget": [BS, 10, 12000, 250, 14000, 16000, 4e-5, 1e-4, 3.0],
        "legacy": legacy_hashes(),
        "census": sha(DEST / "census.json"),
        "code": {
            str(p.relative_to(base.parent)): sha(p)
            for p in [
                *base.glob("*.py"),
                *base.parent.glob("*stage79_v3.py"),
                base.parent / "gate79_v3.py",
                base.parent / "joint18.py",
                base.parent / "eval_eo_scorecard.py",
                *sorted((base.parent / "eo_scorecard").glob("*.py")),
                base.parent / "pd_here_stage76/model.py",
                base.parent / "pd_here_stage76/objective.py",
                base.parent / "pd_here_stage76/data_eo30k.py",
                base.parent / "pd_here_stage68/data.py",
                base.parent / "pd_here_stage73c.py",
                base.parent / "pd_here_stage73/diagnostics.py",
                base.parent / "pd_here_stage73/batch.py",
                base.parent / "pd_here_stage72/batch.py",
                base.parent / "pd_here_stage65/panel.py",
                base.parent / "pd_here_vnext/data.py",
                base.parent / "pd_here/data.py",
                base.parent / "pd_here_vnext/schedule.py",
                *base.parent.glob("eval_pd_here_stage[67][84].py"),
                *base.parent.glob("evaluate_retrieval_300.py"),
                base.parent / "eo73_batched/support.py",
            ]
        },
    }


def optim(net):
    entry = [
        *net.encoder.entry.parameters(),
        net.encoder.mask,
        *net.encoder.shallow_mod.parameters(),
    ]
    wide = net.encoder.arch == "scratch_wide"
    backbone_shallow = [
        *net.encoder.layers[0].parameters(),
        *net.encoder.layers[1].parameters(),
        *net.encoder.exits[0].parameters(),
        *net.encoder.exits[1].parameters(),
    ]
    backbone_deep = [
        *net.encoder.layers[2].parameters(),
        *net.encoder.layers[3].parameters(),
        *net.encoder.exits[2].parameters(),
        *net.encoder.exits[3].parameters(),
    ]
    head = [
        *net.readout.parameters(),
        *net.response.parameters(),
        *net.recon.parameters(),
        *net.self_head.parameters(),
    ]
    if net.cross_latent is not None:
        head.extend(net.cross_latent.parameters())
    all_params = entry + backbone_shallow + backbone_deep + head
    assert (
        len(set(map(id, all_params)))
        == len(all_params)
        == sum(1 for k, _ in net.named_parameters() if not k.startswith("teacher."))
    )
    groups = [
        {
            "wide": wide,
            "name": k,
            "params": p,
            "lr": lr,
            "peak": lr,
            "start": e,
            "warm": w,
        }
        for k, p, lr, e, w in [
            ("backbone_shallow", backbone_shallow, 4e-5, 500, 500),
            ("backbone_deep", backbone_deep, 4e-5, 500, 500),
            ("entry", entry, 1e-4, 250, 250),
            ("heads", head, 1e-4, 0, 250),
        ]
    ]
    return torch.optim.AdamW(groups, fused=True, weight_decay=0.04)


def legacy_hashes():
    from importlib.util import find_spec

    return {
        k: sha(Path(find_spec(k).origin))
        for k in (
            "eval_pd_here_stage68",
            "eval_pd_here_stage74",
            "evaluate_retrieval_300",
        )
        if find_spec(k)
    }


def fixed(d, stats, bad):
    from .health import panel

    return panel(d, stats, bad, "S2_MSI")


def unhealthy(z, base, lv, wide=False):
    key = f"C{lv}_rank"
    cos = z.get(f"C{lv}_cos", 0)
    if not math.isfinite(z[key]) or not math.isfinite(cos):
        raise FloatingPointError(key)
    if wide:
        return z[key] < 2.0
    # Objective absolute effective-rank floor (avoids penalizing high-initial-rank entries).
    return z[key] < (10.0 if lv == 2 else 6.0)


def degraded(z, base, lv):
    # True substantive collapse under extreme cosine: near-zero spatial/scene variation.
    if z.get(f"C{lv}_cos", 0) < 0.995:
        return False
    within = z.get(f"C{lv}_within_rank", 1e9)
    between = z.get(f"C{lv}_between_rank", 1e9)
    return within < 5.0 or between < 1.5


def warnings_for(z):
    return [f"C{lv}" for lv in (2, 3) if z.get(f"C{lv}_cos", 0) >= 0.97]


def collapse_reason(history, base, wide=False):
    if len(history) < 3:
        return None
    recent = history[-3:]
    for lv in (2, 3):
        if all(unhealthy(z, base, lv, wide) for z in recent):
            return "Individual layer collapse"
        if all(degraded(z, base, lv) for z in recent):
            return "Substantive collapse under high cosine"
    return None


def collapsed(history, base, wide=False):
    return collapse_reason(history, base, wide) is not None


def finite_record(x):
    if isinstance(x, dict):
        return all(finite_record(y) for y in x.values())
    if isinstance(x, (tuple, list)):
        return all(finite_record(y) for y in x)
    return not isinstance(x, float) or math.isfinite(x)


@torch.no_grad()
def finite_parameters(net):
    norms = torch._foreach_norm(list(net.parameters()), float("inf"))
    return bool(torch.isfinite(torch.stack(norms)).all())


def weights(i, mode):
    z = 0.5 * min(1, max(0, (i - 500) / 499))
    p = 0.0 if mode == "u" else 0.5 * min(1, max(0, (i - 1000) / 999))
    return z, p


def decay_length(total, steps=None):
    if steps is None:
        steps = 2000 if total >= 4000 else max(1, total // 7)
    if not 1 <= steps <= total:
        raise ValueError("invalid decay length")
    return steps


def schedule(opt, i, total, decay_steps=None):
    decay = decay_length(total, decay_steps)
    for g in opt.param_groups:
        j = i - g["start"]
        if g.get("active") != (j >= 0):
            for p in g["params"]:
                p.requires_grad_(j >= 0)
            g["active"] = j >= 0
        warm = g["warm"]
        if j < 0:
            g["lr"] = 0.0
        elif i >= total - decay:
            g["lr"] = g["peak"] * (total - 1 - i) / max(1, decay - 1)
        else:
            g["lr"] = g["peak"] * min(1, j / max(1, warm - 1))


def gradients(net, m, self_weight=0.5):
    a = m["fine"] + 0.5 * m["deep"] + 0.1 * m["band_local"] + self_weight * m["self_f"]
    b = 0.5 * m["cross_y"] + 0.5 * m.get("cross_f", 0)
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


def controller():
    return dict(
        lambda_s=0.5,
        lambda_c=0.5,
        m_s=None,
        m_c=None,
        counts=dict(s=0, c=0),
        last_step=-1,
    )


def layer_norms(net, loss):
    groups = [list(net.encoder.layers[k].blocks[-1].parameters()) for k in (2, 3)]
    grads = torch.autograd.grad(
        loss, groups[0] + groups[1], retain_graph=True, allow_unused=True
    )
    return [
        math.sqrt(sum(float(x.float().square().sum()) for x in gs if x is not None))
        for gs in (grads[: len(groups[0])], grads[len(groups[0]) :])
    ]


def adjust(state, key, step, base, aux, effective, decaying=False):
    if decaying or effective <= 0 or min(*base, *aux) <= 1e-8:
        return None
    if not all(math.isfinite(x) for x in [*base, *aux]):
        raise FloatingPointError("gradient controller")
    rho, cap = {"s": (0.25, 0.50), "c": (0.15, 0.35)}[key]
    ratios = [effective * a / b for a, b in zip(aux, base)]
    r = sum(math.log(x + 1e-8) for x in ratios) / 2
    old = state["m_" + key]
    m = r if old is None else 0.8 * old + 0.2 * r
    state["m_" + key] = m
    lam = state["lambda_" + key]
    factor = (
        cap / max(ratios)
        if max(ratios) > cap
        else math.exp(
            max(math.log(0.8), min(math.log(1.25), 0.2 * (math.log(rho) - m)))
        )
    )
    new = max(0.05, min(3.0, lam * factor))
    state["lambda_" + key] = new
    state["counts"][key] += 1
    state["last_step"] = step
    return dict(
        base=base,
        aux=aux,
        effective=effective,
        ratios=ratios,
        ema=m,
        previous=lam,
        next_weight=new,
    )


def control_ready(i, ws, wc, decay_start):
    return i < decay_start and ((i >= 999 and ws > 0) or (i >= 1999 and wc > 0))


def measure(net, m, state, i, ws, wc, decay_start=math.inf):
    if not control_ready(i, ws, wc, decay_start):
        return {}
    base = layer_norms(
        net,
        m["fine"] + 0.5 * m["deep"] + 0.1 * m["band_local"] + 0.5 * m.get("cross_y", 0),
    )
    return {
        key: adjust(state, key, i, base, layer_norms(net, m[name]), w)
        for name, key, w in [("self_f", "s", ws), ("cross_f", "c", wc)]
        if w and name in m and i >= (999 if key == "s" else 1999)
    }


def checkpoint(path, net, opt, i, args, history):
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "version": 18,
            "signature": signature(args["arch"], args["entry_mode"]),
            "step": i,
            "config": args,
            "history": history,
            "monitor": net.monitor,
            "net": net.state_dict(),
            "opt": opt.state_dict(),
            "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(),
            "random": random.getstate(),
        },
        tmp,
    )
    tmp.replace(path)


def restore(path, net, opt, args, prefix, fork=False):
    ck = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    assert ck.get("version") == 18 and ck["signature"] == signature(
        args["arch"], args["entry_mode"]
    )
    old = ck["config"]
    for k in ("arch", "entry_mode", "desc_mode", "seed", "execution"):
        assert old[k] == args[k]
    if fork:
        assert ck["step"] == args["total_steps"] - args["decay_steps"]
        assert (
            dict(old, total_steps=args["total_steps"], decay_steps=args["decay_steps"])
            == args
        )
    elif prefix:
        assert (
            old["total_steps"] == args["total_steps"]
            and old["decay_steps"] == args["decay_steps"]
        )
        assert ck["step"] == 500 and ck["history"][-1]["teacher_synced"]
    else:
        assert old == args
    assert (
        ck["monitor"]["hash"] == net.monitor["hash"]
        and ck["monitor"]["mode"] == args["desc_mode"]
    )
    net.monitor = ck["monitor"]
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
    for a, y in b.loaded:
        out["sampled/" + lineage(d.obs[a], d.obs[y])] += 1
    for a, y in b.matched:
        out["value/" + lineage(d.obs[a], d.obs[y])] += 1
        out[stratum(d.obs[a], d.obs[y])] += 1
        out["direction/" + d.obs[a]["payload"] + "->" + d.obs[y]["payload"]] += 1
    for a, y in getattr(getattr(b, "latent", None), "keys", []):
        out["latent/" + lineage(d.obs[a], d.obs[y])] += 1
        out["latent_" + stratum(d.obs[a], d.obs[y])] += 1
    out["sources"] = len({a for a, y in b.matched}) / len(b.ids)
    out["value_cells"] = len(t.y) if t else 0
    out["matched_rate"] = len(b.matched) / max(1, len(b.loaded))
    if getattr(b, "latent", None) is not None:
        for l, row in enumerate(b.latent.maps, 2):
            out[f"C{l}_cells"] = len(row[-1])
            out[f"C{l}_rate"] = len(set(row[-1].tolist())) / max(1, len(b.loaded))
    return dict(out)


# Engineering guard against catastrophic collapse, fixed before measuring the new model.
# Reference: archived s79v2_swin_ep00_scorecard.md validation means (%).
REFERENCE_VAL = {
    "sen1floods11_s1": 51.32,
    "chesapeake_naip": 58.31,
    "sen1floods11_s2": 50.58,
    "mados": 50.62,
    "hls": 55.41,
}
PROBE_SEEDS = [73, 173, 273]


def gate_dir(mode, seed, arch="base", entry_mode="single"):
    contract(arch, entry_mode)
    if mode not in ("phys", "id") or not isinstance(seed, int):
        raise ValueError("Invalid gate configuration")
    return DEST / f"s79joint_ep00_{arch}_{entry_mode}_{mode}_{seed}"


def validate_card(folder):
    path = folder / "ema_0.pt"
    card = read(folder / "scorecard.json")
    if not (
        card.get("name") == folder.name
        and card.get("adapter") == "stage79_v3"
        and card.get("split") == "val"
        and card.get("sha256") == sha(path)
        and card.get("epochs") == 40
        and card.get("seeds") == PROBE_SEEDS
    ):
        raise ValueError("Step-zero Scorecard does not match this export or protocol")
    vals = {}
    for task, ref in REFERENCE_VAL.items():
        row = card["tasks"].get(task, {})
        val = row.get("val_mean")
        if (
            not {
                "channels",
                "samples",
                "rates",
                "merged_rate",
                "sample_counts",
                "sample_rates",
                "merged",
                "mixed",
            }
            <= row.get("registration", {}).keys()
            or not row["registration"]["samples"]
            or row.get("status") != "OK"
            or row.get("seeds") != PROBE_SEEDS
            or len(row.get("val_scores", ())) != len(PROBE_SEEDS)
            or not all(math.isfinite(x) and 0 <= x <= 100 for x in row["val_scores"])
            or not isinstance(val, (int, float))
            or abs(sum(row["val_scores"]) / len(PROBE_SEEDS) - val) > 0.0001
            or not 0 <= val <= 100
        ):
            raise ValueError(
                f"Step-zero validation failed for {task}: {val} (floor {0.8 * ref:.3f})"
            )
        vals[task] = val
    return vals


def partitions():
    from .data import V17

    base = V17 if DEST.name == "stage79_joint_v18" else DEST
    return {p.name: sha(p) for p in sorted((base / "partitions").glob("*.json"))}


def require_gate(mode, seed, arch="base", entry_mode="single"):
    if not __debug__:
        raise RuntimeError("Run without -O to enforce dataset and geometry checks")
    folder = gate_dir(mode, seed, arch, entry_mode)
    result = folder / "preflight.json"
    if not result.is_file():
        raise RuntimeError(f"Run gate79_v3.py --desc-mode {mode} --seed {seed} first")
    gate = read(result)
    if not (
        gate.get("version") == 18
        and gate.get("passed") is True
        and gate.get("updates") == 0
        and gate["descriptor"] == mode
        and gate["seed"] == seed
        and gate.get("arch") == arch
        and gate.get("entry_mode") == entry_mode
        and gate["signature"] == signature(arch, entry_mode)
        and gate["export_sha"] == sha(folder / "ema_0.pt")
        and gate["card_sha"] == sha(folder / "scorecard.json")
        and gate["partitions"] == partitions()
        and gate["validation_integrity"] == validate_card(folder)
    ):
        raise RuntimeError("Failed, stale or incomplete step-zero gate")
    return folder


def fork_v17_from(path, net, opt):
    from .calibration import pinned, ORIGIN

    if path.resolve() != ORIGIN.resolve():
        raise ValueError("Only the U 12K checkpoint is approved")
    ck = pinned(path)
    config = ck["config"]
    assert all(
        config[k] == v
        for k, v in dict(
            arch="base", entry_mode="single", desc_mode="phys", pair_mode="u", seed=73
        ).items()
    )
    net.load_state_dict(ck["net"], strict=True)
    opt.load_state_dict(ck["opt"])
    for group in opt.param_groups:
        assert group["active"]
        for p in group["params"]:
            p.requires_grad_(True)
    net.monitor = ck["monitor"]
    assert net.monitor["controller"]["lambda_s"] == 3.0
    torch.set_rng_state(ck["cpu"])
    torch.cuda.set_rng_state(ck["cuda"])
    random.setstate(ck["random"])
    return ck["step"], ck["history"]


def readout18():
    from .calibration import CAL, META, digest
    from .model import FrozenReadout

    meta = read(META)
    assert digest(CAL) == meta["calibration_sha"] and meta["version"] == 18
    state = torch.load(CAL, map_location="cpu", weights_only=True)
    assert state["site_fold"] == meta["site_fold"]
    return FrozenReadout(state).cuda(), meta


def diagnostic18(net, m):
    single = layer_norms(net, m["single"] - 3 * m["self_f"])
    return {
        k: [a / max(b, 1e-12) for a, b in zip(layer_norms(net, x), single)]
        for k, x in [("self_ratio", 3 * m["self_f"]), ("aux_raw_ratio", m["aux"])]
    }


def run(name, fork_v17_from_path, resume=False, stop_at=16000, **args):
    from .model import forward18
    from .sampling import SiteStreams
    from .calibration import META, digest

    if not __debug__:
        raise RuntimeError("Assertions required")
    gate = read(DEST / "preflight.json")
    assert gate["version"] == 18 and gate["updates"] == 0 and gate["passed"] is True
    assert gate["signature"] == signature() and gate["metadata_sha"] == digest(META)
    assert gate["partitions"] == partitions() and len(partitions()) == 10
    assert Path(name).name == name and name.startswith("s79joint_v18_")
    assert bool(resume) != bool(fork_v17_from_path)
    assert args["pair_mode"] in ("j_fix", "u_eq")
    total, decay, end = 16000, 2000, stop_at
    args.update(
        arch="base",
        entry_mode="single",
        desc_mode="phys",
        seed=73,
        execution="graph",
        total_steps=total,
        decay_steps=decay,
        metadata_sha=gate["metadata_sha"],
    )
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(73)
    random.seed(73)
    d = Inputs()
    stats, bad = frozen()
    panel = fixed(d, stats, bad)
    net = Model(False).cuda().train()
    opt = optim(net)
    ref, meta = readout18()
    streams = SiteStreams(
        d, read(DEST / "availability.json")["grid"], meta["site_fold"]
    )
    folder = DEST / name
    folder.mkdir(exist_ok=resume)
    path = folder / "resume.pt"
    net.monitor = dict(hash=panel.panel_hash)
    i, h = (
        restore(path, net, opt, args, False)
        if resume
        else fork_v17_from(fork_v17_from_path, net, opt)
    )
    assert i >= 12000 and i < end <= total and net.monitor["hash"] == panel.panel_hash
    if not resume:
        net.monitor["exposure"] = {}
    accel = GraphAccel(net, pair_size=10)
    mode = args["pair_mode"]

    def snap():
        export_encoder(net.teacher, folder / f"ema_{i}.pt", stats, i)
        checkpoint(folder / f"step_{i}.pt", net, opt, i, args, h)

    def extra_panels():
        from .health import panel as make_panel

        return {
            p: diagnose(net.teacher, make_panel(d, stats, bad, p))
            for p in ("S1_SAR", "L8_TIRS")
        }

    def track():
        return {
            "step": i,
            "online": diagnose(net.encoder, panel),
            "ema": diagnose(net.teacher, panel),
        }

    def fail(reason):
        checkpoint(folder / "blocked.pt", net, opt, i, args, h)
        save(folder / "history.json", h)
        save(folder / "status.json", {"step": i, "total": total, "blocked": reason})
        raise RuntimeError(reason)

    if not resume:
        start = track()
        start["cos_warning"] = warnings_for(start["online"])
        if i == 0:
            start["ema_extra"] = extra_panels()
            if not finite_record(start) or not finite_parameters(net):
                fail("Nonfinite initialization")
            h.append(start)
            save(folder / "history.json", h)
        save(folder / "start_geometry.json", start)
        snap()
    span, rem = divmod(len(d.m["train"]), BS)
    if rem or not span:
        raise ValueError("Training sites must fill complete batches")
    counts = net.monitor["exposure"]
    while i < end:
        ep = i // span
        rows = streams.single(ep)
        tasks = [(j, j % span) for j in range(i, min(end, (ep + 1) * span))]
        pair_rows = {j: streams.pairs(j - 12000) for j, _ in tasks}
        for j, b in prefetch_batches(
            d,
            rows,
            stats,
            tasks,
            bs=BS,
            pair_rows=pair_rows,
            cross_fn=lambda j: True,
            cross_latent_fn=lambda j: False,
        ):
            assert i == j
            schedule(opt, i, total, decay)
            sample = i % 50 == 1
            opt.zero_grad(set_to_none=True)
            weight = meta["lambda_aux"] * min(1.0, (i - 11999) / 250)
            m = forward18(net, b, ref, mode, weight, None if sample else accel)
            diag = diagnostic18(net, m) if sample else {}
            for k in b.ids:
                counts[k] = counts.get(k, 0) + 1
            if (
                not finite_record(diag)
                or not torch.isfinite(
                    torch.stack([t.detach().float() for t in m.values()])
                ).all()
            ):
                fail("Nonfinite loss or gradient diagnostics")
            m["total"].backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(
                    list(net.teacher.parameters()),
                    list(net.encoder.parameters()),
                    0.004 - 0.0015 * (1 - math.cos(math.pi * i / (total - 1))),
                )
            if not finite_parameters(net):
                fail("Nonfinite parameters")
            i += 1
            h.append(
                dict(
                    step=i,
                    coverage=coverage(d, getattr(b, "paired", b)),
                    lambda_s=3.0,
                    lambda_aux=weight,
                    grad=diag,
                    **{k: float(z.detach()) for k, z in m.items()},
                )
            )
            del m
            if i % span == 0 or i in (
                100,
                250,
                500,
                2000,
                3000,
                4000,
                8000,
                12000,
                13000,
                14000,
                end,
            ):
                h[-1].update(track(), sampling=streams.audit(counts))
                if not finite_record(h[-1]):
                    fail("Nonfinite online or teacher diagnostics")
                warn = warnings_for(h[-1]["online"])
                h[-1]["cos_warning"] = warn
                if i % span == 0 and warn and not net.monitor.get("warning_step"):
                    net.monitor["warning_step"] = i
                    checkpoint(folder / f"warn_{i}.pt", net, opt, i, args, h)
                if i == 500:
                    h[-1]["prefix_cos_warning"] = warn
                    z = h[-1]["online"]
                    wide_mon = net.monitor.get("wide", False)
                    if not (
                        not unhealthy(z, net.monitor["base"], 2, wide_mon)
                        and not unhealthy(z, net.monitor["base"], 3, wide_mon)
                        and not any(
                            degraded(z, net.monitor["base"], lv) for lv in (2, 3)
                        )
                    ):
                        fail("Unhealthy online prefix before teacher sync")
                    h[-1]["ema_before_sync"] = h[-1]["ema"]
                    net.teacher.load_state_dict(net.encoder.state_dict(), strict=True)
                    h[-1]["ema"] = diagnose(net.teacher, panel)
                    h[-1]["teacher_synced"] = True
                if i in (500, 2000, 4000, 8000, end):
                    h[-1]["ema_extra"] = extra_panels()
                    if not all(
                        math.isfinite(q)
                        for z in h[-1]["ema_extra"].values()
                        for q in z.values()
                    ):
                        fail("Nonfinite auxiliary diagnostics")
                if not all(
                    math.isfinite(q)
                    for branch in ("online", "ema")
                    for q in h[-1][branch].values()
                ):
                    fail("Nonfinite diagnostics")
                if i % span == 0 and i - span >= 500:
                    net.monitor["epochs"].append(h[-1]["online"])
                    reason = collapse_reason(
                        net.monitor["epochs"],
                        net.monitor["base"],
                        net.monitor.get("wide", False),
                    )
                    if reason:
                        fail(reason)

            if i in (500, 2000, 3000, 4000, 8000, 12000, 13000, 14000, total):
                snap()
            if i % 750 == 0 or i in (
                500,
                2000,
                3000,
                4000,
                8000,
                12000,
                13000,
                14000,
                end,
            ):
                checkpoint(path, net, opt, i, args, h)
        save(folder / "history.json", h)
        save(
            folder / "status.json",
            {"step": i, "total": total, "sampling": streams.audit(counts)},
        )
        print(i, h[-1], flush=True)
    export_encoder(net.teacher, folder / "ema_last.pt", stats, i)

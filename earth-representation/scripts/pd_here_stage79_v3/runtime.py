import math
import random
from collections import Counter
from pathlib import Path

import torch

from .batch import allrows, bundle, frozen, prefetch_batches
from .census import lock
from .data import DEST, Inputs, read, save, sha
from .evaluation import export_encoder, contract
from .geometry import stratum, lineage
from .health import diagnose
from .model import GraphAccel, Model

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


def signature(arch="base", entry_mode="xband_integral"):
    base = Path(__file__).parent
    return {
        "lock": lock(),
        "availability": sha(DEST / "availability.json"),
        "format": 14,
        "index": sha(DEST / "index.json"),
        "arch": arch,
        "entry_mode": entry_mode,
        "contract": contract(arch, entry_mode),
        "fixed_panels": {p: panel_hash(p) for p in ("S2_MSI", "S1_SAR", "L8_TIRS")},
        "budget": [BS, 250, 500, 999, 1000, 1999, 1e-4, 3e-5, 2e-4],
        "legacy": legacy_hashes(),
        "census": sha(DEST / "census.json"),
        "code": {
            str(p.relative_to(base.parent)): sha(p)
            for p in [
                *base.glob("*.py"),
                *base.parent.glob("*stage79_v3.py"),
                base.parent / "gate79_v3.py",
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
            ("backbone_shallow", backbone_shallow, 1e-4, 250 if wide else 500, 500),
            (
                "backbone_deep",
                backbone_deep,
                1e-4 if wide else 3e-5,
                250 if wide else 500,
                500,
            ),
            ("entry", entry, 2e-4, 250, 250),
            ("heads", head, 2e-4, 0, 250),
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


def schedule(opt, i, total):
    for g in opt.param_groups:
        j = i - g["start"]
        if g.get("active") != (j >= 0):
            for p in g["params"]:
                p.requires_grad_(j >= 0)
            g["active"] = j >= 0
        warm = g["warm"]
        if j < 0:
            g["lr"] = 0.0
        elif j < warm:
            g["lr"] = g["peak"] * j / max(1, warm - 1)
        else:
            start = g["start"] + warm - 1
            g["lr"] = (
                g["peak"]
                * (1 + math.cos(math.pi * (i - start) / max(1, total - 1 - start)))
                / 2
            )


def gradients(net, m, self_weight=0.5):
    a = m["fine"] + 0.5 * m["deep"] + self_weight * m["self_f"]
    b = m["cross_y"] + 0.5 * m.get("cross_f", 0)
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


def calibrate_self_scale(net, d, stats, bad, step=500, n_batches=4, rho=0.5):
    """One-shot zero-update gradient-norm calibration on L2[-1] (Stage 73B principle)."""
    import statistics as st

    shared = list(net.encoder.layers[2].blocks[-1].parameters())
    saved_req = [p.requires_grad for p in net.parameters()]
    saved_ver = [p._version for p in net.parameters()]
    devices = [0] if next(net.parameters()).is_cuda else []
    ratios = []
    gp_list = []
    gj_list = []
    span = len(d.m["train"]) // BS
    try:
        for p in net.parameters():
            p.requires_grad_(False)
        for p in shared:
            p.requires_grad_(True)
        with torch.random.fork_rng(devices=devices):
            ep = step // span
            rows = list(allrows(d, bad, ep))
            for k in range(n_batches):
                j = step + k
                if j // span != ep:
                    ep = j // span
                    rows = list(allrows(d, bad, ep))
                slot = j % span
                b = bundle(
                    d,
                    rows[slot * BS : (slot + 1) * BS],
                    stats,
                    j,
                    device=next(net.parameters()).device,
                    cross=False,
                    cross_latent=False,
                )
                m = net(b, sf=1.0, cf=0.0, accel=None, self_scale=1.0)
                gp_t = torch.autograd.grad(
                    m["fine"] + 0.5 * m["deep"],
                    shared,
                    retain_graph=True,
                    allow_unused=True,
                )
                gj_t = torch.autograd.grad(
                    m["self_f"], shared, retain_graph=False, allow_unused=True
                )
                gp = sum(
                    g.float().square().sum() for g in gp_t if g is not None
                ).sqrt().item()
                gj = sum(
                    g.float().square().sum() for g in gj_t if g is not None
                ).sqrt().item()
                del m, b, gp_t, gj_t
                if gp > 1e-8 and gj > 1e-8 and math.isfinite(gp) and math.isfinite(gj):
                    gp_list.append(gp)
                    gj_list.append(gj)
                    ratios.append(rho * gp / gj)
    finally:
        for p, req in zip(net.parameters(), saved_req):
            p.requires_grad_(req)
        net.zero_grad(set_to_none=True)
    assert saved_ver == [p._version for p in net.parameters()], "Calibration mutated weights"
    j_scale = float(min(10.0, max(0.1, st.median(ratios)))) if ratios else 1.0
    return dict(
        j_scale=j_scale,
        raw_median=float(st.median(ratios)) if ratios else 1.0,
        gp_median=float(st.median(gp_list)) if gp_list else 0.0,
        gj_median=float(st.median(gj_list)) if gj_list else 0.0,
        batches=len(ratios),
    )


def checkpoint(path, net, opt, i, args, history):
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "version": 14,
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


def restore(path, net, opt, args, prefix):
    ck = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    assert ck.get("version") == 14 and ck["signature"] == signature(
        args["arch"], args["entry_mode"]
    )
    old = ck["config"]
    for k in ("arch", "entry_mode", "desc_mode", "total_steps", "seed", "execution"):
        assert old[k] == args[k]
    if prefix:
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


def gate_dir(mode, seed, arch="base", entry_mode="xband_integral"):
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
    return {p.name: sha(p) for p in sorted((DEST / "partitions").glob("*.json"))}


def require_gate(mode, seed, arch="base", entry_mode="xband_integral"):
    if not __debug__:
        raise RuntimeError("Run without -O to enforce dataset and geometry checks")
    folder = gate_dir(mode, seed, arch, entry_mode)
    result = folder / "preflight.json"
    if not result.is_file():
        raise RuntimeError(f"Run gate79_v3.py --desc-mode {mode} --seed {seed} first")
    gate = read(result)
    if not (
        gate.get("version") == 14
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


def run(name, stop_at, init_prefix, resume, **args):
    checked = require_gate(
        args["desc_mode"], args["seed"], args["arch"], args["entry_mode"]
    )
    assert (
        Path(name).name == name
        and name.startswith("s79joint_")
        and not name.startswith("s79joint_ep00_")
        and not (resume and init_prefix)
    )
    folder = DEST / name
    folder.mkdir(exist_ok=resume)
    total = args["total_steps"]
    end = total if stop_at is None else stop_at
    mode = args["pair_mode"]
    assert 0 < end <= total and total > 500
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args["seed"])
    random.seed(args["seed"])
    d = Inputs()
    d.use_ids = args["desc_mode"] == "id"
    d.exclude = args["exclude_same_sat_landsat"]
    stats, bad = frozen()
    net = (
        Model(True, args["desc_mode"], args["arch"], args["entry_mode"]).cuda().train()
    )
    if not (resume or init_prefix):
        # Start from the exact encoder evaluated at step zero.
        gated = torch.load(
            checked / "ema_0.pt", map_location="cpu", weights_only=True, mmap=True
        )
        net.encoder.load_state_dict(gated["encoder"], strict=True)
        net.teacher.load_state_dict(gated["encoder"], strict=True)
        del gated
    opt = optim(net)
    schedule(opt, 0, total)
    panel = fixed(d, stats, bad)
    net.monitor = dict(
        hash=panel.panel_hash,
        mode=args["desc_mode"],
        wide=args["arch"] == "scratch_wide",
        base=diagnose(net.encoder, panel),
        epochs=[],
    )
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
    while i < end:
        ep = i // span
        rows = list(allrows(d, bad, ep))
        tasks = [(j, j % span) for j in range(i, min(end, (ep + 1) * span))]
        for j, b in prefetch_batches(
            d,
            rows,
            stats,
            tasks,
            bs=BS,
            cross_fn=lambda j: weights(j, mode)[1] > 0,
            cross_latent_fn=lambda j: mode == "j_cj",
        ):
            assert i == j
            schedule(opt, i, total)
            sf, cf = weights(i, mode)
            j_scale = float(net.monitor.get("j_scale", 0.5))
            self_scale = 2.0 * j_scale
            opt.zero_grad(set_to_none=True)
            m = net(
                b,
                sf,
                cf,
                None if cf and i % 250 == 1 else accel,
                self_scale=self_scale,
            )
            diag = (
                gradients(net, m, self_weight=sf * self_scale)
                if "cross_y" in m and i % 250 == 1
                else {}
            )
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
                    0.004 - 0.002 * (1 - math.cos(math.pi * i / (total - 1))),
                )
            if not finite_parameters(net):
                fail("Nonfinite parameters")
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
            if i % span == 0 or i in (100, 250, 500, 2000, 4000, 8000, 14000, end):
                h[-1].update(track())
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
                    cal_info = calibrate_self_scale(net, d, stats, bad, step=500)
                    net.monitor["j_scale"] = cal_info["j_scale"]
                    net.monitor["self_calibration"] = cal_info
                    h[-1]["self_calibration"] = cal_info
                    print("CALIBRATE_SELF_L2_LAST", cal_info, flush=True)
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

            if i in (500, 2000, 4000, 8000, 14000, total):
                snap()
            if i % 750 == 0 or i in (500, 2000, 4000, 8000, 14000, end):
                checkpoint(path, net, opt, i, args, h)
        save(folder / "history.json", h)
        save(folder / "status.json", {"step": i, "total": total})
        print(i, h[-1], flush=True)
    export_encoder(net.teacher, folder / "ema_last.pt", stats, i)

"""Cross-observation audit in native physical units."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from eval_stage77_h1 import Audit77, _make_wrong_target_condition, summary
from pd_here_stage76.batch import pack, transfer
from train_pd_here_stage75 import write

from . import DEST, SHA
from .data import CompactData
from .spec import RunSpec, build, identity
from .train import SAR_SCALE, condition, encoder_args, pair_losses


class Audit(Audit77):
    def response(self, net, pair, deep, q, pred, y):
        rec = pair.records[-1]
        item = rec.parts
        row, i, j = item["id"].T
        weights = item["weight"]
        controls = {"correct": pred[:, 0]}

        # Condition-swap control: EXACT same source image & footprint, wrong target condition!
        with torch.autocast("cuda", dtype=torch.bfloat16):
            q_wrong = _make_wrong_target_condition(net, pair, q, self.cond_fn)
            controls["wrong_cond"] = net.head.cross(
                rec.read(deep, 2)[row], q_wrong.float()[i, j], item["geo"]
            ).float()[:, 0]

        gen = torch.Generator(device=deep.device).manual_seed(76)
        support = torch.nn.functional.avg_pool2d(
            pair.src.support.to(deep.device), 4
        ).flatten(1)
        shuffled = deep.clone()
        for n, mass in enumerate(support):
            valid = (mass > 0).nonzero().flatten()
            perm = torch.randperm(len(valid), device=deep.device, generator=gen)
            shuffled[n, valid] = deep[n, valid[perm]]
        mean = (deep * support[..., None]).sum(1, True) / support.sum(
            1, True
        ).clamp_min(1e-9)[..., None]
        for name, z in [
            ("swap", deep[self.swap]),
            ("shuffle", shuffled),
            ("scene_mean", mean.expand_as(deep)),
            ("query_only", torch.zeros_like(deep)),
        ]:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                controls[name] = net.head.cross(
                    rec.read(z, 2)[row], q.float()[i, j], item["geo"]
                ).float()[:, 0]

        ids = torch.stack([i, j], 1).cpu().numpy()
        # Retain Stage 76 transformed metrics and report physical units separately.
        fields = torch.stack([weights, y, *controls.values()], 1).double().cpu().numpy()
        raw = item["y"].double().cpu().numpy()
        scale = float(net.s_refl)
        for k, r in enumerate(self.rows):
            by = defaultdict(list)
            for band in np.unique(ids[ids[:, 0] == k, 1]):
                choose = (ids[:, 0] == k) & (ids[:, 1] == band)
                a = fields[choose]
                unit = pair.dst.views[k].unit
                physical = raw[choose]
                w = a[:, 0] / a[:, 0].sum()
                truth = a[:, 1]
                u = truth - w @ truth
                pu = physical - w @ physical
                if len(a) >= 8:
                    by["physical_true_std"].append(float(np.sqrt(w @ (pu * pu))))
                    by["physical_const_zero_relative_mae"].append(float(w @ np.abs(pu)))
                    by["true_std"].append(float(np.sqrt(max(0.0, float(w @ (u * u))))))
                    # Zero-spatial-variation constant prediction relative MAE = weighted mean |u|
                    by["const_zero_relative_mae"].append(float(w @ np.abs(u)))
                for m_idx, name in enumerate(controls):
                    if name == "swap" and self.swap[k] == k:
                        continue
                    val = a[:, m_idx + 2]
                    pv = (
                        20 * val + 300
                        if unit in ("lst", "bt", "temperature")
                        else np.sinh(val)
                        * (
                            scale
                            if unit in ("reflectance", "toa")
                            else SAR_SCALE
                            if unit == "gamma0"
                            and net.spec.target_scale_mode == "balanced_v2"
                            else 1.0
                        )
                    )
                    by["physical_" + name].append(float(w @ np.abs(physical - pv)))
                    if len(a) >= 8:
                        pv = pv - w @ pv
                        by["physical_" + name + "_relative_mae"].append(
                            float(w @ np.abs(pu - pv))
                        )
                        by["physical_" + name + "_std"].append(
                            float(np.sqrt(w @ (pv * pv)))
                        )
                        den = np.sqrt((w @ (pu * pu)) * (w @ (pv * pv)))
                        if den > 1e-10:
                            by["physical_" + name + "_corr"].append(
                                float((w @ (pu * pv)) / den)
                            )
                    v = val - w @ val
                    by[name].append(float(w @ np.abs(truth - val)))
                    if len(a) >= 8:
                        by[name + "_relative_mae"].append(float(w @ np.abs(u - v)))
                        p_std = float(np.sqrt(max(0.0, float(w @ (v * v)))))
                        if name == "correct":
                            by["pred_std"].append(p_std)
                        denom = np.sqrt(float((w @ (u * u)) * (w @ (v * v))))
                        if denom > 1e-10:
                            by[name + "_corr"].append(float((w @ (u * v)) / denom))
            r.update({name: float(np.mean(a)) for name, a in by.items()})


@torch.no_grad()
def evaluate(
    data,
    net,
):
    groups = defaultdict(list)
    held = Counter()
    active = Counter()
    for g in data.split["h1"]:
        for e in g["edges"].values():
            if e[0] == "B":
                held[e[1]] += 1
                active[e[1]] += int(bool(e[3]))
        for part in ("A", "B"):
            for a, b, r in data.directions(g, part):
                v = data.get(a)
                key = (
                    part,
                    data.obs[a]["payload"],
                    data.obs[b]["payload"],
                    "long" if g["edges"][r][6] >= 30 else "short",
                    len(data.get(b).bands),
                    v.n,
                    round(v.pitch, 2),
                )
                groups[key].append((a, [(b, r)]))
    out = defaultdict(list)
    cond_fn = condition
    pair_fn = pair_losses
    for key, rows in groups.items():
        rows.sort(key=lambda z: data.obs[z[0]]["site_id"])
        buckets = defaultdict(list)
        for row in rows:
            buckets[data.obs[row[0]]["site_id"]].append(row)
        pending = []
        while any(buckets.values()):
            pending.extend(v.pop() for v in buckets.values() if v)
        for part in np.array_split(np.arange(len(pending)), (len(pending) + 11) // 12):
            batch = [pending[t] for t in part]
            sites = [data.obs[a]["site_id"] for a, _ in batch]
            swap = [
                next(
                    (
                        (i + j) % len(sites)
                        for j in range(1, len(sites))
                        if sites[(i + j) % len(sites)] != s
                    ),
                    i,
                )
                for i, s in enumerate(sites)
            ]
            b, p = transfer(pack(data, batch, 0, full=True))
            p.src.support = b.q.any(2).float().mean(-1).view(-1, 1, 56, 56)
            levels = net.encoder.pyramid(
                b.x,
                b.q,
                b.layouts,
                **encoder_args(net, b.views),
            )[0]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                deep = net.readout(levels, True)
            audit_cls = Audit77 if net.spec.entry_mode == "stage76_legacy" else Audit
            audit = audit_cls(sites, swap, cond_fn)
            pair_fn(net, p, levels, deep, audit)
            out["/".join(key[:4])].extend(audit.rows)
    return {
        "h1_sites": len(data.split["h1"]),
        "held": dict(held),
        "active": {k: active[k] for k in held},
        "groups": {k: summary(v) for k, v in out.items()},
        "bootstrap": 10000,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    if not args.run.startswith(("s78_", "s76_")) or Path(args.run).name != args.run:
        ap.error("invalid run")
    legacy76 = args.run.startswith("s76_")
    folder = (DEST.parent / "stage76_p1" if legacy76 else DEST) / args.run
    ck = torch.load(
        folder / "resume.pt", map_location="cpu", weights_only=True, mmap=True
    )
    code, sha, config = ck["signature"]
    if code != identity() or sha != SHA:
        raise ValueError("wrong experiment")
    spec = RunSpec(**config)
    if legacy76 != (spec.entry_mode == "stage76_legacy"):
        raise ValueError("wrong preset")
    net = build(spec, False)
    net.load_state_dict(ck["net"])
    report = evaluate(CompactData(), net.cuda().eval())
    report.update(spec=config, step=ck["step"], split=sha)
    write(folder, "h1_cond", report)

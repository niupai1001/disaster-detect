"""Stage 77 H1 evaluation with condition-swap (`wrong_cond`), spatial std, and constant baseline checks.

Evaluates held-out cross-observation prediction on EO-30K 5K H1 sites, reporting side-by-side:
- `correct`: real source image + real target physical condition
- `wrong_cond`: FIXED source image & footprint, replaced target physical condition (same-unit band/pol/time)
- `shuffle`: spatially shuffled source feature map + real condition
- `swap`: different-site source image + real condition
- `scene_mean`: spatially constant scene mean + real condition (zero spatial variation baseline)
- `query_only`: zero source feature + real condition
Reports physical-domain absolute MAE, demeaned relative MAE, predicted/true within-scene spatial std, and corr.
Supports both Stage 77 checkpoints and Stage 76 checkpoints (`--legacy-stage76`) for apples-to-apples comparison.
"""

from __future__ import annotations

import argparse
import asyncio  # noqa: F401
import os
import ssl  # noqa: F401
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.extend([str(ROOT / "scripts"), str(ROOT / "src")])

from pd_here_stage68.data import Band, sensor
from pd_here_stage76 import DEST as DEST76
from pd_here_stage76.batch import pack, transfer
from pd_here_stage76.model import Predictor76
from pd_here_stage76.objective import condition as cond76
from pd_here_stage76.objective import pair_losses as pair_losses76
from pd_here_stage77 import DEST as DEST77
from pd_here_stage77 import ENTRY_MODE_DEFAULT, SHA
from pd_here_stage77.data import CachedData
from pd_here_stage77.model import Predictor77
from pd_here_stage77.objective import condition as cond77
from pd_here_stage77.objective import pair_losses as pair_losses77
from train_pd_here_stage75 import write
from train_pd_here_stage77 import identity as id77


def bootstrap(a, b):
    a, b = np.array(a), np.array(b)
    if len(a) < 2:
        return None
    rng = np.random.default_rng(76)
    ix = rng.integers(len(a), size=(10000, len(a)))
    s = (b[ix] - a[ix]).mean(1) / np.maximum(1e-12, a[ix].mean(1))
    return {
        "n": len(a),
        "gain": float((b - a).mean() / max(1e-12, a.mean())),
        "ci": np.quantile(s, [0.025, 0.975]).tolist(),
        "p": min(1.0, 2 * (1 + min((s <= 0).sum(), (s >= 0).sum())) / 10001),
    }


def _make_wrong_target_condition(net, pair, q_real: torch.Tensor, cond_fn) -> torch.Tensor:
    """Build wrong same-domain target condition keeping source image & footprint fixed.

    - Multi-band targets (B >= 2, e.g. S2, OLI, MODIS, S1 VV/VH): cyclic band shift `(j + 1) % B`
      (swaps VV<->VH on SAR and shifts spectral band on optical!).
    - Single-band targets (B == 1, e.g. L8/L9 TIRS LST): perturb target physical condition to
      a mismatched same-unit thermal/season descriptor (6-month date shift + shifted wavelength/GSD
      for F; or alternate band slot for I) so condition sensitivity is always tested.
    """
    b_cnt = q_real.size(1)
    if b_cnt >= 2:
        # H1 groups must be homogeneous, never rotate into a padded slot.
        if any(len(v.bands) != b_cnt or len({b.quantity for b in v.bands}) != 1 for v in pair.dst.views):
            raise ValueError("Need homogeneous, unpadded target bands for the H1 rotation")
        return torch.roll(q_real, shifts=-1, dims=1)

    # Single-band target (e.g. LST): construct a wrong same-unit target view (6 months shifted + 8.3 um TIR)
    dst = pair.dst
    if net.arm == "i":
        alt_ids = (dst.ids + 1) % (32 * 16)
        alt_dst = replace(dst) if hasattr(dst, "__dataclass_fields__") else type(dst)(**vars(dst))
        alt_dst.ids = alt_ids
        return cond_fn(net, pair.src, alt_dst)

    alt_views = []
    alt_layouts = []
    for v, row in zip(dst.views, dst.layouts, strict=True):
        # Shift date by ~182 days (opposite season) and shift thermal band center 10.9 -> 8.3 um
        alt_date = v.date
        if v.date:
            from datetime import datetime, timedelta

            dt_obj = datetime.fromisoformat(v.date)
            alt_date = (dt_obj + timedelta(days=182)).date().isoformat()
        alt_bands = tuple(
            Band(sensor(8.3, 0.35, v.native), v.unit) for _ in row
        )
        alt_views.append(replace(v, date=alt_date, bands=alt_bands))
        alt_layouts.append(alt_bands)
    alt_dst = type(dst)(**vars(dst))
    alt_dst.views = alt_views
    alt_dst.layouts = alt_layouts
    # Shift src.dt by +0.5 year so dt is consistent with opposite season
    alt_src = type(pair.src)(**vars(pair.src))
    from pd_here_stage73e.objective import _dt_vec
    alt_src.dt = torch.stack([_dt_vec(a, b) for a, b in zip(pair.src.views, alt_views, strict=True)]).to(pair.src.dt)
    return cond_fn(net, alt_src, alt_dst)


def summary(rows):
    members = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for k, v in r.items():
            if k != "site" and v is not None:
                members[r["site"]][k].append(v)
    values = {
        s: {k: float(np.mean(a)) for k, a in row.items()} for s, row in members.items()
    }
    cols = sorted({k for row in values.values() for k in row})
    result = {
        "n_sites": len(values),
        "n_directions": len(rows),
        "members": values,
        "mean": {
            k: float(np.mean([r[k] for r in values.values() if k in r])) for k in cols
        },
    }
    for control in ("wrong_cond", "swap", "shuffle", "scene_mean", "query_only"):
        good = [r for r in values.values() if "correct" in r and control in r]
        result[control + "_bootstrap"] = bootstrap(
            [r["correct"] for r in good], [r[control] for r in good]
        )
        local = [
            r
            for r in values.values()
            if "correct_relative_mae" in r and control + "_relative_mae" in r
        ]
        result[control + "_relative_bootstrap"] = bootstrap(
            [r["correct_relative_mae"] for r in local],
            [r[control + "_relative_mae"] for r in local],
        )
    return result


class Audit77:
    def __init__(self, sites, swap, cond_fn):
        self.rows = [{"site": s} for s in sites]
        self.swap = swap
        self.cond_fn = cond_fn

    def latent(self, pair, lv, i, err, w):
        for j, r in enumerate(self.rows):
            use = i == j
            if use.any():
                r["C" + str(lv)] = float((err[use] * w[use]).sum() / w[use].sum())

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
                    pv = 20 * val + 300 if unit == "lst" else np.sinh(val) * (scale if unit == "reflectance" else 1.)
                    by["physical_" + name].append(float(w @ np.abs(physical - pv)))
                    if len(a) >= 8:
                        pv = pv - w @ pv
                        by["physical_" + name + "_relative_mae"].append(float(w @ np.abs(pu - pv)))
                        by["physical_" + name + "_std"].append(float(np.sqrt(w @ (pv * pv))))
                        den = np.sqrt((w @ (pu * pu)) * (w @ (pv * pv)))
                        if den > 1e-10:
                            by["physical_" + name + "_corr"].append(float((w @ (pu * pv)) / den))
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
def evaluate(data, net, legacy_stage76: bool = False):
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
    cond_fn = cond76 if legacy_stage76 else cond77
    pair_fn = pair_losses76 if legacy_stage76 else pair_losses77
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
            if legacy_stage76:
                levels = net.encoder.pyramid(b.x, b.q, b.layouts)[0]
            else:
                levels = net.encoder.pyramid(
                    b.x,
                    b.q,
                    b.layouts,
                    pitch=[v.pitch for v in b.views],
                    dates=[v.date for v in b.views],
                    windows=[v.window for v in b.views],
                )[0]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                deep = net.readout(levels, True)
            audit = Audit77(sites, swap, cond_fn)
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
    ap.add_argument("--gpu", default="0", choices=["0", "1"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--legacy-stage76", action="store_true")
    ap.add_argument("--out-name", default="h1_cond")
    args = ap.parse_args()
    assert Path(args.run).name == args.run and args.run not in ("", ".", "..")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    torch.set_num_threads(1)

    if args.legacy_stage76:
        folder = DEST76 / args.run
        ck = torch.load(folder / "resume.pt", map_location="cpu", weights_only=True, mmap=True)
        from train_pd_here_stage76 import identity as id76
        code, sha, arm, total, *_ = ck["signature"]
        assert code == id76()
        assert sha == SHA and arm in ("i", "f")
        net = Predictor76(False, arm=arm)
        net.load_state_dict(ck["net"])
    else:
        folder = DEST77 / args.run
        ck = torch.load(folder / "resume.pt", map_location="cpu", weights_only=True, mmap=True)
        code, sha, arm, entry_mode, total, *_ = ck["signature"]
        assert sha == SHA and code == id77() and arm in ("i", "f")
        net = Predictor77(False, s=0.15, arm=arm, entry_mode=entry_mode)
        net.load_state_dict(ck["net"])

    report = evaluate(CachedData(), net.cuda().eval(), legacy_stage76=args.legacy_stage76)
    report.update(
        arm=arm,
        step=ck["step"],
        split=SHA,
        entry_mode="stage76_legacy" if args.legacy_stage76 else entry_mode,
    )
    write(folder, args.out_name, report)


if __name__ == "__main__":
    main()

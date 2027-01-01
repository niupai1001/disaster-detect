import sys, os

if os.environ.get("JOINT_LEGACY"):
    sys.path.append(os.environ["JOINT_LEGACY"])
"""Read the V2 physical array/QA contracts, never any fitted calibration tables."""

import random

import torch
from pd_here_stage79_v2.data import (  # noqa: F401
    OUT,
    ROOT,
    Inputs as Legacy,
    Support,
    matched as legacy_match,
    pack_one,
    read,
    save,
    sha,
)
from torch.nn import functional as F

VERSION = 18
V17 = OUT.parent / "stage79_joint_v17"
DEST = OUT.parent / "stage79_joint_v18"
# (physical reference, soft scale, offset). These are explicit model conventions,
# not sensor constants. Inputs: reflectance fractions, K, linear power or radiance
# in the upstream decoder's common units. Offset moves the origin before asinh.
REFERENCES = {
    "reflectance": [0.10, 0.02, 0.0],
    "toa": [0.10, 0.02, 0.0],
    "gamma0": [0.10, 0.01, 0.0],
    "sigma0": [0.10, 0.01, 0.0],
    "lst": [300.0, 20.0, 300.0],
    "radiance": [50.0, 10.0, 0.0],
}


def params(v, vis, stats):
    if stats != REFERENCES:
        raise ValueError("Expected the fixed unit contract, not empirical statistics")
    if v.unit == "dn":
        # Uncalibrated digital numbers only. Never peek at hidden pixels.
        x = v.x[vis].float()
        if x.numel():
            lo, mid, hi = torch.quantile(x, x.new_tensor([0.16, 0.5, 0.84])).tolist()
            s = (hi - lo) / 2
            if s <= 0:
                s = float(x.std(unbiased=False)) or 1.0
            row = [mid, s, mid]
        else:
            row = [0.0, 1.0, 0.0]
        return [row] * len(v.bands)
    return [stats[b.quantity] for b in v.bands]


def transform(x, ref, soft, offset):
    return torch.asinh((x - offset) / soft) - torch.asinh((ref - offset) / soft)


def inverse(z, ref, soft, offset):
    return offset + soft * torch.sinh(z + torch.asinh((ref - offset) / soft))


def visible(v, key, seed):
    """Equal-budget (~25% visible) multi-scale spatial + spectral masking. Support-only."""
    if seed is None:
        return v.q, torch.zeros_like(v.q[0]), torch.zeros_like(v.q[:, 0, 0])
    rng = random.Random(f"joint:{seed}:{key}")
    avail = v.q.flatten(1).any(1).nonzero().flatten().tolist()
    if not avail:
        raise ValueError("empty support")
    q = v.q.clone()
    n_avail = len(avail)
    # 1. Choose equal-visibility (~25%) spatial/spectral budget (never 0% spatial mask).
    if n_avail == 1:
        n_drop, r_s = 0, 0.75
    elif n_avail == 2:
        if rng.random() < 0.6:
            n_drop, r_s = 0, 0.75
        else:
            n_drop, r_s = 1, 0.50
    else:
        u = rng.random()
        if u < 0.34:
            n_drop, r_s = 0, 0.75
        elif u < 0.67:
            n_drop, r_s = max(1, round(n_avail * 0.50)), 0.50
        else:
            n_drop, r_s = max(1, round(n_avail * 0.25)), 0.67
        n_drop = min(n_drop, n_avail - 1)
        # Never create a newly sampled exact three-channel input in the sealed RGB protocol.
        if n_drop > 0 and n_avail - n_drop == 3:
            n_drop = n_drop + 1 if n_drop + 1 < n_avail else n_drop - 1
        if n_drop > 0:
            r_b = n_drop / n_avail
            r_s = min(0.75, max(0.35, 1.0 - 0.25 / max(1e-6, 1.0 - r_b)))
    drop = torch.zeros_like(q[:, 0, 0])
    if n_drop > 0:
        drop[rng.sample(avail, n_drop)] = True
        q[drop] = False
    # 2. Multi-scale spatial block masking: coarse 32x32 (C3) + 16x16 (C2) blocks.
    k = (224 - v.n) // 2
    on = F.pad(q.any(0), (k, 224 - v.n - k) * 2)
    ids14 = F.max_pool2d(on[None].float(), 16).flatten().nonzero().flatten().tolist()
    if len(ids14) > 1:
        hole14 = torch.zeros(14, 14, dtype=torch.bool)
        ids7 = F.max_pool2d(on[None].float(), 32).flatten().nonzero().flatten().tolist()
        target14 = max(1, min(len(ids14) - 1, round(len(ids14) * r_s)))
        if len(ids7) > 1:
            n7 = max(1, min(len(ids7) - 1, round(len(ids7) * min(0.50, r_s * 0.65))))
            for idx7 in rng.sample(ids7, n7):
                r7, c7 = divmod(idx7, 7)
                hole14[2 * r7 : 2 * r7 + 2, 2 * c7 : 2 * c7 + 2] = True
            # Ensure at least one supported 16x16 tile remains visible.
            sup14 = torch.zeros(14, 14, dtype=torch.bool)
            sup14.flatten()[ids14] = True
            if not (sup14 & ~hole14).any():
                keep_one = rng.choice(ids14)
                hole14.flatten()[keep_one] = False
        cur = int(hole14.flatten()[ids14].sum())
        if cur < target14:
            rem = [i for i in ids14 if not hole14.flatten()[i]]
            add = min(len(rem) - 1, target14 - cur)
            if add > 0:
                hole14.flatten()[rng.sample(rem, add)] = True
        keep = ~hole14.repeat_interleave(16, 0).repeat_interleave(16, 1)
        out = q & keep[k : k + v.n, k : k + v.n]
        if out.any() and (v.q & ~out).any():
            return out, ~keep[k : k + v.n, k : k + v.n], drop
    valid = on.flatten().nonzero().flatten().tolist()
    if len(valid) > 1:
        n_px = max(1, min(len(valid) - 1, round(len(valid) * r_s)))
        on.flatten()[rng.sample(valid, n_px)] = False
        out = q & on[k : k + v.n, k : k + v.n]
        if out.any() and (v.q & ~out).any():
            return out, ~on[k : k + v.n, k : k + v.n], drop
    if n_drop > 0 and q.any() and (v.q & ~q).any():
        return q, torch.zeros_like(q[0]), drop
    if n_avail > 1:
        q = v.q.clone()
        drop.zero_()
        drop[rng.choice(avail)] = True
        q[drop] = False
        return q, torch.zeros_like(q[0]), drop
    raise ValueError("Observation needs two valid samples for masked learning")


from datetime import date
from dataclasses import replace
from pd_here_stage76.data_eo30k import acquisition
from .geometry import eligible, stratum


def clock(meta, v=None):
    if "_clock" in meta:
        return meta["_clock"]
    raw = meta.get("acq_date")
    parent = (
        acquisition(meta)
        if meta.get("parent_product") and meta.get("payload")
        else None
    )
    decoded = getattr(v, "date", None)
    times = {
        date.fromisoformat(x[:10]).isoformat() for x in (raw, parent, decoded) if x
    }
    conflict = len(times) > 1
    stamp = None if conflict else next(iter(times), None)
    w = meta.get("window_days")
    alt = getattr(v, "window", None)
    composite = (
        meta.get("composite")
        or meta.get("time_precision") == "composite_window"
        or meta.get("payload", "").startswith("MODIS")
    )
    if w is not None and w < 0:
        raise ValueError("negative time support")
    if alt and w is not None and alt != w:
        conflict = True
    if w is None and alt:
        w = alt
    if composite and w == 0:
        w = None
    if conflict:
        stamp = None
    state = (
        ("unknown_composite" if composite else "unknown")
        if w is None
        else ("instant" if w == 0 else "composite")
    )
    return dict(
        acq_date=stamp,
        window_days=w,
        state=state,
        conflict=conflict,
        definition=meta.get(
            "reference_time", "reference" if composite or w else "acquisition"
        ),
        sources=[raw, parent, decoded],
    )


def canonical(o, v=None):
    c = clock(o, v)
    return dict(o, _clock=c, acq_date=c["acq_date"], window_days=c["window_days"])


class Inputs(Legacy):
    def __init__(self, *a, **kw):
        search = sys.path[:]
        try:
            super().__init__(*a, **kw)
        finally:
            sys.path[:] = search
        self.original = self.obs
        self.obs = {i: canonical(o) for i, o in self.original.items()}
        self.m["obs"] = self.obs
        self.old = self.m["eligible"]
        self.m["eligible"] = {
            s: [
                [a, b, g]
                for a, b, ok, g, _ in self.m["edges"].get(s, [])
                if ok and eligible(self.obs[a], self.obs[b])
            ]
            for s in self.m["train"]
        }

    def _pack_view(self, v):
        return (
            super()._pack_view(v),
            v.band_names,
            v.platform,
            v.calibration,
            v.processing,
        )

    @staticmethod
    def _unpack_view(rec):
        from .descriptors import BoundView

        return BoundView(
            **vars(Legacy._unpack_view(rec[0])),
            band_names=rec[1],
            platform=rec[2],
            calibration=rec[3],
            processing=rec[4],
        )

    def load(self, i):
        # Legacy decoder verifies the source archive against original manifest dates.
        from copy import copy

        decoder = copy(self)
        decoder.obs = self.original
        v = Legacy.load(decoder, i)
        rec = canonical(self.original[i], v)
        if rec["_clock"] != self.obs[i]["_clock"] and any(
            rec["_clock"][k] != self.obs[i]["_clock"][k]
            for k in ("acq_date", "window_days", "conflict")
        ):
            raise ValueError("inconsistent decoder contract " + i)
        from .descriptors import training

        view = training(v, rec)
        if rec["payload"] == "S2_MSI":
            from .descriptors import S2

            self.obs[i]["band_indices"] = tuple(S2.index(k) for k in view.band_names)
        return view


def square(v):
    from .physics import natives

    if isinstance(v.pitch, (tuple, list)):
        raise ValueError("Square registered grid required")
    return replace(v, native_bands=tuple(max(x) for x in natives(v)))


def matched(a, b, q, grid):
    yield from legacy_match(square(a), square(b), q, grid)

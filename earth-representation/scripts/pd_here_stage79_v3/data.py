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

DEST = OUT.parent / "stage79_joint_v13"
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
    """Mask only by support. Target choice, wavelengths and sensor names are never consulted."""
    if seed is None:
        return v.q
    rng = random.Random(f"joint:{seed}:{key}")
    avail = v.q.flatten(1).any(1).nonzero().flatten().tolist()
    if not avail:
        raise ValueError("empty support")
    # Use entire visible channels for spatial context or withhold whole bands.
    q = v.q.clone()
    if len(avail) > 1 and rng.random() < 0.5:
        n = rng.randrange(1, len(avail))
        # No newly sampled exact three-channel input in the sealed RGB protocol.
        if len(avail) - n == 3:
            n += 1
        q[rng.sample(avail, n)] = False
        return q
    # Draw half of the supported 16 x 16 tiles. Tiny crops use a pixel split.
    k = (224 - v.n) // 2
    on = F.pad(q.any(0), (k, 224 - v.n - k) * 2)
    ids = F.max_pool2d(on[None].float(), 16).flatten().nonzero().flatten().tolist()
    if len(ids) > 1:
        hole = torch.zeros(196, dtype=torch.bool)
        hole[rng.sample(ids, len(ids) // 2)] = True
        keep = ~hole.view(14, 14).repeat_interleave(16, 0).repeat_interleave(16, 1)
        return q & keep[k : k + v.n, k : k + v.n]
    valid = on.flatten().nonzero().flatten().tolist()
    if len(valid) > 1:
        on.flatten()[rng.sample(valid, len(valid) // 2)] = False
        return q & on[k : k + v.n, k : k + v.n]
    if len(avail) > 1:
        q[rng.choice(avail)] = False
        return q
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
        return super()._pack_view(v), v.band_names, v.platform, v.calibration, v.processing

    @staticmethod
    def _unpack_view(rec):
        from .descriptors import BoundView

        return BoundView(
            **vars(Legacy._unpack_view(rec[0])),
            band_names=rec[1],
            platform=rec[2],
            calibration=rec[3], processing=rec[4],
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

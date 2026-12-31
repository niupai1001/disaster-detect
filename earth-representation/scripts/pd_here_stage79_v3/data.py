"""Read the V2 physical array/QA contracts, never any fitted calibration tables."""

import random

import torch
from pd_here_stage79_v2.data import (  # noqa: F401
    OUT,
    ROOT,
    Inputs,
    Support,
    matched,
    pack_one,
    read,
    save,
    sha,
)
from torch.nn import functional as F

DEST = OUT.parent / "stage79_joint"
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

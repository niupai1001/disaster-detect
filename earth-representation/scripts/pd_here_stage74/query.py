"""Structured Observation Query. Endpoints, signed change and masks."""

import math
from datetime import date

import torch

from .entry import D, describe, prior

QDIM = 3 * (D + 6) + 5


def bandset(row):
    return torch.tensor(prior(tuple(row)), dtype=torch.float) @ torch.tensor(
        [describe(b)[0].tolist() for b in row]
    )


def time(v):
    if not v.date:
        return [0.0, 0.0, 0.0, v.window / 30]
    d = date.fromisoformat(v.date[:10])
    f = 2 * math.pi * d.timetuple().tm_yday / 365.25
    return [d.toordinal(), math.sin(f), math.cos(f), v.window / 30]


def info(a, b, common):
    s = [
        [math.log(v.pitch / common), math.log(max(v.band_native_m) / common)]
        for v in (a, b)
    ]
    return (
        s,
        [time(a), time(b)],
        [bool(a.date), bool(b.date), bool(a.window), bool(b.window), a.unit == b.unit],
    )


def build_band_query(C_A_set, c_B_b, S_info, T_info, masks):
    a, b = T_info
    dt = (b[0] - a[0]) / 365 if all(masks[:2]) else 0
    u = torch.cat([C_A_set, torch.tensor([*S_info[0], 0.0, *a[1:]])])
    v = torch.cat([c_B_b, torch.tensor([*S_info[1], 0.0, *b[1:]])])
    delta = v - u
    delta[D + 2] = dt
    if not masks[-1]:
        delta[42:D] = 0
    if not all(masks[:2]):
        delta[D + 3 : D + 5] = 0
    return torch.cat([u, v, delta, torch.tensor(masks, dtype=torch.float)])


def build_set_query(C_A_set, C_B_set, S_info, T_info, masks):
    return build_band_query(C_A_set, C_B_set, S_info, T_info, masks)

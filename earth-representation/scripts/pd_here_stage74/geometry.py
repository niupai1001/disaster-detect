import math
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from pd_here_stage73.geometry import grid, integrate, overlap

from .entry import CONTRACT, describe
from .query import bandset, build_band_query, build_set_query, info


def matrix(v, m, s):
    origin = ((224 - v.n) / 2 - (224 - v.n) // 2) * v.pitch
    axis = overlap(14, 16 * v.pitch, m, s, "cpu", origin=origin)
    quality = v.q.any(0).float()
    lo = (224 - v.n) // 2
    hi = 224 - v.n - lo
    cells = F.avg_pool2d(F.pad(quality[None], (lo, hi, lo, hi)), 16).flatten()
    weights = torch.kron(axis.contiguous(), axis.contiguous()) * cells
    return weights / weights.sum(1, True).clamp_min(1e-8)


def project(x, p):
    return p @ x


def structure(x, ok):
    # Contrast-normalized, sign-independent edges; require support and displacement stability.
    y = x.mean(0)
    avg = F.avg_pool2d(y[None], 3, 1, 1, count_include_pad=False)[0]
    edge = (y - avg).abs() * ok
    return edge / edge.mean().clamp_min(1e-6)


def direction(a, b, i, j, temporal):
    m, s = grid(a, b, True)
    m2, s2 = grid(b, a, True)
    if s2 > s:
        m, s = m2, s2
    x, q = integrate(a, m, s)
    y, r = integrate(b, m, s)
    src = bandset(tuple(a.bands))
    dst = bandset(tuple(b.bands))
    extra = info(a, b, s)
    sq = build_set_query(src, dst, *extra)
    bq = torch.stack(
        [
            build_band_query(src, torch.tensor(describe(band)[0]), *extra)
            for band in b.bands
        ]
    )
    dt = abs(round(float(sq[-9]) * 365))
    support = (q.amax(0) >= 0.8) & (r.amax(0) >= 0.8)
    stable = torch.zeros_like(support)
    reg = 0.75
    if (
        not temporal
        and a.date
        and b.date
        and dt <= 7
        and max(a.window, b.window) <= 7
        and support.sum() >= 16
    ):
        ea, eb = structure(x, support), structure(y, support)
        common = (ea > 0.25) & (eb > 0.25) & (ea < 4 * eb) & (eb < 4 * ea) & support
        # No geographic accuracy certificate: screen gross misalignment using a local shift control.
        sims = F.conv2d(ea[None, None], eb[None, None], padding=1)[0, 0]
        reg = float((sims[1, 1] / sims.max().clamp_min(1e-8)).clamp(0.25, 1))
        if reg >= 0.95 and common.sum() >= 16:
            stable = common
    calibrated = torch.tensor(
        [getattr(band, "quantity", None) in CONTRACT for band in b.bands]
    )
    ok = (q.amax(0) >= 0.8)[None] & (r >= 0.8) & calibrated[:, None, None]
    for k, band in enumerate(b.bands):
        contract = CONTRACT.get(getattr(band, "quantity", None))
        if contract:
            o, scale, _ = contract
            y[k] = ((y[k] - o) / scale).asinh()
    return SimpleNamespace(
        i=i,
        j=j,
        pa=matrix(a, m, s),
        pb=matrix(b, m, s),
        bands=bq,
        query=sq,
        y=y.flatten(1).T,
        valid=(ok * torch.minimum(q.amax(0), r)).flatten(1).T,
        stable=stable.flatten(),
        reliable=bool(stable.any()),
        quant=bool(ok.any()),
        weight=reg * math.exp(-dt / (730 if temporal else 30)),
        dt=dt,
    )

"""Visible-only preprocessing. CPU statistics are outside the learned graph."""

import math
from functools import lru_cache

import numpy as np
import torch
from pd_here_stage65.coordinates import stokes
from pd_here_vnext.measurement import phys
from torch import nn
from torch.utils.checkpoint import checkpoint

# Affine SI origin, scale, dimension/measurement attributes. Unknown units never inherit an optical scale.
CONTRACT = {
    "reflectance": (0.0, 0.1, (0, 0, 0)),
    "lst": (300.0, 20.0, (1, 0, 0)),
    "gamma0": (0.0, 0.05, (0, 1, 0)),
}
U = {"nm": 0.001, "um": 1, "µm": 1, "μm": 1, "m": 1e6, "cm": 1e4, "mm": 1e3}
D = 46


@lru_cache(8192)
def describe(b):
    p = phys(b)
    unit = getattr(b, "quantity", None)
    contract = CONTRACT.get(unit)
    tx, rx = (getattr(b, k, None) for k in ("tx_pol", "rx_pol"))
    active = bool(tx or rx or (contract and contract[2][1]))

    def val(t):
        return t.summary[0] * U[t.unit] if t.summary else 0.0

    center, width = val(p.center), val(p.bandwidth)
    samples = p.srf.samples
    if samples:
        a = np.array(samples, float)
        x = a[:, 0] * U[p.srf.unit]
        y = a[:, 2].clip(0)
        mass = y * a[:, 3].clip(0)
        order = x.argsort()
        x, y, mass = x[order], y[order], mass[order]
        center = center or float(np.average(x, weights=mass))
    elif center:
        z, mass = np.polynomial.legendre.leggauss(32)
        x = center + z * width / 2
        y = np.ones_like(x)
    else:
        x = y = mass = np.ones(1)
    u = np.log(np.maximum(x, 1e-12))
    mass = mass / max(mass.sum(), 1e-12)
    angle = u[:, None] * np.geomspace(0.25, 16, 12)
    spectral = np.r_[
        mass @ np.sin(angle), mass @ np.cos(angle), mass @ u / 12, mass @ (u * u) / 144
    ] * bool(center)
    mech = [
        float(active),
        float(bool(contract or tx or rx)),
        *stokes(tx, active),
        *stokes(rx, active),
        *(contract[2] if contract else (0, 0, 0)),
        float(bool(contract)),
    ]
    c = np.r_[
        spectral,
        np.log1p(width / max(center, 1e-9)),
        bool(samples),
        bool(center),
        bool(width),
        mech,
    ].astype("f")
    assert len(c) == D
    return (
        c,
        center,
        width,
        (x, y) if samples else None,
        (unit, active, tx, rx) if contract else ("unknown",),
    )


@lru_cache(2048)
def prior(layout):
    rows = list(map(describe, layout))
    nodes = []
    for _, x, w, s, _ in rows:
        if s is not None:
            nodes.extend(s[0])
        elif x and w:
            nodes.extend([x - w / 2, x + w / 2])
    grid = np.unique(nodes)
    mid = (grid[:-1] + grid[1:]) / 2
    basis = []
    for _, x, w, s, _ in rows:
        y = (
            np.interp(mid, *s, left=0, right=0)
            if s is not None
            else (abs(mid - x) <= w / 2)
        )
        y = y * np.sqrt(np.diff(grid))
        basis.append(y / max(np.linalg.norm(y), 1e-16))
    gram = np.array(basis) @ np.array(basis).T
    groups = {}
    for j, row in enumerate(rows):
        groups.setdefault(row[-1], []).append(j)
    weights = np.zeros(len(rows))
    for group, ids in groups.items():
        w = []
        for i in ids:
            _, x, width, s, _ = rows[i]
            if s is not None or width:
                # Two isolated unequal-width filters have identical row sums.
                # Mild bounded resolution preference breaks that tie, never merges them.
                quality = (
                    1
                    if s is not None
                    else 0.75 + 0.25 / (1 + width / max(0.05 * x, 1e-12))
                )
                w.append(quality / max(1, gram[i, ids].sum()))
            else:
                gaps = [
                    abs(math.log(x / rows[j][1]))
                    for j in ids
                    if x and rows[j][1] and rows[j][1] != x
                ]
                w.append(np.clip(min(gaps, default=0.08), 0.015, 0.16) / 0.08)
        weights[ids] = np.array(w) / sum(w) * (0.25 if group == ("unknown",) else 1)
    return weights / weights.sum()


def normalize(x, q, o, s):
    vals = x[q].astype(float)
    if len(vals) == 0:
        return np.zeros_like(x), np.zeros_like(x), np.zeros(4)
    m = np.median(vals)
    scale = max(1.4826 * np.median(abs(vals - m)), 1e-12 * max(abs(vals).max(), 1e-100))
    if np.median(abs(vals - m)) == 0:
        scale = max(scale, np.ptp(vals) * 0.01)
    rel = np.zeros_like(x)
    rel[q] = 4 * np.tanh(np.arcsinh((vals - m) / scale) / 4)
    a = np.zeros_like(x)
    a[q] = np.arcsinh((vals - o) / s)
    lo, t1, med, t3, hi = np.quantile(a[q], [0.05, 0.25, 0.5, 0.75, 0.95])
    return rel, a, np.array([med, t3 - t1, lo, hi])


from dataclasses import dataclass


@dataclass
class Prepared:
    """CPU metadata and linear pixels. Materialize only on the consumer device."""

    x: torch.Tensor
    q: torch.Tensor
    meta: tuple

    def materialize(self, device):
        values, mask, c, g, w, origin, scale = (
            t.to(device, non_blocking=True) for t in (self.x, self.q, *self.meta)
        )
        n, l, b, k = values.shape

        def flat(t):
            return t.transpose(1, 2).reshape(n * b, l * k)

        def unpack(t):
            return t.view(n, b, l, k).transpose(1, 2)

        x = flat(values)
        ok = flat(mask)
        count = ok.sum(1, keepdim=True).clamp_min(1)

        def order(t):
            return (
                t.masked_fill(~ok, float("inf"))
                .sort(dim=1)
                .values.masked_fill_(
                    torch.arange(t.size(1), device=device)[None] >= count, 0
                )
                .nan_to_num(posinf=0)
            )

        def interp(t, percent):
            a = (count - 1) * percent
            i = a // 100
            j = (a + 99) // 100
            return torch.lerp(
                t.gather(1, i), t.gather(1, j), a.remainder(100).float() * 0.01
            )

        ordered = order(x)
        center = interp(ordered, 50)
        mad = interp(order((x - center).abs()), 50)
        high = ordered.gather(1, count - 1)
        low = ordered[:, :1]
        denom = torch.where(mad > 0, 1.4826 * mad, (high - low) * 0.01)
        denom = torch.maximum(
            denom, 1e-12 * torch.maximum(low.abs(), high.abs())
        ).clamp_min(1e-30)
        rel = 4 * torch.tanh(torch.asinh((x - center) / denom) / 4)

        def calibrated(t):
            return torch.where(
                g.view(-1, 1) > 0, torch.asinh((t - origin) / scale), 0.0
            )

        a = calibrated(x).masked_fill(~ok, 0.0)
        # Monotonic calibration preserves order. Interpolate after transformation.
        ordered = calibrated(ordered)
        stats = torch.cat(
            [
                interp(ordered, 50),
                interp(ordered, 75) - interp(ordered, 25),
                interp(ordered, 5),
                interp(ordered, 95),
            ],
            1,
        )
        stats = stats.masked_fill(~ok.any(1, keepdim=True), 0.0)
        return (
            unpack(rel.masked_fill(~ok, 0.0)),
            unpack(a),
            stats.view(n, b, 4),
            c,
            g,
            w,
            mask,
        )


def process(x, q, layouts, modes=None, *, defer=False):
    # [N,L,B,16]. Keep the original precision until robust centering.
    x, q = x.detach().cpu().numpy(), q.cpu().numpy()
    q = q & np.isfinite(x)
    n, _l, b, _ = q.shape
    if defer:
        origin = np.zeros((n, b), "f")
        scale = np.ones_like(origin)
    else:
        rel = np.zeros(q.shape, "f")
        absolute = np.zeros_like(rel)
        stats = np.zeros((n, b, 4), "f")
    c = np.zeros((n, b, D), "f")
    gate = np.zeros((n, b, 1), "f")
    w = np.zeros((n, b), "f")
    for i, row in enumerate(layouts):
        eg, ag = (1, 1) if modes is None else modes[i]
        seen = {}
        for j, band in enumerate(row):
            mask = q[i, :, j]
            contract = CONTRACT.get(getattr(band, "quantity", None))
            if eg:
                c[i, j] = describe(band)[0] * eg
            if not ag:
                c[i, j, 42:] = 0
            g = ag if contract else 0
            gate[i, j] = g
            if not mask.any():
                continue
            if defer:
                if g:
                    origin[i, j], scale[i, j] = contract[:2]
                if not eg:
                    v = normalize(x[i, :, j], mask, 0, 1)[0]
            else:
                v, a, t = normalize(x[i, :, j], mask, *(contract[:2] if g else (0, 1)))
                rel[i, :, j] = v
                if g:
                    absolute[i, :, j] = a
                    stats[i, j] = t
            # Identity excludes GSD/PSF and all non-electromagnetic metadata.
            key = (
                (c[i, j].tobytes(), phys(band).srf.samples)
                if eg
                else (mask.tobytes(), v.tobytes())
            )
            seen.setdefault(key, []).append(j)
        if seen:
            ids = [v[0] for v in seen.values()]
            weights = (
                prior(tuple(row[j] for j in ids))
                if eg
                else np.full(len(ids), 1 / len(ids))
            )
            for mass, js in zip(weights, seen.values(), strict=True):
                w[i, js] = mass / len(js)
    if defer:
        meta = tuple(
            map(
                torch.from_numpy,
                (c, gate, w, origin.reshape(-1, 1), scale.reshape(-1, 1)),
            )
        )
        return Prepared(torch.from_numpy(x), torch.from_numpy(q), meta)
    return tuple(map(torch.from_numpy, (rel, absolute, stats, c, gate, w, q)))


def bound(z, g):
    return (
        z
        * (0.8 + 0.4 * g.sigmoid())
        / z.square().mean(-1, True).clamp_min(1e-12).sqrt()
    )


def qa_weights(q, w, c):
    p = q.float().mean(-1) * w[:, None]
    known = c[:, None, :, -1] > 0
    a = (p * known).sum(-1, True)
    b = (p * ~known).sum(-1, True)
    # If calibrated support is present, unknown bands may take at most 20%.
    factor = (0.25 * a / b.clamp_min(1e-12)).clamp_max(1.0)
    return torch.where(known | (a == 0), p, p * factor)


class Entry(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 8))
        self.absolute = nn.Linear(16, 8, bias=False)
        self.stat = nn.Linear(4, 8, bias=False)
        self.cond = nn.Sequential(nn.Linear(D + 8, 32), nn.GELU())
        self.kernel = nn.Linear(32, 8 * 16)
        self.code = nn.Linear(32, 12)
        self.mix = nn.Linear(131, 128, bias=False)
        self.gain = nn.Parameter(torch.zeros(()))

    def block(self, x, a, t, c, g, w, q):
        p = w
        f = self.local(torch.cat([x, q.float()], -1)) + g[:, None] * (
            self.absolute(a) + self.stat(t)[:, None]
        )
        # Pool per-band evidence independently of spectral mass.
        valid = q.any(-1, keepdim=True)
        h = self.cond(
            torch.cat([c, (f * valid).sum(1) / valid.sum(1).clamp_min(1)], -1)
        )
        e = c[..., :12] + self.code(h).tanh()
        hidden = f + torch.einsum(
            "nlbi,nboi->nlbo", x, self.kernel(h).reshape(*h.shape[:2], 8, 16)
        )
        mu = torch.stack([x.sum(-1), a.sum(-1) * g[:, None, :, 0]], -1) / q.sum(
            -1, True
        ).clamp_min(1)
        z = torch.cat([mu, hidden], -1) * p[..., None]
        return (
            p.sum(2, True),
            z.sum(2),
            p @ e,
            torch.einsum("nbe,nlbt->nlet", e, z),
            p.mean(1)[:, None] @ h,
        )

    def features(self, b):
        x, a, t, c, g, w, q = b
        w = qa_weights(q, w, c)
        acc = None
        for i in range(0, x.size(2), 12):
            j = slice(i, i + 12)
            args = (
                x[:, :, j],
                a[:, :, j],
                t[:, j],
                c[:, j],
                g[:, j],
                w[:, :, j],
                q[:, :, j],
            )
            out = (
                checkpoint(self.block, *args, use_reentrant=False)
                if torch.is_grad_enabled() and x.size(2) > 12
                else self.block(*args)
            )
            acc = (
                out
                if acc is None
                else tuple(u + v for u, v in zip(out, acc, strict=True))
            )
        d, z, e, ez, h = acc
        den = d.clamp_min(1e-12)
        cov = ez / den[..., None] - (e / den)[..., None] * (z / den)[:, :, None, :]
        return (
            torch.cat([torch.ones_like(d), z / den, cov.flatten(2)], -1),
            d[..., 0] > 0,
            h[:, 0] / d.mean(1).clamp_min(1e-12),
        )

    def forward(self, b):
        z, ok, c = self.features(b)
        return bound(self.mix(z), self.gain), ok, c

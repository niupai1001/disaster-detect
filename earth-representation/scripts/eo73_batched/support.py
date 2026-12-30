"""Exact common-area integrals for concentric axis-aligned raster pairs."""

import math
from functools import lru_cache

import numpy as np
import torch


@lru_cache(64)
def axis(n, pitch, m, other, step):
    count = int(min(n * pitch, m * other) / step + 1e-7)
    if not count:
        return None
    half = count * step / 2
    edges = np.unique(
        np.round(
            np.clip(
                np.concatenate(
                    [
                        (np.arange(k + 1) - k / 2) * p
                        for k, p in ((n, pitch), (m, other), (count, step))
                    ]
                ),
                -half,
                half,
            ),
            8,
        )
    )
    mid = (edges[:-1] + edges[1:]) / 2
    i, j, c = [
        torch.from_numpy(np.floor(mid / p + k / 2).astype("int64"))
        for k, p in ((n, pitch), (m, other), (count, step))
    ]
    w = torch.tensor(np.diff(edges) / step, dtype=torch.float32)
    return count, i, j, c, w


@lru_cache(64)
def layout(key):
    cut = axis(*key)
    if cut is None:
        return None
    n, i, j, c, w = cut

    def linear(idx, width):
        return (idx[:, None] * width + idx).flatten()

    cell = linear(c, n)
    return n, linear(i, key[0]), linear(j, key[2]), cell, (w[:, None] * w).flatten()


@lru_cache(384)
def geometry(key, width, side):
    # Group subcells once in raster order, independent of scene-specific QA.
    native = key[2 * side]
    pixel = layout(key)[1 + side].numpy()
    pitch = 224 // width
    pad = (224 - native) // 2
    token = ((pixel // native + pad) // pitch) * width + (pixel % native + pad) // pitch
    cell = layout(key)[3].numpy()
    unique, inverse = np.unique(cell * width**2 + token, return_inverse=True)
    return (
        torch.from_numpy(unique // width**2),
        torch.from_numpy(unique % width**2),
        torch.from_numpy(inverse.reshape(-1)),
    )


class Cells:
    def __init__(self, a, b, qa, qb, step, hidden=None):
        self.size = 0
        self.key = (a.n, a.pitch, b.n, b.pitch, step)
        cut = layout(self.key)
        if cut is None:
            return
        n, i, j, cell, area = cut
        common = qa.flatten().index_select(0, i) & qb.flatten().index_select(0, j)
        mass = area * common
        den = torch.zeros(n * n).scatter_add_(0, cell, mass)
        weights = (
            den
            if hidden is None
            else torch.zeros_like(den).scatter_add_(
                0, cell, mass * hidden.flatten().index_select(0, i)
            )
        )
        valid = (den >= 0.8 - 1e-6) & (weights > 0)
        self.ids = valid.nonzero().flatten()
        self.size = len(self.ids)
        if not self.size:
            return
        self.weight = weights[valid]
        self.remap = valid.long().cumsum(0) - 1
        self.area = torch.where(
            valid.index_select(0, cell),
            mass / den.index_select(0, cell).clamp_min(1e-12),
            0.0,
        )
        centers = torch.stack([self.ids % n, self.ids // n], 1).float() + 0.5 - n / 2
        xy = centers * step / a.pitch + a.n / 2 + (224 - a.n) // 2
        self.geo = torch.cat(
            [xy.remainder(4) / 4 - 0.5, torch.full_like(xy, math.log2(step / a.pitch))],
            1,
        )

    def _mapping(self, width, side, pixels):
        if pixels:
            data = layout(self.key)
            keep = self.area > 0
            return self.remap[data[3][keep]], data[side + 1][keep], self.area[keep]
        row, col, inverse = geometry(self.key, width, side)
        mass = torch.zeros(len(row)).scatter_add_(0, inverse, self.area)
        keep = mass > 0
        return self.remap[row[keep]], col[keep], mass[keep]

    def read(self, feat, side=0, pixels=False):
        row, col, mass = (
            self.mapping if getattr(self, "cached", False) else self._mapping
        )(feat.size(-1), side, pixels)
        row, col, mass = [
            v.to(feat.device, non_blocking=True) for v in (row, col, mass)
        ]
        values = feat.flatten(1).T.index_select(0, col)
        return values.new_zeros(self.size, len(feat)).index_add_(
            0, row, values * mass[:, None]
        )


def spacing(a, b, active, band=None, level=None, error_m=0.0):
    lower = min(v for v, on in zip(a.band_native_m, active) if on)
    size = (
        max(a.pitch, b.pitch) * (4 << level)
        if level is not None
        else max(4 * a.pitch, b.pitch, lower, b.band_native_m[band])
    )
    return math.ceil(max(size, 2 * error_m) / a.pitch) * a.pitch


@lru_cache(96)
def static_grid(n, pitch, m, other, size):
    from types import SimpleNamespace

    a = SimpleNamespace(n=n, pitch=pitch)
    b = SimpleNamespace(n=m, pitch=other)
    result = Cells(
        a,
        b,
        torch.ones(n, n, dtype=torch.bool),
        torch.ones(m, m, dtype=torch.bool),
        size,
    )
    result.cached = True
    result.mapping = lru_cache(12)(result._mapping)
    return result


def grid(fast, a, b, aq, bq, size, hidden=None):
    if fast and hidden is None and aq.all() and bq.all():
        # A shallow copy owns all step-specific tensors. Cache pure geometry only.
        from copy import copy

        base = static_grid(a.n, a.pitch, b.n, b.pitch, size)
        result = copy(base)
        result.mapping = base.mapping
        return result
    return Cells(a, b, aq, bq, size, hidden)

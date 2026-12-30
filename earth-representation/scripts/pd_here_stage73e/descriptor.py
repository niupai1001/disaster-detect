"""Separate source whitelist and full query physics."""

from functools import lru_cache

import numpy as np
import torch
from eo_unified_prediction_v1.physics import (
    T_PERIODS_DAYS,
    _extract_e_data,
    _extract_m_base,
)
from pd_here_stage73d.descriptor import query_band_vectors as raw_query
from pd_here_stage73d.descriptor import query_comparability
from torch import nn

__all__ = [
    "Axis",
    "Query",
    "entry_metadata",
    "query_band_vectors",
    "query_batch",
    "query_comparability",
]


class Axis(nn.Module):
    def __init__(self, m_dim):
        super().__init__()
        self.h = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32))
        self.film = nn.Linear(m_dim, 64)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x, m):
        gamma, beta = (0.25 * self.film(m).tanh()).chunk(2, -1)
        return ((1 + gamma) * self.h(x) + beta).tanh()


@lru_cache(4096)
def source_row(bands):
    rows = []
    for b in bands:
        fixed, _, _, known, _ = _extract_e_data(b)
        m, v, _ = _extract_m_base(b)
        rows.append(
            np.r_[
                fixed,
                m[8:17],
                v[8:17],
                known,
                float(getattr(b, "quantity", "reflectance") == "dn"),
            ]
        )
    return torch.tensor(np.stack(rows), dtype=torch.float32)


def entry_metadata(layouts, device):
    data = torch.stack([source_row(tuple(row)) for row in layouts]).to(
        device, non_blocking=True
    )
    fixed, m = data[..., :32], data[..., 32:50]
    same = (m[:, :, None] == m[:, None]).all(-1)
    return fixed, m, data[..., 50].bool(), same, data[..., 51].bool()


def query_band_vectors(bands, pitch, date=None, window=None):
    raw = raw_query(tuple(bands), pitch, date, window)
    if window and np.isfinite(window) and window > 0:
        # Exact centered box integral of each Fourier component.
        raw[:, 64:96] *= torch.tensor(np.tile(np.sinc(window / T_PERIODS_DAYS), 2))
    return raw


def query_batch(layouts, pitches, dates, windows, device):
    return torch.stack(
        [
            query_band_vectors(*args)
            for args in zip(layouts, pitches, dates, windows, strict=True)
        ]
    ).to(device, non_blocking=True)


class Query(nn.Module):
    def __init__(self):
        super().__init__()
        self.axes = nn.ModuleList(Axis(40) for _ in range(3))

    def forward(self, raw):
        m = raw[..., 96:136]
        learned = [
            axis(x, m)
            for axis, x in zip(self.axes, raw[..., :96].chunk(3, -1), strict=True)
        ]
        return torch.cat([raw, *learned], -1)

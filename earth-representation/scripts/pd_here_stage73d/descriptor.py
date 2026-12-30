"""Deterministic continuous kernel integral physical descriptor (zero learned node MLPs, static cached).

Separates:
- Source-entry descriptor `entry_desc` [N, B, 74]: E_fixed(32) + explicit mechanism m_e(20) + m_e_valid(20) + known_E(1) + conf_E(1).
  Strictly excludes S-axis, grid pitch, and T-axis so changing spatial pitch causes 0.0 shift in the source entry.
- Query descriptor `query_desc` [N, B, 148]: E_fixed(32) + S_fixed(32) + T_fixed(32) + m(20) + m_valid(20) + flags(6) + t_meta(4) + grid(2).
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch
from eo_unified_prediction_v1.physics import (
    T_PERIODS_DAYS,
    _extract_e_data,
    _extract_m_base,
    _extract_s_data,
    _parse_utc_days,
    _t_basis_points,
    mechanism,
)

ENTRY_DESC_DIM = 74
QUERY_BAND_DIM = 148
MASK_KEYS = ("E", "M")


@lru_cache(maxsize=8192)
def _band_static(band):
    """Cache deterministic continuous integrals (E_fixed, S_fixed) and explicit mechanism vector."""
    e_fixed, _, _, known_e, conf_e = _extract_e_data(band)
    s_fixed, _, _, known_s, conf_s = _extract_s_data(band)
    m_vec, m_val, illum_from_e = _extract_m_base(band)

    # Entry mechanism strictly excludes S-derived confidence (slot 18)
    m_e = m_vec.copy()
    m_e_val = m_val.copy()
    m_e[18] = 0.0
    m_e_val[18] = False

    # Query mechanism includes slot 18 = conf_S when S is known
    m_q = m_vec.copy()
    m_q_val = m_val.copy()
    if known_s > 0.0:
        m_q[18] = conf_s
        m_q_val[18] = True

    entry_vec = np.concatenate(
        [
            e_fixed,
            m_e,
            m_e_val.astype(np.float32),
            np.array([known_e, conf_e], dtype=np.float32),
        ],
        axis=0,
    )
    assert entry_vec.shape == (ENTRY_DESC_DIM,)
    return (
        entry_vec,
        e_fixed,
        s_fixed,
        m_q,
        m_q_val,
        float(known_e),
        float(conf_e),
        float(known_s),
        float(conf_s),
        bool(illum_from_e),
        mechanism(band),
    )


@lru_cache(maxsize=4096)
def _entry_layout_row(bands: tuple):
    rows = [_band_static(b) for b in bands]
    vec = np.stack([r[0] for r in rows], axis=0)  # [B, 74]
    e_fix = np.stack([r[1] for r in rows], axis=0)  # [B, 32]
    known_e = np.array([r[5] > 0.5 for r in rows], dtype=np.bool_)
    illum_dep = np.array([r[9] for r in rows], dtype=np.bool_)
    mechs = tuple(r[10] for r in rows)
    same_mech = np.array(
        [[(a is not None and a == b) for b in mechs] for a in mechs], dtype=np.bool_
    )
    return (
        torch.from_numpy(vec),
        torch.from_numpy(e_fix),
        torch.from_numpy(known_e),
        torch.from_numpy(illum_dep),
        torch.from_numpy(same_mech),
    )


def entry_metadata(layouts, device):
    """Return cached (entry_vec[N,B,74], e_fix[N,B,32], known_e[N,B], illum_dep[N,B], same_mech[N,B,B])."""
    items = [_entry_layout_row(tuple(row)) for row in layouts]
    return tuple(torch.stack(col, 0).to(device, non_blocking=True) for col in zip(*items))


@lru_cache(maxsize=4096)
def _query_layout_static(bands: tuple):
    rows = [_band_static(b) for b in bands]
    e_fix = np.stack([r[1] for r in rows], axis=0)
    s_fix = np.stack([r[2] for r in rows], axis=0)
    m_q = np.stack([r[3] for r in rows], axis=0)
    m_q_val = np.stack([r[4].astype(np.float32) for r in rows], axis=0)
    ke = np.array([r[5] for r in rows], dtype=np.float32)
    ce = np.array([r[6] for r in rows], dtype=np.float32)
    ks = np.array([r[7] for r in rows], dtype=np.float32)
    cs = np.array([r[8] for r in rows], dtype=np.float32)
    return e_fix, s_fix, m_q, m_q_val, ke, ce, ks, cs


def query_band_vectors(bands: tuple, pitch: float, date: str | None = None, window: float | None = None) -> torch.Tensor:
    """Build deterministic [B, 148] query descriptor for one view on CPU."""
    e_fix, s_fix, m_q, m_q_val, ke, ce, ks, cs = _query_layout_static(tuple(bands))
    b = len(bands)
    t_fix = np.zeros((b, 32), dtype=np.float32)
    kt = np.zeros(b, dtype=np.float32)
    ct = np.zeros(b, dtype=np.float32)
    t_meta = np.zeros((b, 4), dtype=np.float32)

    d_val = _parse_utc_days(date)
    if d_val is not None:
        phi = _t_basis_points(np.array([d_val], dtype=np.float64), T_PERIODS_DAYS)[0].astype(np.float32)
        t_fix[:] = phi
        kt[:] = 1.0
        win_ok = window is not None and np.isfinite(window) and float(window) > 0.0
        ct[:] = 0.85 if win_ok else 1.0
        if win_ok:
            t_meta[:, 0] = math.log1p(float(window))
            t_meta[:, 2] = 1.0

    p_val = float(pitch) if (pitch is not None and np.isfinite(pitch) and float(pitch) > 0.0) else 0.0
    g_log = math.log1p(p_val) if p_val > 0.0 else 0.0
    grid = np.full((b, 2), g_log, dtype=np.float32)
    flags = np.stack([ke, ks, kt, ce, cs, ct], axis=-1)  # [B, 6]

    out = np.concatenate([e_fix, s_fix, t_fix, m_q, m_q_val, flags, t_meta, grid], axis=-1)
    assert out.shape == (b, QUERY_BAND_DIM)
    return torch.from_numpy(out)


def query_batch(layouts, pitches, dates=None, windows=None, device="cpu") -> torch.Tensor:
    """Build [N, B, 148] query descriptors."""
    n = len(layouts)
    ds = [None] * n if dates is None else dates
    ws = [None] * n if windows is None else windows
    rows = [query_band_vectors(tuple(b), p, d, w) for b, p, d, w in zip(layouts, pitches, ds, ws)]
    return torch.stack(rows, 0).to(device, non_blocking=True)


def query_comparability(left_bands, right_bands, dt_ok: bool, device) -> torch.Tensor:
    """Return bool [3, Bt, Bs] comparability matrix for E, S, T."""
    ml = [mechanism(b) for b in left_bands]
    mr = [mechanism(b) for b in right_bands]
    el = [_band_static(b)[5] > 0.5 for b in left_bands]
    er = [_band_static(b)[5] > 0.5 for b in right_bands]
    sl = [_band_static(b)[7] > 0.5 for b in left_bands]
    sr = [_band_static(b)[7] > 0.5 for b in right_bands]

    bs, bt = len(left_bands), len(right_bands)
    comp = np.zeros((3, bt, bs), dtype=np.bool_)
    for i in range(bt):
        for j in range(bs):
            comp[0, i, j] = er[i] and el[j] and (mr[i] is not None) and (mr[i] == ml[j])
            comp[1, i, j] = sr[i] and sl[j]
            comp[2, i, j] = bool(dt_ok)
    return torch.from_numpy(comp).to(device, non_blocking=True)


def sample_entry_mask(n: int, b: int, device, generator: torch.Generator | None = None):
    """Sample source-entry metadata & calibration gate augmentation (70% full, 15% partial, 10% blind, 5% decay).

    Returns:
        keep_e: bool [N, B], keep_m: bool [N, B], g: float32 [N, B] in [0, 1].
    """
    rand_dev = generator.device if generator is not None else device
    u = torch.rand((n,), device=rand_dev, generator=generator)
    coin = torch.rand((n,), device=rand_dev, generator=generator)
    decay_v = torch.rand((n,), device=rand_dev, generator=generator)
    if rand_dev != device:
        u, coin, decay_v = u.to(device), coin.to(device), decay_v.to(device)

    partial = (u >= 0.70) & (u < 0.85)
    blind = (u >= 0.85) & (u < 0.95)
    decay = u >= 0.95

    # In partial mode, hide either E or M with 50/50 probability
    keep_e = (~blind) & ~(partial & (coin < 0.5))
    keep_m = (~blind) & ~(partial & (coin >= 0.5))
    g = torch.ones((n,), dtype=torch.float32, device=device)
    g = torch.where(~keep_m | blind, torch.zeros_like(g), g)
    g = torch.where(decay, decay_v.float(), g)

    return (
        keep_e[:, None].expand(n, b).clone(),
        keep_m[:, None].expand(n, b).clone(),
        g[:, None].expand(n, b).clone(),
    )


def apply_entry_mask(entry_vec, e_fix, known_e, illum_dep, keep_e, keep_m):
    """Apply (keep_e, keep_m) masks to entry_vec[N,B,74] without leaking masked E through radiance illumination."""
    ke_f = keep_e.float()
    km_f = keep_m.float()
    v = entry_vec.clone()
    v[..., 0:32] *= ke_f[..., None]
    # Clear slot 1 (external_illumination) if derived from E and E is masked
    clear_s1 = illum_dep & (~keep_e)
    v[..., 32 + 1] = torch.where(clear_s1, torch.zeros_like(v[..., 33]), v[..., 33])
    v[..., 52 + 1] = torch.where(clear_s1, torch.zeros_like(v[..., 53]), v[..., 53])
    # Mask mechanism vector [32:52] and validity [52:72]
    v[..., 32:72] *= km_f[..., None]
    # Mask known_E [72] and conf_E [73]
    v[..., 72:74] *= ke_f[..., None]
    return v, e_fix * ke_f[..., None], known_e & keep_e

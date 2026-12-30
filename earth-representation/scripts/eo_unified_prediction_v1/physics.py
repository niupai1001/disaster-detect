"""Unified physical observation descriptor (Section 3) and metadata masking (Section 5.2).

Output layout of ``Descriptor.forward`` -> ``p[N, B, 200]`` (Section 6.1):
    [0:32]    E_fixed  (16 sin, 16 cos on u = ln(lambda / 1 um), periods geomspace(0.01, 40, 16))
    [32:64]   E_learn  (mechanism-modulated learned spectral basis)
    [64:96]   S_fixed  (4 dirs 0/45/90/135 deg x 8 periods geomspace(1, 8192, 8) m, cos)
    [96:128]  S_learn  (mechanism-modulated learned spatial basis with signed asinh(r / 1m))
    [128:160] T_fixed  (16 sin, 16 cos on UTC days since 2000-01-01; zero when date is None)
    [160:192] T_learn  (window/composite-modulated learned temporal basis; zero when date is None)
    [192:195] known    [known_E, known_S, known_T] in {0.0, 1.0}
    [195:198] conf     [conf_E, conf_S, conf_T] in [0.0, 1.0]
    [198:200] grid     [log1p(dx_m), log1p(dy_m)] (0.0 when masked or pitch <= 0)
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from pd_here_vnext.measurement import phys
from torch import nn

MASK_KEYS: tuple[str, ...] = ("E", "S", "T", "M", "grid")

# Fixed basis periods (Section 3.2).
E_PERIODS: np.ndarray = np.geomspace(0.01, 40.0, 16).astype(np.float64)
E_PERIODS_V2: np.ndarray = np.geomspace(0.02, 40.0, 8).astype(np.float64)
S_ANGLES_RAD: np.ndarray = np.deg2rad(
    np.array([0.0, 45.0, 90.0, 135.0], dtype=np.float64)
)
S_DIRS: np.ndarray = np.stack(
    [np.cos(S_ANGLES_RAD), np.sin(S_ANGLES_RAD)], axis=-1
)  # [4, 2]
S_PERIODS: np.ndarray = np.geomspace(1.0, 8192.0, 8).astype(np.float64)
S_PERIODS_V2: np.ndarray = np.geomspace(1.0, 8192.0, 7).astype(np.float64)
EPOCH_V2_UTC = datetime(2020, 1, 1, tzinfo=UTC)
T_MULTIYEAR_V2: np.ndarray = np.array([2.0, 4.0, 10.0, 20.0], dtype=np.float64)

# 16 EO temporal periods in days: revisit (1-16d), exact tropical-year harmonics, multi-year (2-32y).
TROPICAL_YEAR_DAYS: float = 365.2425
T_PERIODS_DAYS: np.ndarray = np.array(
    [
        1.0,
        2.0,
        4.0,
        8.0,
        16.0,
        TROPICAL_YEAR_DAYS / 12.0,
        TROPICAL_YEAR_DAYS / 6.0,
        TROPICAL_YEAR_DAYS / 4.0,
        TROPICAL_YEAR_DAYS / 3.0,
        TROPICAL_YEAR_DAYS / 2.0,
        TROPICAL_YEAR_DAYS,
        2.0 * TROPICAL_YEAR_DAYS,
        4.0 * TROPICAL_YEAR_DAYS,
        8.0 * TROPICAL_YEAR_DAYS,
        16.0 * TROPICAL_YEAR_DAYS,
        32.0 * TROPICAL_YEAR_DAYS,
    ],
    dtype=np.float64,
)

EPOCH_UTC = datetime(2000, 1, 1, tzinfo=UTC)
SPEED_OF_LIGHT_UM_HZ = 2.99792458e14

_UNIT_UM = {"nm": 1e-3, "um": 1.0, "µm": 1.0, "μm": 1.0, "m": 1e6, "cm": 1e4, "mm": 1e3}
_UNIT_HZ = {"hz": 1.0, "khz": 1e3, "mhz": 1e6, "ghz": 1e9, "thz": 1e12}
_UNIT_M = {"m": 1.0, "cm": 0.01, "mm": 0.001, "km": 1000.0}
_UNIT_CYCLES_M = {"cycles/m": 1.0, "cycles/km": 1e-3, "cycles/mm": 1e3}

_FWHM_TO_SIGMA = 1.0 / 2.355
_MIN_WAVELENGTH_UM = 1e-6


# Precomputed 8x4 deterministic stratified 2D templates for continuous spatial kernels (Section 3.2).
def _build_polar_gaussian_8x4() -> tuple[np.ndarray, np.ndarray]:
    angles = 2.0 * np.pi * (np.arange(8, dtype=np.float64) + 0.5) / 8.0
    q_r = (np.arange(4, dtype=np.float64) + 0.5) / 4.0
    radii = np.sqrt(-2.0 * np.log(1.0 - q_r))
    pts = np.stack(
        [
            (radii[:, None] * np.cos(angles[None, :])).reshape(-1),
            (radii[:, None] * np.sin(angles[None, :])).reshape(-1),
        ],
        axis=-1,
    )
    w = np.full(32, 1.0 / 32.0, dtype=np.float64)
    return pts, w


def _build_rect_square_8x4() -> tuple[np.ndarray, np.ndarray]:
    # 4 equal-area concentric square rings x 8 equal-area perimeter sectors on [-0.5, 0.5]^2.
    # Preserves D4 symmetry (x<->y and sign flips) with exact zero mean and uniform weight 1/32.
    q_r = (np.arange(4, dtype=np.float64) + 0.5) / 4.0
    s = 0.5 * np.sqrt(q_r)
    pts_list = []
    for r in s:
        h = 0.5 * r
        pts_list.extend(
            [
                (r, -h),
                (r, h),
                (-r, -h),
                (-r, h),
                (-h, r),
                (h, r),
                (-h, -r),
                (h, -r),
            ]
        )
    pts = np.asarray(pts_list, dtype=np.float64)
    w = np.full(32, 1.0 / 32.0, dtype=np.float64)
    return pts, w


_GAUSS_2D_PTS, _GAUSS_2D_W = _build_polar_gaussian_8x4()
_RECT_2D_PTS, _RECT_2D_W = _build_rect_square_8x4()


def _e_basis_points_p(u: np.ndarray, periods: np.ndarray) -> np.ndarray:
    """Evaluate fixed E basis [..., 2*K] = [sin(2*pi*u/p), cos(2*pi*u/p)] at log-wavelength u."""
    phase = (2.0 * np.pi) * u[..., None] / periods
    return np.concatenate([np.sin(phase), np.cos(phase)], axis=-1)


def _e_basis_points(u: np.ndarray) -> np.ndarray:
    """Evaluate fixed E basis [..., 32] = [sin(2*pi*u/p), cos(2*pi*u/p)] at log-wavelength u."""
    return _e_basis_points_p(u, E_PERIODS)


def _s_basis_points_p(r: np.ndarray, periods: np.ndarray) -> np.ndarray:
    """Evaluate fixed S basis [..., 4*K] = cos(2*pi*(d^T r)/p) at 2D ground offsets r in meters."""
    proj = r @ S_DIRS.T  # [..., 4]
    phase = (2.0 * np.pi) * proj[..., None] / periods  # [..., 4, K]
    return np.cos(phase).reshape(*r.shape[:-1], 4 * len(periods))


def _s_basis_points(r: np.ndarray) -> np.ndarray:
    """Evaluate fixed S basis [..., 32] = cos(2*pi*(d^T r)/p) at 2D ground offsets r in meters."""
    return _s_basis_points_p(r, S_PERIODS)


def _t_basis_points(days: np.ndarray, periods: np.ndarray) -> np.ndarray:
    """Evaluate fixed T basis [..., 32] = [sin(2*pi*d/p), cos(2*pi*d/p)] at UTC days since 2000-01-01."""
    phase = (2.0 * np.pi) * days[..., None] / periods
    return np.concatenate([np.sin(phase), np.cos(phase)], axis=-1)


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _trunc_gauss_quantiles(
    center: float, sigma: float, lo: float, hi: float, n_pts: int
) -> np.ndarray:
    p_lo = _normal_cdf((lo - center) / sigma)
    p_hi = _normal_cdf((hi - center) / sigma)
    if not (p_hi > p_lo):
        return np.full(n_pts, max(center, lo), dtype=np.float64)
    q = p_lo + (p_hi - p_lo) * (np.arange(n_pts, dtype=np.float64) + 0.5) / float(n_pts)
    q_t = torch.from_numpy(np.clip(q, 1e-12, 1.0 - 1e-12))
    z = torch.special.ndtri(q_t).numpy()
    return np.clip(center + sigma * z, lo, hi)


def _discrete_quantiles_from_cdf(
    u: np.ndarray, w: np.ndarray, n_pts: int = 32
) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(u)
    u_s = u[order]
    w_s = w[order]
    cdf = np.cumsum(w_s)
    cdf[-1] = 1.0
    targets = (np.arange(n_pts, dtype=np.float64) + 0.5) / float(n_pts)
    idx = np.searchsorted(cdf, targets, side="left")
    idx = np.clip(idx, 0, len(u_s) - 1)
    return u_s[idx], np.full(n_pts, 1.0 / float(n_pts), dtype=np.float64)


def _is_trapezoidal_grid(x: np.ndarray, weight: np.ndarray) -> bool:
    """Detect whether sample weights match trapezoidal cell widths on a sorted 1D coordinate grid."""
    if len(x) < 3 or not np.all(np.diff(x) > 0):
        return False
    dx = np.diff(x) * 0.5
    trap = np.empty_like(x)
    trap[0] = dx[0]
    trap[-1] = dx[-1]
    trap[1:-1] = dx[:-1] + dx[1:]
    ratio = weight / np.maximum(trap, 1e-30)
    med = float(np.median(ratio))
    if med <= 0.0:
        return False
    return bool(np.allclose(ratio / med, 1.0, rtol=0.25, atol=0.05))


def _integrate_srf_samples(
    x_raw: np.ndarray, resp: np.ndarray, weight: np.ndarray, unit: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate sampled SRF in original wavelength or frequency domain, with anti-aliasing refinement."""
    u_key = unit.strip()
    is_freq = u_key.lower() in _UNIT_HZ
    if is_freq:
        scale_hz = _UNIT_HZ[u_key.lower()]
        coord = x_raw * scale_hz
        ok_coord = (
            (coord > 0) & np.isfinite(coord) & np.isfinite(resp) & np.isfinite(weight)
        )
        coord = coord[ok_coord]
        resp_c = np.clip(resp[ok_coord], 0.0, None)
        w_raw = np.clip(weight[ok_coord], 0.0, None)
        wave_um = SPEED_OF_LIGHT_UM_HZ / coord
    else:
        if u_key not in _UNIT_UM:
            raise ValueError(f"Unsupported spectral unit: {unit!r}")
        scale_um = _UNIT_UM[u_key]
        coord = x_raw * scale_um
        ok_coord = (
            (coord > 0) & np.isfinite(coord) & np.isfinite(resp) & np.isfinite(weight)
        )
        coord = coord[ok_coord]
        resp_c = np.clip(resp[ok_coord], 0.0, None)
        w_raw = np.clip(weight[ok_coord], 0.0, None)
        wave_um = coord

    mass = resp_c * w_raw
    active = mass > 0
    if not np.any(active):
        return (
            np.zeros(32, dtype=np.float64),
            np.zeros((1, 32), dtype=np.float64),
            np.zeros(1, dtype=np.float64),
        )

    w_act = mass[active] / mass[active].sum()
    u_act = np.log(wave_um[active])

    # Fixed basis: use exact discrete weights; refine piecewise-linearly if a continuous SRF grid aliases.
    e_fixed = w_act @ _e_basis_points(u_act)
    if _is_trapezoidal_grid(coord, w_raw):
        u_all = np.log(wave_um)
        du = np.abs(np.diff(u_all))
        seg_active = (resp_c[:-1] > 0) | (resp_c[1:] > 0)
        max_du = float(du[seg_active].max()) if np.any(seg_active) else 0.0
        if max_du > E_PERIODS[0] / 4.0:
            # Subdivide coarse active segments in the original coordinate grid (no re-weighting in u).
            xs = [coord[0]]
            rs = [resp_c[0]]
            for i in range(len(coord) - 1):
                if seg_active[i] and du[i] > E_PERIODS[0] / 8.0:
                    nsub = min(32, math.ceil(du[i] / (E_PERIODS[0] / 8.0)))
                    for k in range(1, nsub):
                        t = k / float(nsub)
                        xs.append(coord[i] + t * (coord[i + 1] - coord[i]))
                        rs.append(resp_c[i] + t * (resp_c[i + 1] - resp_c[i]))
                xs.append(coord[i + 1])
                rs.append(resp_c[i + 1])
            xs_arr = np.asarray(xs, dtype=np.float64)
            rs_arr = np.asarray(rs, dtype=np.float64)
            dx = np.diff(xs_arr) * 0.5
            trap = np.empty_like(xs_arr)
            trap[0] = dx[0]
            trap[-1] = dx[-1]
            trap[1:-1] = dx[:-1] + dx[1:]
            m_ref = np.clip(rs_arr, 0.0, None) * trap
            act_ref = m_ref > 0
            if np.any(act_ref):
                w_ref = m_ref[act_ref] / m_ref[act_ref].sum()
                w_um_ref = (
                    SPEED_OF_LIGHT_UM_HZ / xs_arr[act_ref]
                    if is_freq
                    else xs_arr[act_ref]
                )
                e_fixed = w_ref @ _e_basis_points(np.log(w_um_ref))

    # Nodes for learnable basis: keep all active nodes up to 64, else 32 deterministic CDF quantiles.
    if len(u_act) <= 64:
        u_nodes, w_nodes = u_act, w_act
    else:
        u_nodes, w_nodes = _discrete_quantiles_from_cdf(u_act, w_act, 32)
    return e_fixed, _e_basis_points(u_nodes), w_nodes


def _integrate_rect_e(
    lo: float, hi: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact analytical integral of fixed E basis over uniform wavelength [lo, hi] + 32 quantile nodes."""
    if not (hi > lo):
        u0 = np.array([math.log(max(lo, _MIN_WAVELENGTH_UM))], dtype=np.float64)
        w0 = np.array([1.0], dtype=np.float64)
        phi0 = _e_basis_points(u0)
        return phi0[0], phi0, w0
    omega = (2.0 * np.pi) / E_PERIODS
    u1, u2 = math.log(lo), math.log(hi)
    # (1 / (hi - lo)) * integral_{lo}^{hi} exp(i * omega * ln(lam)) dlam
    val = (hi * np.exp(1j * omega * u2) - lo * np.exp(1j * omega * u1)) / (
        (hi - lo) * (1.0 + 1j * omega)
    )
    e_fixed = np.concatenate([val.imag, val.real], axis=-1)
    lam_q = lo + (hi - lo) * (np.arange(32, dtype=np.float64) + 0.5) / 32.0
    w_q = np.full(32, 1.0 / 32.0, dtype=np.float64)
    return e_fixed, _e_basis_points(np.log(lam_q)), w_q


def _integrate_gauss_e(
    center: float, fwhm: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Truncated Gaussian (+-4 sigma, clipped > 0) with adaptive anti-aliased fixed integral + 32 quantiles."""
    sigma = fwhm * _FWHM_TO_SIGMA
    lo = max(_MIN_WAVELENGTH_UM, center - 4.0 * sigma)
    hi = center + 4.0 * sigma
    lam_32 = _trunc_gauss_quantiles(center, sigma, lo, hi, 32)
    w_32 = np.full(32, 1.0 / 32.0, dtype=np.float64)
    phi_32 = _e_basis_points(np.log(lam_32))

    # Uniform midpoint quadrature in original wavelength domain avoids tail aliasing of quantiles.
    def _gauss_mid(n_pts: int) -> np.ndarray:
        lam = lo + (hi - lo) * (np.arange(n_pts, dtype=np.float64) + 0.5) / float(n_pts)
        z = (lam - center) / sigma
        w = np.exp(-0.5 * z * z)
        w = w / w.sum()
        return w @ _e_basis_points(np.log(lam))

    du_span = math.log(hi / lo)
    n_start = max(
        64,
        min(4096, 1 << math.ceil(math.log2(max(64.0, 16.0 * du_span / E_PERIODS[0])))),
    )
    prev = _gauss_mid(n_start)
    e_fixed = prev
    n_q = n_start * 2
    converged = False
    while n_q <= 8192:
        cur = _gauss_mid(n_q)
        diff = np.abs(cur - prev)
        e_fixed = cur
        if float(diff.max()) < 1e-5:
            converged = True
            break
        prev = cur
        n_q *= 2
    if not converged:
        sin_err = np.abs(e_fixed[:16] - prev[:16])
        cos_err = np.abs(e_fixed[16:] - prev[16:])
        aliased = np.maximum(sin_err, cos_err) > 1e-2
        if np.any(aliased):
            e_fixed = e_fixed.copy()
            e_fixed[:16][aliased] = 0.0
            e_fixed[16:][aliased] = 0.0
    return e_fixed, phi_32, w_32


def _extract_e_data(band) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    p = phys(band)
    srf = getattr(p, "srf", None)
    if srf is not None and getattr(srf, "samples", ()):
        arr = np.asarray(srf.samples, dtype=np.float64)
        e_fixed, node_phi0, node_w = _integrate_srf_samples(
            arr[:, 0], arr[:, 2], arr[:, 3], srf.unit
        )
        if node_w.sum() > 0:
            conf = 1.0 if getattr(srf, "status", "") == "observed" else 0.85
            return (
                e_fixed.astype(np.float32),
                node_phi0.astype(np.float32),
                node_w.astype(np.float32),
                1.0,
                conf,
            )

    center_attr = getattr(p, "center", None)
    if center_attr is not None and getattr(center_attr, "summary", ()):
        c_unit = center_attr.unit.strip()
        if c_unit.lower() in _UNIT_HZ:
            c_val = SPEED_OF_LIGHT_UM_HZ / (
                float(center_attr.summary[0]) * _UNIT_HZ[c_unit.lower()]
            )
        else:
            c_val = float(center_attr.summary[0]) * _UNIT_UM[c_unit]
        if np.isfinite(c_val) and c_val > 0.0:
            bw_attr = getattr(p, "bandwidth", None)
            if bw_attr is not None and getattr(bw_attr, "summary", ()):
                bw_unit = bw_attr.unit.strip()
                if bw_unit.lower() in _UNIT_HZ and c_unit.lower() in _UNIT_HZ:
                    f0 = float(center_attr.summary[0]) * _UNIT_HZ[c_unit.lower()]
                    df = float(bw_attr.summary[0]) * _UNIT_HZ[bw_unit.lower()]
                    bw_val = SPEED_OF_LIGHT_UM_HZ * df / max(f0 * f0, 1e-30)
                else:
                    bw_val = float(bw_attr.summary[0]) * _UNIT_UM[bw_unit]
                if np.isfinite(bw_val) and bw_val > 0.0:
                    src_str = str(getattr(bw_attr, "source", "")).lower()
                    is_rect = (
                        getattr(band, "srf_shape", None)
                        in ("rect", "rectangular", "box", "boxcar")
                        or "rect" in src_str
                        or "box" in src_str
                    )
                    if is_rect:
                        lo = max(_MIN_WAVELENGTH_UM, c_val - 0.5 * bw_val)
                        hi = c_val + 0.5 * bw_val
                        e_fixed, node_phi0, node_w = _integrate_rect_e(lo, hi)
                    else:
                        e_fixed, node_phi0, node_w = _integrate_gauss_e(c_val, bw_val)
                    both_obs = (
                        getattr(center_attr, "status", "") == "observed"
                        and getattr(bw_attr, "status", "") == "observed"
                    )
                    conf = 0.8 if both_obs else 0.7
                    return (
                        e_fixed.astype(np.float32),
                        node_phi0.astype(np.float32),
                        node_w.astype(np.float32),
                        1.0,
                        conf,
                    )
            # Center only: Dirac point, unknown bandwidth -> reduced confidence.
            u0 = np.array([math.log(c_val)], dtype=np.float64)
            phi0 = _e_basis_points(u0)
            w0 = np.array([1.0], dtype=np.float64)
            return (
                phi0[0].astype(np.float32),
                phi0.astype(np.float32),
                w0.astype(np.float32),
                1.0,
                0.5,
            )

    return (
        np.zeros(32, dtype=np.float32),
        np.zeros((1, 32), dtype=np.float32),
        np.zeros(1, dtype=np.float32),
        0.0,
        0.0,
    )


def _s_node_features(r_xy: np.ndarray) -> np.ndarray:
    """Build 34-dim S node input: fixed basis [32] + signed asinh(r / 1m) [2]."""
    phi0 = _s_basis_points(r_xy)
    return np.concatenate([phi0, np.arcsinh(r_xy)], axis=-1)


def _integrate_gauss_s(
    sigma_x: float, sigma_y: float, angle_rad: float = 0.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ca, sa = math.cos(angle_rad), math.sin(angle_rad)
    # Analytical 2D Gaussian integral for cos(2*pi*(d^T r)/p).
    kx = (2.0 * np.pi) * S_DIRS[:, 0:1] / S_PERIODS[None, :]  # [4, 8]
    ky = (2.0 * np.pi) * S_DIRS[:, 1:2] / S_PERIODS[None, :]  # [4, 8]
    kxp = kx * ca + ky * sa
    kyp = -kx * sa + ky * ca
    s_fixed = np.exp(-0.5 * ((kxp * sigma_x) ** 2 + (kyp * sigma_y) ** 2)).reshape(32)

    # 8x4 stratified polar-Gaussian points rotated by angle_rad.
    lx = _GAUSS_2D_PTS[:, 0] * sigma_x
    ly = _GAUSS_2D_PTS[:, 1] * sigma_y
    r_xy = np.stack([lx * ca - ly * sa, lx * sa + ly * ca], axis=-1)
    return s_fixed, _s_node_features(r_xy), _GAUSS_2D_W.copy()


def _integrate_rect_s(
    gx: float, gy: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Exact analytical integral of cos(2*pi*(dx*x + dy*y)/p) over [-gx/2, gx/2] x [-gy/2, gy/2].
    arg_x = S_DIRS[:, 0:1] * gx / S_PERIODS[None, :]
    arg_y = S_DIRS[:, 1:2] * gy / S_PERIODS[None, :]
    s_fixed = (np.sinc(arg_x) * np.sinc(arg_y)).reshape(32)

    r_xy = np.stack([_RECT_2D_PTS[:, 0] * gx, _RECT_2D_PTS[:, 1] * gy], axis=-1)
    return s_fixed, _s_node_features(r_xy), _RECT_2D_W.copy()


def _extract_s_data(band) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    p = phys(band)

    # Priority 1: effective PSF (discrete samples or Gaussian summary).
    psf = getattr(p, "psf", None)
    if psf is not None and getattr(psf, "status", "missing") in (
        "observed",
        "estimated",
    ):
        u_scale = _UNIT_M[psf.unit.strip()]
        conf = 1.0 if psf.status == "observed" else 0.85
        if getattr(psf, "samples", ()):
            arr = np.asarray(psf.samples, dtype=np.float64)
            r_xy = arr[:, :2] * u_scale
            mass = np.clip(arr[:, 2], 0.0, None) * np.clip(arr[:, 3], 0.0, None)
            ok = (mass > 0) & np.all(np.isfinite(r_xy), axis=-1) & np.isfinite(mass)
            if np.any(ok):
                r_ok = r_xy[ok]
                w_ok = mass[ok] / mass[ok].sum()
                s_fixed = w_ok @ _s_basis_points(r_ok)
                if len(w_ok) > 64:
                    # Keep top-64 highest-mass PSF samples deterministically for bounded learned cost.
                    top = np.argsort(-w_ok, kind="stable")[:64]
                    r_nodes = r_ok[top]
                    w_nodes = w_ok[top] / w_ok[top].sum()
                else:
                    r_nodes, w_nodes = r_ok, w_ok
                return (
                    s_fixed.astype(np.float32),
                    _s_node_features(r_nodes).astype(np.float32),
                    w_nodes.astype(np.float32),
                    1.0,
                    conf,
                )
        if getattr(psf, "summary", ()):
            summ = psf.summary
            sx = float(summ[0]) * u_scale
            sy = float(summ[1]) * u_scale if len(summ) >= 2 else sx
            ang = float(summ[2]) if len(summ) >= 3 else 0.0
            if np.isfinite(sx) and np.isfinite(sy) and sx > 0.0 and sy > 0.0:
                s_fixed, node_feat, node_w = _integrate_gauss_s(sx, sy, ang)
                return (
                    s_fixed.astype(np.float32),
                    node_feat.astype(np.float32),
                    node_w.astype(np.float32),
                    1.0,
                    conf,
                )

    # Priority 2: MTF50 (only when PSF absent and Gaussian MTF model is valid; never double-count PSF).
    mtf = getattr(p, "mtf", None)
    if (
        mtf is not None
        and getattr(mtf, "status", "missing")
        in (
            "observed",
            "estimated",
        )
        and len(getattr(mtf, "summary", ()) or ()) >= 2
    ):
        m_unit = mtf.unit.strip()
        src_str = str(getattr(mtf, "source", "")).lower()
        is_gauss_mtf = (
            "non_gauss" not in src_str
            and "nongauss" not in src_str
            and "gauss" in src_str
        )
        if is_gauss_mtf and m_unit in _UNIT_CYCLES_M:
            freq = float(mtf.summary[0]) * _UNIT_CYCLES_M[m_unit]
            resp = float(mtf.summary[1])
            ang = float(mtf.summary[2]) if len(mtf.summary) >= 3 else 0.0
            if np.isfinite(freq) and freq > 0.0 and 0.0 < resp < 1.0:
                # For MTF50 (resp=0.5): sigma = sqrt(ln 2) / (sqrt(2) * pi * f50).
                sigma = math.sqrt(-math.log(resp)) / (math.sqrt(2.0) * math.pi * freq)
                conf = 0.75 if mtf.status == "observed" else 0.65
                s_fixed, node_feat, node_w = _integrate_gauss_s(sigma, sigma, ang)
                return (
                    s_fixed.astype(np.float32),
                    node_feat.astype(np.float32),
                    node_w.astype(np.float32),
                    1.0,
                    conf,
                )
    # Priority 3: native pixel rectangular support (GSD) with reduced confidence.
    gsd = getattr(p, "gsd", None)
    if gsd is not None and getattr(gsd, "summary", ()):
        g_scale = _UNIT_M[gsd.unit.strip()]
        gx = float(gsd.summary[0]) * g_scale
        gy = float(gsd.summary[1]) * g_scale if len(gsd.summary) >= 2 else gx
        if np.isfinite(gx) and np.isfinite(gy) and gx > 0.0 and gy > 0.0:
            conf = 0.5 if getattr(gsd, "status", "") == "observed" else 0.4
            s_fixed, node_feat, node_w = _integrate_rect_s(gx, gy)
            return (
                s_fixed.astype(np.float32),
                node_feat.astype(np.float32),
                node_w.astype(np.float32),
                1.0,
                conf,
            )

    return (
        np.zeros(32, dtype=np.float32),
        np.zeros((1, 34), dtype=np.float32),
        np.zeros(1, dtype=np.float32),
        0.0,
        0.0,
    )


def _normalize_pol(pol) -> tuple[str | float | None, tuple[float, float] | None]:
    if pol is None:
        return None, None
    if isinstance(pol, str):
        key = pol.strip().upper()
        table = {
            "H": (1.0, 0.0),  # alpha = 0 deg -> (cos 0, sin 0)
            "V": (-1.0, 0.0),  # alpha = 90 deg -> (cos 180, sin 180)
            "D": (0.0, 1.0),  # alpha = 45 deg
            "A": (0.0, -1.0),  # alpha = 135 deg
        }
        if key in table:
            return key, table[key]
        return None, None
    if isinstance(pol, (int, float)) and np.isfinite(pol):
        ang = float(pol) % math.pi
        return round(ang, 6), (math.cos(2.0 * ang), math.sin(2.0 * ang))
    return None, None


def _center_um_if_known(band) -> float | None:
    p = phys(band)
    c = getattr(p, "center", None)
    if c is not None and getattr(c, "summary", ()):
        u = c.unit.strip()
        if u in _UNIT_UM:
            val = float(c.summary[0]) * _UNIT_UM[u]
            if np.isfinite(val) and val > 0:
                return val
        elif u.lower() in _UNIT_HZ:
            f = float(c.summary[0]) * _UNIT_HZ[u.lower()]
            if np.isfinite(f) and f > 0:
                return SPEED_OF_LIGHT_UM_HZ / f
    return None


def _infer_active_and_illum(
    band, quantity: str | None, allow_wavelength: bool = True
) -> tuple[bool | None, bool | None]:
    explicit_active = getattr(band, "active_emission", None)
    explicit_illum = getattr(band, "external_illumination", None)
    if explicit_active is not None or explicit_illum is not None:
        return (
            None if explicit_active is None else bool(explicit_active),
            None if explicit_illum is None else bool(explicit_illum),
        )
    if quantity in ("gamma0", "sigma0", "beta0", "backscatter"):
        return True, False
    if quantity in ("reflectance", "toa", "dn"):
        return False, True
    if quantity in ("lst", "bt", "temperature"):
        return False, False
    if quantity == "radiance":
        if not allow_wavelength:
            return False, None
        lam = _center_um_if_known(band)
        if lam is None:
            return False, None
        if lam < 3.0:
            return False, True
        if lam > 6.0:
            return False, False
        # MWIR (3-6 um) mixes solar reflection and thermal self-emission -> external_illum unknown.
        return False, None
    return None, None


def mechanism(band) -> tuple | None:
    """Return a comparable hashable measurement-mechanism key for checking E comparability.

    Two bands are E-comparable when they share the same non-None mechanism key (same physical
    quantity semantics, active/illumination regime, polarization, and value-linearity) and both
    have known spectral kernels (and unmasked E/M metadata).
    """
    q = getattr(band, "quantity", "reflectance")
    if q is None or str(q).strip() == "" or str(q).strip().lower() == "unknown":
        return None
    q_norm = str(q).strip().lower()
    active, ext_illum = _infer_active_and_illum(band, q_norm, allow_wavelength=True)
    tx_key, _ = _normalize_pol(getattr(band, "tx_pol", None))
    rx_key, _ = _normalize_pol(getattr(band, "rx_pol", None))
    nonlinear = bool(getattr(band, "nonlinear_value", False) or q_norm.endswith("_db"))
    return (q_norm, active, ext_illum, tx_key, rx_key, nonlinear)


def _extract_m_base(band) -> tuple[np.ndarray, np.ndarray, bool]:
    """Build 20-slot mechanism vector m and validity mask (slot 18 filled dynamically from conf_S)."""
    m = np.zeros(20, dtype=np.float32)
    v = np.zeros(20, dtype=np.bool_)

    q_raw = getattr(band, "quantity", "reflectance")
    q = (
        None
        if (q_raw is None or str(q_raw).strip() in ("", "unknown"))
        else str(q_raw).strip().lower()
    )

    # Slots 0-1: active emission & external illumination dominant.
    active, ext_illum = _infer_active_and_illum(band, q, allow_wavelength=True)
    if active is not None:
        m[0] = float(active)
        v[0] = True
    if ext_illum is not None:
        m[1] = float(ext_illum)
        v[1] = True
    # Record if slot 1 relied on wavelength (radiance) so masking E can clear it cleanly.
    illum_from_e = (
        q == "radiance" and getattr(band, "external_illumination", None) is None
    )

    # Slots 2-7: incident (2:5) and receive (5:8) 3D unit vectors if explicitly provided.
    for offset, attr_name in ((2, "inc_dir"), (5, "rx_dir")):
        vec = getattr(band, attr_name, None)
        if vec is None:
            vec = getattr(phys(band), attr_name, None)
        if vec is not None:
            arr = np.asarray(vec, dtype=np.float64).reshape(-1)
            if arr.shape == (3,) and np.all(np.isfinite(arr)):
                norm = float(np.linalg.norm(arr))
                if norm > 0.0:
                    m[offset : offset + 3] = (arr / norm).astype(np.float32)
                    v[offset : offset + 3] = True

    # Slots 8-11: transmit (8:10) and receive (10:12) linear polarization (cos 2a, sin 2a).
    _, tx_cs = _normalize_pol(getattr(band, "tx_pol", None))
    if tx_cs is not None:
        m[8], m[9] = tx_cs
        v[8:10] = True
    _, rx_cs = _normalize_pol(getattr(band, "rx_pol", None))
    if rx_cs is not None:
        m[10], m[11] = rx_cs
        v[10:12] = True

    # Slots 12-16: quantity semantics 5-bit one-hot.
    if q is not None:
        if q in ("reflectance", "toa"):
            m[12] = 1.0
        elif q == "radiance":
            m[13] = 1.0
        elif q in ("lst", "bt", "temperature"):
            m[14] = 1.0
        elif q in ("gamma0", "sigma0", "beta0", "backscatter"):
            m[15] = 1.0
        else:
            m[16] = 1.0
        v[12:17] = True

    # Slot 17: calibration confidence.
    calib_conf = getattr(band, "calib_conf", None)
    if calib_conf is not None and np.isfinite(calib_conf):
        m[17] = float(np.clip(calib_conf, 0.0, 1.0))
        v[17] = True
    elif q is not None:
        calibrated = q in (
            "reflectance",
            "toa",
            "radiance",
            "lst",
            "bt",
            "temperature",
            "gamma0",
            "sigma0",
            "beta0",
        )
        m[17] = 1.0 if calibrated else 0.0
        v[17] = True

    # Slot 18 (spatial support confidence) is injected in forward from conf_S after mask['S'].

    # Slot 19: known nonlinear value transform flag.
    if q is not None or hasattr(band, "nonlinear_value"):
        nl = bool(
            getattr(band, "nonlinear_value", False)
            or (q is not None and q.endswith("_db"))
        )
        m[19] = float(nl)
        v[19] = True

    return m, v, illum_from_e


@lru_cache(maxsize=8192)
def _cached_band_info(band):
    return _extract_e_data(band), _extract_s_data(band), _extract_m_base(band)


def _get_band_info(band):
    try:
        return _cached_band_info(band)
    except TypeError:
        return _extract_e_data(band), _extract_s_data(band), _extract_m_base(band)


@lru_cache(maxsize=4096)
def _parse_utc_days(date_str: str | None) -> float | None:
    if date_str is None:
        return None
    s = str(date_str).strip()
    if not s:
        return None
    try:
        dt_obj = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt_obj.tzinfo is None:
        dt_obj = dt_obj.replace(tzinfo=UTC)
    else:
        dt_obj = dt_obj.astimezone(UTC)
    return (dt_obj - EPOCH_UTC).total_seconds() / 86400.0


@lru_cache(maxsize=4096)
def _parse_utc_calendar_v2(date_str: str | None) -> tuple[float, float, float] | None:
    """Return (days_since_2020_utc, annual_phase_rad, year_len_days) with exact leap-year continuity."""
    if date_str is None:
        return None
    s = str(date_str).strip()
    if not s:
        return None
    try:
        dt_obj = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt_obj.tzinfo is None:
        dt_obj = dt_obj.replace(tzinfo=UTC)
    else:
        dt_obj = dt_obj.astimezone(UTC)
    days_2020 = (dt_obj - EPOCH_V2_UTC).total_seconds() / 86400.0
    y0 = datetime(dt_obj.year, 1, 1, tzinfo=UTC)
    y1 = datetime(dt_obj.year + 1, 1, 1, tzinfo=UTC)
    year_days = (y1 - y0).total_seconds() / 86400.0
    elapsed = (dt_obj - y0).total_seconds() / 86400.0
    phase = (2.0 * math.pi) * (elapsed / year_days)
    return days_2020, phase, year_days


def _v2_explicit_m16(band, m_vec: np.ndarray, m_val: np.ndarray) -> np.ndarray:
    """Build 16 explicit deterministic E mechanism & polarization fields (H/V/unknown/NA)."""
    out = np.zeros(16, dtype=np.float32)
    active_known = bool(m_val[0])
    active_flag = bool(m_vec[0] > 0.5) if active_known else None
    if active_known:
        out[0] = 1.0 if active_flag else -1.0
    if bool(m_val[1]):
        out[1] = 1.0 if m_vec[1] > 0.5 else -1.0
    if bool(m_val[12]):
        out[2:7] = m_vec[12:17]
    if bool(m_val[17]):
        out[7] = 1.0 if m_vec[17] > 0.5 else -1.0

    # Slots [8:12] tx_pol, [12:16] rx_pol: [cos2a, sin2a, unknown_pol, na_pol]
    for off, m_sl in ((8, 8), (12, 10)):
        if bool(m_val[m_sl]):
            out[off] = m_vec[m_sl]
            out[off + 1] = m_vec[m_sl + 1]
        elif active_flag is True:
            out[off + 2] = 1.0  # active radar with unknown polarization
        elif active_flag is False:
            out[off + 3] = 1.0  # passive sensor -> polarization N/A
        else:
            out[off + 2] = 1.0  # unknown mechanism -> polarization unknown
    return out


def _extract_e_fixed_v2(band) -> np.ndarray:
    """16-dim continuous SRF integral on E_PERIODS_V2 (8 sin + 8 cos)."""
    p = phys(band)
    srf = getattr(p, "srf", None)
    if srf is not None and getattr(srf, "samples", ()):
        arr = np.asarray(srf.samples, dtype=np.float64)
        u_key = srf.unit.strip()
        is_freq = u_key.lower() in _UNIT_HZ
        scale = _UNIT_HZ[u_key.lower()] if is_freq else _UNIT_UM[u_key]
        coord = arr[:, 0] * scale
        resp = np.clip(arr[:, 2], 0.0, None)
        wt = np.clip(arr[:, 3], 0.0, None)
        ok = (coord > 0) & np.isfinite(coord) & np.isfinite(resp) & np.isfinite(wt)
        mass = resp[ok] * wt[ok]
        act = mass > 0
        if np.any(act):
            w_act = mass[act] / mass[act].sum()
            wave_um = (
                SPEED_OF_LIGHT_UM_HZ / coord[ok][act] if is_freq else coord[ok][act]
            )
            return (w_act @ _e_basis_points_p(np.log(wave_um), E_PERIODS_V2)).astype(
                np.float32
            )

    center_attr = getattr(p, "center", None)
    if center_attr is not None and getattr(center_attr, "summary", ()):
        c_unit = center_attr.unit.strip()
        if c_unit.lower() in _UNIT_HZ:
            c_val = SPEED_OF_LIGHT_UM_HZ / (
                float(center_attr.summary[0]) * _UNIT_HZ[c_unit.lower()]
            )
        else:
            c_val = float(center_attr.summary[0]) * _UNIT_UM[c_unit]
        if np.isfinite(c_val) and c_val > 0.0:
            bw_attr = getattr(p, "bandwidth", None)
            if bw_attr is not None and getattr(bw_attr, "summary", ()):
                bw_unit = bw_attr.unit.strip()
                if bw_unit.lower() in _UNIT_HZ and c_unit.lower() in _UNIT_HZ:
                    f0 = float(center_attr.summary[0]) * _UNIT_HZ[c_unit.lower()]
                    df = float(bw_attr.summary[0]) * _UNIT_HZ[bw_unit.lower()]
                    bw_val = SPEED_OF_LIGHT_UM_HZ * df / max(f0 * f0, 1e-30)
                else:
                    bw_val = float(bw_attr.summary[0]) * _UNIT_UM[bw_unit]
                if np.isfinite(bw_val) and bw_val > 0.0:
                    src_str = str(getattr(bw_attr, "source", "")).lower()
                    is_rect = (
                        getattr(band, "srf_shape", None)
                        in ("rect", "rectangular", "box", "boxcar")
                        or "rect" in src_str
                        or "box" in src_str
                    )
                    if is_rect:
                        lo = max(_MIN_WAVELENGTH_UM, c_val - 0.5 * bw_val)
                        hi = c_val + 0.5 * bw_val
                        omega = (2.0 * np.pi) / E_PERIODS_V2
                        u1, u2 = math.log(lo), math.log(hi)
                        val = (
                            hi * np.exp(1j * omega * u2) - lo * np.exp(1j * omega * u1)
                        ) / ((hi - lo) * (1.0 + 1j * omega))
                        return np.concatenate([val.imag, val.real], axis=-1).astype(
                            np.float32
                        )
                    sigma = bw_val * _FWHM_TO_SIGMA
                    lo = max(_MIN_WAVELENGTH_UM, c_val - 4.0 * sigma)
                    hi = c_val + 4.0 * sigma
                    lam = lo + (hi - lo) * (np.arange(256, dtype=np.float64) + 0.5) / 256.0
                    z = (lam - c_val) / sigma
                    w = np.exp(-0.5 * z * z)
                    w = w / w.sum()
                    return (w @ _e_basis_points_p(np.log(lam), E_PERIODS_V2)).astype(
                        np.float32
                    )
            return _e_basis_points_p(
                np.array([math.log(c_val)], dtype=np.float64), E_PERIODS_V2
            )[0].astype(np.float32)
    return np.zeros(16, dtype=np.float32)


def _extract_s_fixed_v2(band) -> np.ndarray:
    """28-dim continuous native spatial support integral (4 dirs x 7 periods on S_PERIODS_V2)."""
    p = phys(band)
    psf = getattr(p, "psf", None)
    if psf is not None and getattr(psf, "status", "missing") in ("observed", "estimated"):
        u_scale = _UNIT_M[psf.unit.strip()]
        if getattr(psf, "samples", ()):
            arr = np.asarray(psf.samples, dtype=np.float64)
            r_xy = arr[:, :2] * u_scale
            mass = np.clip(arr[:, 2], 0.0, None) * np.clip(arr[:, 3], 0.0, None)
            ok = (mass > 0) & np.all(np.isfinite(r_xy), axis=-1) & np.isfinite(mass)
            if np.any(ok):
                w_ok = mass[ok] / mass[ok].sum()
                return (w_ok @ _s_basis_points_p(r_xy[ok], S_PERIODS_V2)).astype(np.float32)
        if getattr(psf, "summary", ()):
            summ = psf.summary
            sx = float(summ[0]) * u_scale
            sy = float(summ[1]) * u_scale if len(summ) >= 2 else sx
            ang = float(summ[2]) if len(summ) >= 3 else 0.0
            if np.isfinite(sx) and np.isfinite(sy) and sx > 0.0 and sy > 0.0:
                ca, sa = math.cos(ang), math.sin(ang)
                kx = (2.0 * np.pi) * S_DIRS[:, 0:1] / S_PERIODS_V2[None, :]
                ky = (2.0 * np.pi) * S_DIRS[:, 1:2] / S_PERIODS_V2[None, :]
                kxp = kx * ca + ky * sa
                kyp = -kx * sa + ky * ca
                return np.exp(-0.5 * ((kxp * sx) ** 2 + (kyp * sy) ** 2)).reshape(28).astype(
                    np.float32
                )
    mtf = getattr(p, "mtf", None)
    if (
        mtf is not None
        and getattr(mtf, "status", "missing") in ("observed", "estimated")
        and len(getattr(mtf, "summary", ()) or ()) >= 2
    ):
        m_unit = mtf.unit.strip()
        src_str = str(getattr(mtf, "source", "")).lower()
        is_gauss = "non_gauss" not in src_str and "nongauss" not in src_str and "gauss" in src_str
        if is_gauss and m_unit in _UNIT_CYCLES_M:
            freq = float(mtf.summary[0]) * _UNIT_CYCLES_M[m_unit]
            resp = float(mtf.summary[1])
            ang = float(mtf.summary[2]) if len(mtf.summary) >= 3 else 0.0
            if np.isfinite(freq) and freq > 0.0 and 0.0 < resp < 1.0:
                sigma = math.sqrt(-math.log(resp)) / (math.sqrt(2.0) * math.pi * freq)
                ca, sa = math.cos(ang), math.sin(ang)
                kx = (2.0 * np.pi) * S_DIRS[:, 0:1] / S_PERIODS_V2[None, :]
                ky = (2.0 * np.pi) * S_DIRS[:, 1:2] / S_PERIODS_V2[None, :]
                kxp = kx * ca + ky * sa
                kyp = -kx * sa + ky * ca
                return np.exp(-0.5 * ((kxp * sigma) ** 2 + (kyp * sigma) ** 2)).reshape(28).astype(
                    np.float32
                )
    gsd = getattr(p, "gsd", None)
    if gsd is not None and getattr(gsd, "summary", ()):
        g_scale = _UNIT_M[gsd.unit.strip()]
        gx = float(gsd.summary[0]) * g_scale
        gy = float(gsd.summary[1]) * g_scale if len(gsd.summary) >= 2 else gx
        if np.isfinite(gx) and np.isfinite(gy) and gx > 0.0 and gy > 0.0:
            arg_x = S_DIRS[:, 0:1] * gx / S_PERIODS_V2[None, :]
            arg_y = S_DIRS[:, 1:2] * gy / S_PERIODS_V2[None, :]
            return (np.sinc(arg_x) * np.sinc(arg_y)).reshape(28).astype(np.float32)
    return np.zeros(28, dtype=np.float32)


@lru_cache(maxsize=8192)
def _cached_band_info_v2(band):
    e_info, s_info, m_info = _get_band_info(band)
    m_vec, m_val, illum_e = m_info
    return (
        e_info,
        s_info,
        m_info,
        _extract_e_fixed_v2(band),
        _extract_s_fixed_v2(band),
        _v2_explicit_m16(band, m_vec, m_val),
        mechanism(band),
    )


def _get_band_info_v2(band):
    try:
        return _cached_band_info_v2(band)
    except TypeError:
        e_info, s_info, m_info = _extract_e_data(band), _extract_s_data(band), _extract_m_base(band)
        m_vec, m_val, _ = m_info
        return (
            e_info,
            s_info,
            m_info,
            _extract_e_fixed_v2(band),
            _extract_s_fixed_v2(band),
            _v2_explicit_m16(band, m_vec, m_val),
            mechanism(band),
        )


@lru_cache(maxsize=4096)
def _layout_v2_static(bands: tuple):
    """Cache all deterministic per-layout v2 band tables (E/S/M/same_mech) on CPU."""
    rows = [_get_band_info_v2(band) for band in bands]
    b = len(rows)
    ke_max = max(r[0][1].shape[0] for r in rows)
    ks_max = max(r[1][1].shape[0] for r in rows)
    e_srf = np.zeros((b, 32), dtype=np.float32)
    e_fix16 = np.zeros((b, 16), dtype=np.float32)
    e_phi = np.zeros((b, ke_max, 32), dtype=np.float32)
    e_w = np.zeros((b, ke_max), dtype=np.float32)
    known_e = np.zeros(b, dtype=np.float32)
    conf_e = np.zeros(b, dtype=np.float32)

    s_fix28 = np.zeros((b, 28), dtype=np.float32)
    s_feat = np.zeros((b, ks_max, 34), dtype=np.float32)
    s_w = np.zeros((b, ks_max), dtype=np.float32)
    known_s = np.zeros(b, dtype=np.float32)
    conf_s = np.zeros(b, dtype=np.float32)

    m16 = np.zeros((b, 16), dtype=np.float32)
    m_val = np.zeros((b, 20), dtype=np.bool_)
    illum_e = np.zeros(b, dtype=np.bool_)
    mechs = []
    for j, ((ef32, ep, ew, ke, ce), (_, sf, sw, ks, cs), (_, mv, ie), ef16, sf28, m_v, mk) in enumerate(rows):
        e_srf[j] = ef32
        e_fix16[j] = ef16
        e_phi[j, : ep.shape[0]] = ep
        e_w[j, : ew.shape[0]] = ew
        known_e[j] = ke
        conf_e[j] = ce
        s_fix28[j] = sf28
        s_feat[j, : sf.shape[0]] = sf
        s_w[j, : sw.shape[0]] = sw
        known_s[j] = ks
        conf_s[j] = cs
        m16[j] = m_v
        m_val[j] = mv
        illum_e[j] = ie
        mechs.append(mk)
    same_mech = np.array(
        [[(a is not None and a == c) for c in mechs] for a in mechs], dtype=np.bool_
    )
    e_srf = torch.from_numpy(e_srf)
    e_fix16 = torch.from_numpy(e_fix16)
    e_phi = torch.from_numpy(e_phi)
    e_w = torch.from_numpy(e_w)
    known_e = torch.from_numpy(known_e)
    conf_e = torch.from_numpy(conf_e)
    s_fix28 = torch.from_numpy(s_fix28)
    s_feat = torch.from_numpy(s_feat)
    s_w = torch.from_numpy(s_w)
    known_s = torch.from_numpy(known_s)
    conf_s = torch.from_numpy(conf_s)
    m16 = torch.from_numpy(m16)
    m_val = torch.from_numpy(m_val)
    illum_e = torch.from_numpy(illum_e)
    same_mech = torch.from_numpy(same_mech)
    return (
        e_srf,
        e_fix16,
        e_phi,
        e_w,
        known_e,
        conf_e,
        s_fix28,
        s_feat,
        s_w,
        known_s,
        conf_s,
        m16,
        m_val,
        illum_e,
        same_mech,
    )


def _get_layout_v2_static(row):
    try:
        return _layout_v2_static(tuple(row))
    except TypeError:
        rows = [_get_band_info_v2(band) for band in row]
        b = len(rows)
        ke_max = max(r[0][1].shape[0] for r in rows)
        ks_max = max(r[1][1].shape[0] for r in rows)
        e_srf = np.zeros((b, 32), dtype=np.float32)
        e_fix16 = np.zeros((b, 16), dtype=np.float32)
        e_phi = np.zeros((b, ke_max, 32), dtype=np.float32)
        e_w = np.zeros((b, ke_max), dtype=np.float32)
        known_e = np.zeros(b, dtype=np.float32)
        conf_e = np.zeros(b, dtype=np.float32)
        s_fix28 = np.zeros((b, 28), dtype=np.float32)
        s_feat = np.zeros((b, ks_max, 34), dtype=np.float32)
        s_w = np.zeros((b, ks_max), dtype=np.float32)
        known_s = np.zeros(b, dtype=np.float32)
        conf_s = np.zeros(b, dtype=np.float32)
        m16 = np.zeros((b, 16), dtype=np.float32)
        m_val = np.zeros((b, 20), dtype=np.bool_)
        illum_e = np.zeros(b, dtype=np.bool_)
        mechs = []
        for j, ((ef32, ep, ew, ke, ce), (_, sf, sw, ks, cs), (_, mv, ie), ef16, sf28, m_v, mk) in enumerate(rows):
            e_srf[j] = ef32
            e_fix16[j] = ef16
            e_phi[j, : ep.shape[0]] = ep
            e_w[j, : ew.shape[0]] = ew
            known_e[j] = ke
            conf_e[j] = ce
            s_fix28[j] = sf28
            s_feat[j, : sf.shape[0]] = sf
            s_w[j, : sw.shape[0]] = sw
            known_s[j] = ks
            conf_s[j] = cs
            m16[j] = m_v
            m_val[j] = mv
            illum_e[j] = ie
            mechs.append(mk)
        same_mech = np.array(
            [[(a is not None and a == c) for c in mechs] for a in mechs], dtype=np.bool_
        )
        return (
            torch.from_numpy(e_srf), torch.from_numpy(e_fix16), torch.from_numpy(e_phi),
            torch.from_numpy(e_w), torch.from_numpy(known_e), torch.from_numpy(conf_e),
            torch.from_numpy(s_fix28), torch.from_numpy(s_feat), torch.from_numpy(s_w),
            torch.from_numpy(known_s), torch.from_numpy(conf_s),
            torch.from_numpy(m16), torch.from_numpy(m_val), torch.from_numpy(illum_e),
            torch.from_numpy(same_mech),
        )


def _t_v2_features_point(
    days_2020: float,
    phase: float,
    year_days: float,
    win_days: float | None,
    lin_comp: bool | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build smooth v2 temporal fixed[32] and node[20] without 1/2/4/8/16-day calendar jitter."""
    years = days_2020 / 365.25
    w_val = float(win_days) if (win_days is not None and win_days > 0.0) else 0.0
    has_win = 1.0 if w_val > 0.0 else 0.0
    is_lin = 1.0 if (lin_comp is True and has_win > 0.0) else 0.0
    is_best = 1.0 if (has_win > 0.0 and lin_comp is not True) else 0.0
    att1 = float(np.sinc(w_val / year_days)) if is_lin > 0.0 else 1.0
    att2 = float(np.sinc(2.0 * w_val / year_days)) if is_lin > 0.0 else 1.0
    conf_t = 0.85 if has_win > 0.0 else 1.0

    # Core u_T (12 dims): continuous year, 1st & 2nd annual harmonics, window/composite, known/unknown/conf
    u_t = np.array(
        [
            math.tanh(years / 10.0),
            att1 * math.sin(phase),
            att1 * math.cos(phase),
            att2 * math.sin(2.0 * phase),
            att2 * math.cos(2.0 * phase),
            math.log1p(w_val) / 4.0,
            has_win,
            is_lin,
            is_best,
            1.0,  # known_t
            0.0,  # unknown_t
            conf_t,
        ],
        dtype=np.float32,
    )
    # Multi-year smooth oscillations (8 dims, shortest period = 2 years, zero sub-seasonal noise)
    my_phase = (2.0 * math.pi) * years / T_MULTIYEAR_V2
    my_att = np.sinc(w_val / (365.25 * T_MULTIYEAR_V2)) if is_lin > 0.0 else np.ones(4)
    multi_year = np.concatenate(
        [np.sin(my_phase) * my_att, np.cos(my_phase) * my_att], axis=0
    ).astype(np.float32) * 0.5
    node20 = np.concatenate([u_t, multi_year], axis=0)  # [20]
    fixed32 = np.zeros(32, dtype=np.float32)
    fixed32[:20] = node20
    fixed32[20] = 0.5 * math.tanh(years / 5.0)
    fixed32[21] = 0.5 * math.tanh(years / 20.0)
    return fixed32, node20


def sample_mask(
    n: int,
    b: int,
    device: torch.device | str,
    generator: torch.Generator | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Sample per-scene metadata masks and calibration gate g per Section 5.2.

    Scene regimes (Section 5.2):
        70% full          : all 5 mask keys True, g = 1.0
        15% partial       : randomly hide half of the 5 field groups (2 or 3 of 5); if M hidden, g = 0.0
        10% full blind    : all 5 mask keys False, g = 0.0
         5% calib decay   : all 5 mask keys True, g ~ Uniform(0, 1) per scene

    Returns:
        (mask, g) where mask has bool tensors[N, B] for keys E/S/T/M/grid (True = keep)
        and g is float32 tensor[N, B] in [0, 1].
    """
    if n < 0 or b < 0:
        raise ValueError(f"Expected non-negative (n, b), got ({n}, {b})")
    dev = torch.device(device)
    if n == 0 or b == 0:
        mask = {k: torch.ones((n, b), dtype=torch.bool, device=dev) for k in MASK_KEYS}
        return mask, torch.ones((n, b), dtype=torch.float32, device=dev)

    # Sample regime draws on CPU when generator is CPU (or on target device if generator matches).
    rand_dev = generator.device if generator is not None else dev
    u = torch.rand((n,), device=rand_dev, generator=generator)
    decay_val = torch.rand((n,), device=rand_dev, generator=generator)
    # Random permutation priorities over the 5 field groups + coin flip for 2 vs 3 hidden groups (mean 2.5 = 50%).
    perm_scores = torch.rand((n, 5), device=rand_dev, generator=generator)
    hide_three = torch.rand((n,), device=rand_dev, generator=generator) < 0.5

    if rand_dev != dev:
        u = u.to(dev)
        decay_val = decay_val.to(dev)
        perm_scores = perm_scores.to(dev)
        hide_three = hide_three.to(dev)

    partial = (u >= 0.70) & (u < 0.85)
    blind = (u >= 0.85) & (u < 0.95)
    decay = u >= 0.95

    # Rank each group 0..4 per scene; hide the lowest 2 or 3 ranks in partial mode.
    ranks = perm_scores.argsort(dim=-1).argsort(dim=-1)  # [N, 5] in 0..4
    n_hide = torch.where(hide_three, 3, 2)[:, None]  # [N, 1]
    keep_groups = torch.ones((n, 5), dtype=torch.bool, device=dev)
    keep_groups = torch.where(partial[:, None], ranks >= n_hide, keep_groups)
    keep_groups = torch.where(blind[:, None], False, keep_groups)

    mask = {
        key: keep_groups[:, idx : idx + 1].expand(n, b).clone()
        for idx, key in enumerate(MASK_KEYS)
    }

    # Calibration gate g: 1.0 normally, 0.0 when blind or M (unit/mechanism) is hidden, Uniform(0,1) on decay.
    m_kept = keep_groups[:, MASK_KEYS.index("M")]
    g_scene = torch.ones((n,), dtype=torch.float32, device=dev)
    g_scene = torch.where(~m_kept | blind, torch.zeros_like(g_scene), g_scene)
    g_scene = torch.where(decay, decay_val.to(torch.float32), g_scene)
    g = g_scene[:, None].expand(n, b).clone()
    return mask, g


class Descriptor(nn.Module):
    """Unified E/S/T physical descriptor with mechanism-modulated learned bases (Sections 3 & 6.1).

    `version="v1"` preserves exact Stage 74/75/76 bit-identical behavior.
    `version="v2"` (Stage 77) introduces explicit Stokes polarization & mechanism channels in E_fixed/E_learn,
    separates working grid pitch from native PSF/MTF/GSD in S, and replaces 1-16d calendar harmonics with
    smooth leap-aware annual/multi-year temporal coordinates + explicit unknown-date state.
    """

    def __init__(self, t_periods: Sequence[float] | None = None, version: str = "v1"):
        super().__init__()
        if version not in ("v1", "v2"):
            raise ValueError(f"Unsupported Descriptor version: {version!r}")
        self.version = version
        periods = (
            T_PERIODS_DAYS
            if t_periods is None
            else np.asarray(t_periods, dtype=np.float64)
        )
        if (
            periods.shape != (16,)
            or not np.all(np.isfinite(periods))
            or not np.all(periods > 0)
        ):
            raise ValueError("t_periods must contain 16 positive finite day periods")
        self._t_periods: np.ndarray = periods.copy()

        if version == "v1":
            # Learnable basis MLPs (Section 3.3).
            self.h_e = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32))
            self.h_s = nn.Sequential(nn.Linear(34, 64), nn.GELU(), nn.Linear(64, 32))
            self.h_t = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32))

            # Shared mechanism FiLM for E & S: [m(20), m_valid(20)] -> (gamma(32), beta(32)).
            self.mod_es = nn.Linear(40, 64)
            # Independent temporal FiLM for T: [log1p(window), linear_comp, win_valid, lin_valid] -> (gamma, beta).
            self.mod_t = nn.Linear(4, 64)
        else:
            # Stage 77 v2: direct mechanism/polarization & working-grid conditioning without 0.25 bottleneck.
            self.h_e = nn.Sequential(nn.Linear(68, 64), nn.GELU(), nn.Linear(64, 32))
            self.h_s = nn.Sequential(nn.Linear(55, 64), nn.GELU(), nn.Linear(64, 32))
            self.h_t = nn.Sequential(nn.Linear(20, 64), nn.GELU(), nn.Linear(64, 32))

    def _resolve_mask(
        self,
        mask: Mapping[str, torch.Tensor] | None,
        n: int,
        b: int,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        if mask is None:
            return {
                k: torch.ones((n, b), dtype=torch.bool, device=device)
                for k in MASK_KEYS
            }
        extra = set(mask.keys()) - set(MASK_KEYS)
        if extra:
            raise ValueError(f"Unknown mask keys: {sorted(extra)}")
        out = {}
        for k in MASK_KEYS:
            if k not in mask or mask[k] is None:
                out[k] = torch.ones((n, b), dtype=torch.bool, device=device)
            else:
                t = mask[k]
                if t.shape != (n, b):
                    raise ValueError(
                        f"mask[{k!r}] shape {tuple(t.shape)} != ({n}, {b})"
                    )
                out[k] = t.to(device=device, dtype=torch.bool)
        return out

    def _device(self) -> torch.device:
        return self.h_e[0].weight.device

    def forward_v2_detailed(
        self,
        layouts: Sequence[Sequence[object]],
        pitch: Sequence[float | Sequence[float] | None],
        dates: Sequence[str | None] | None = None,
        windows: Sequence[float | None] | None = None,
        mask: Mapping[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Stage 77 v2 E/S/T computation returning full [N,B,200] plus SRF & mechanism tables."""
        n = len(layouts)
        dev = self._device()
        if n == 0 or len(layouts[0]) == 0:
            b = 0 if n == 0 else len(layouts[0])
            z = torch.zeros((n, b, 200), dtype=torch.float32, device=dev)
            return {
                "desc": z,
                "e_srf": torch.zeros((n, b, 32), dtype=torch.float32, device=dev),
                "known_e": torch.zeros((n, b), dtype=torch.bool, device=dev),
                "same_mech": torch.zeros((n, b, b), dtype=torch.bool, device=dev),
                "known": torch.zeros((n, b, 3), dtype=torch.float32, device=dev),
                "conf": torch.zeros((n, b, 3), dtype=torch.float32, device=dev),
            }
        b = len(layouts[0])
        if any(len(row) != b for row in layouts):
            raise ValueError("All rows in layouts must have equal length B")
        if len(pitch) != n:
            raise ValueError(f"len(pitch)={len(pitch)} != N={n}")
        if dates is not None and len(dates) != n:
            raise ValueError(f"len(dates)={len(dates)} != N={n}")
        if windows is not None and len(windows) != n:
            raise ValueError(f"len(windows)={len(windows)} != N={n}")

        m_dict = self._resolve_mask(mask, n, b, dev)
        cached_rows = [_get_layout_v2_static(row) for row in layouts]
        ke_max = max(r[2].shape[1] for r in cached_rows)
        ks_max = max(r[7].shape[1] for r in cached_rows)

        def _pad_stack(idx: int, max_k: int, last_dim: int | None):
            if all(r[idx].shape[1] == max_k for r in cached_rows):
                return torch.stack([r[idx] for r in cached_rows], dim=0)
            shape = (n, b, max_k, last_dim) if last_dim is not None else (n, b, max_k)
            out_t = torch.zeros(shape, dtype=torch.float32)
            for i_r, r_i in enumerate(cached_rows):
                k_i = r_i[idx].shape[1]
                out_t[i_r, :, :k_i] = r_i[idx]
            return out_t

        # Pack all fixed [N, B, *] float tables into ONE contiguous H2D transfer!
        flat_f_cpu = torch.cat(
            [
                torch.stack([r[0] for r in cached_rows], dim=0),               # e_srf 32
                torch.stack([r[1] for r in cached_rows], dim=0),               # e_fix16 16
                torch.stack([r[6] for r in cached_rows], dim=0),               # s_fix28 28
                torch.stack([r[11] for r in cached_rows], dim=0),              # m16 16
                torch.stack([r[4] for r in cached_rows], dim=0).unsqueeze(-1), # known_e 1
                torch.stack([r[5] for r in cached_rows], dim=0).unsqueeze(-1), # conf_e 1
                torch.stack([r[9] for r in cached_rows], dim=0).unsqueeze(-1), # known_s 1
                torch.stack([r[10] for r in cached_rows], dim=0).unsqueeze(-1),# conf_s 1
            ],
            dim=-1,
        )
        e_phi_cpu = _pad_stack(2, ke_max, 32)
        e_w_cpu = _pad_stack(3, ke_max, None)
        s_feat_cpu = _pad_stack(7, ks_max, 34)
        s_w_cpu = _pad_stack(8, ks_max, None)
        m_val_cpu = torch.stack([r[12] for r in cached_rows], dim=0)
        illum_e_dep_cpu = torch.stack([r[13] for r in cached_rows], dim=0)
        same_mech_cpu = torch.stack([r[14] for r in cached_rows], dim=0)

        grid_np = np.zeros((n, 2), dtype=np.float32)
        known_grid_np = np.zeros((n,), dtype=np.float32)
        for i, p_i in enumerate(pitch):
            if p_i is None:
                continue
            if isinstance(p_i, (tuple, list, np.ndarray)):
                dx, dy = float(p_i[0]), float(p_i[1])
            else:
                dx = dy = float(p_i)
            ok_g = False
            if np.isfinite(dx) and dx > 0.0:
                grid_np[i, 0] = math.log1p(dx)
                ok_g = True
            if np.isfinite(dy) and dy > 0.0:
                grid_np[i, 1] = math.log1p(dy)
                ok_g = True
            if ok_g:
                known_grid_np[i] = 1.0

        # Temporal v2: smooth annual/multi-year + explicit unknown_t slot [10].
        t_fix_np = np.zeros((n, b, 32), dtype=np.float32)
        t_fix_np[..., 10] = 1.0  # unknown_t default
        t_node_np = np.zeros((n, b, 1, 20), dtype=np.float32)
        t_node_np[..., 10] = 1.0
        t_w_np = np.ones((n, b, 1), dtype=np.float32)
        known_t_np = np.zeros((n, b), dtype=np.float32)
        conf_t_np = np.zeros((n, b), dtype=np.float32)

        kt_max = 1
        lin_rows: list[tuple[int, int, float, float, float, float]] = []
        if dates is not None:
            for i in range(n):
                parsed = _parse_utc_calendar_v2(dates[i])
                if parsed is None:
                    continue
                d_2020, phase, y_days = parsed
                win_raw = None if windows is None else windows[i]
                win_days = (
                    float(win_raw)
                    if (win_raw is not None and np.isfinite(win_raw) and float(win_raw) > 0.0)
                    else None
                )
                for j in range(b):
                    lc_attr = getattr(layouts[i][j], "linear_composite", None)
                    f32, n20 = _t_v2_features_point(d_2020, phase, y_days, win_days, lc_attr)
                    t_fix_np[i, j] = f32
                    known_t_np[i, j] = 1.0
                    conf_t_np[i, j] = float(n20[11])
                    if bool(lc_attr) and win_days is not None:
                        kt_max = 32
                        lin_rows.append((i, j, d_2020, phase, y_days, win_days))
                    else:
                        t_node_np[i, j, 0] = n20
                        t_w_np[i, j, 0] = 1.0

        if kt_max > 1:
            t_node_full = np.zeros((n, b, kt_max, 20), dtype=np.float32)
            t_w_full = np.zeros((n, b, kt_max), dtype=np.float32)
            t_node_full[:, :, 0, :] = t_node_np[:, :, 0, :]
            t_w_full[:, :, 0] = t_w_np[:, :, 0]
            q_off = (np.arange(kt_max, dtype=np.float64) + 0.5) / float(kt_max) - 0.5
            for i, j, d_2020, phase, y_days, win_days in lin_rows:
                for qk, off in enumerate(q_off):
                    dd = d_2020 + win_days * float(off)
                    ph = phase + (2.0 * math.pi) * (win_days * float(off)) / y_days
                    _, n20 = _t_v2_features_point(dd, ph, y_days, win_days, True)
                    t_node_full[i, j, qk] = n20
                t_w_full[i, j] = 1.0 / float(kt_max)
            t_node_np, t_w_np = t_node_full, t_w_full

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            flat_f = flat_f_cpu.to(dev, non_blocking=True)
            e_srf, e_fix16, s_fix28, m16, ke_1, ce_1, ks_1, cs_1 = flat_f.split(
                (32, 16, 28, 16, 1, 1, 1, 1), dim=-1
            )
            known_e, conf_e = ke_1.squeeze(-1), ce_1.squeeze(-1)
            known_s, conf_s = ks_1.squeeze(-1), cs_1.squeeze(-1)

            e_phi = e_phi_cpu.to(dev, non_blocking=True)
            e_w = e_w_cpu.to(dev, non_blocking=True)
            s_feat = s_feat_cpu.to(dev, non_blocking=True)
            s_w = s_w_cpu.to(dev, non_blocking=True)

            t_fix_raw = torch.from_numpy(t_fix_np).to(dev, non_blocking=True)
            t_node = torch.from_numpy(t_node_np).to(dev, non_blocking=True)
            t_w = torch.from_numpy(t_w_np).to(dev, non_blocking=True)
            known_t = torch.from_numpy(known_t_np).to(dev, non_blocking=True)
            conf_t = torch.from_numpy(conf_t_np).to(dev, non_blocking=True)

            m_val = m_val_cpu.to(dev, non_blocking=True)
            illum_e_dep = illum_e_dep_cpu.to(dev, non_blocking=True)
            same_mech = same_mech_cpu.to(dev, non_blocking=True)
            grid = torch.from_numpy(grid_np).to(dev, non_blocking=True)[:, None, :].expand(n, b, 2)
            known_grid = torch.from_numpy(known_grid_np).to(dev, non_blocking=True)[:, None].expand(n, b)

            keep_e = m_dict["E"].float()
            keep_s = m_dict["S"].float()
            keep_t = m_dict["T"].float()
            keep_m = m_dict["M"]
            keep_grid = m_dict["grid"].float()

            # Strict metadata visibility masking (zero leakage of masked ground truth!)
            known_e = known_e * keep_e
            conf_e = conf_e * keep_e
            e_srf = e_srf * known_e[..., None]
            e_fix16 = e_fix16 * known_e[..., None]

            known_s = known_s * keep_s
            conf_s = conf_s * keep_s
            s_fix28 = s_fix28 * known_s[..., None]

            known_t = known_t * keep_t
            conf_t = conf_t * keep_t
            # When T is masked or date is unknown, zero all date fields and set explicit unknown_t=1.0
            t_unknown = torch.zeros_like(t_fix_raw)
            t_unknown[..., 10] = 1.0
            t_fixed = torch.where(known_t[..., None] > 0.5, t_fix_raw, t_unknown)

            grid = grid * keep_grid[..., None]
            known_grid = known_grid * keep_grid

            # Clear radiance wavelength-inferred illumination when E is masked
            m16 = m16.clone()
            m_val = m_val.clone()
            clear_s1 = illum_e_dep & (~m_dict["E"])
            m16[..., 1] = torch.where(clear_s1, torch.zeros_like(m16[..., 1]), m16[..., 1])
            m_val[..., 1] = m_val[..., 1] & (~clear_s1)
            m_val[..., 18] = (known_s > 0.0) & keep_m
            m_val = m_val & keep_m[..., None]
            m16 = m16 * keep_m.float()[..., None]
            # Comparable mechanism mask requires unmasked M on both bands, and blocks
            # wavelength-inferred radiance comparability when E is masked.
            eye_b = torch.eye(b, dtype=torch.bool, device=dev)[None]
            safe_mech = (~clear_s1) & keep_m
            same_mech = (same_mech & safe_mech[:, :, None] & safe_mech[:, None, :]) | eye_b

            e_fixed = torch.cat([e_fix16, m16], dim=-1)  # [N, B, 32]
            s_fixed = torch.cat(
                [s_fix28, grid / 8.0, known_grid[..., None], conf_s[..., None]], dim=-1
            )  # [N, B, 32]

            # E_learn: evaluate full 32-dim SRF nodes + explicit mechanism/pol without 0.25 bottleneck.
            ke_active = known_e > 0.5
            has_e_or_m = ke_active | keep_m
            e_w_safe = torch.where(
                ke_active[..., None],
                e_w,
                F.one_hot(torch.zeros((n, b), dtype=torch.long, device=dev), e_w.size(-1)).float(),
            )
            e_phi_masked = e_phi * known_e[:, :, None, None]
            m_cat = torch.cat([m16, m_val.float()], dim=-1)[:, :, None, :].expand(
                -1, -1, e_phi.size(2), -1
            )  # [N, B, K_e, 36]
            e_in = torch.cat([e_phi_masked, m_cat], dim=-1)  # [N, B, K_e, 68]
            e_learn = (torch.tanh(self.h_e(e_in)) * e_w_safe[..., None]).sum(dim=2)
            e_learn = e_learn * has_e_or_m.float()[..., None]

            # S_learn: native support quadrature + separate working grid + mechanism
            ks_active = known_s > 0.5
            has_s_or_g = ks_active | (known_grid > 0.5)
            s_w_safe = torch.where(
                ks_active[..., None],
                s_w,
                F.one_hot(torch.zeros((n, b), dtype=torch.long, device=dev), s_w.size(-1)).float(),
            )
            s_extra = torch.cat(
                [grid / 8.0, known_grid[..., None], known_s[..., None], conf_s[..., None], m16],
                dim=-1,
            )[:, :, None, :].expand(-1, -1, s_feat.size(2), -1)  # [N, B, K_s, 21]
            s_in = torch.cat([s_feat * known_s[:, :, None, None], s_extra], dim=-1)  # [N, B, K_s, 55]
            s_learn = (torch.tanh(self.h_s(s_in)) * s_w_safe[..., None]).sum(dim=2)
            s_learn = s_learn * has_s_or_g.float()[..., None]

            # T_learn: strictly zero when date is unknown or masked (no fabricated date!)
            t_learn = (torch.tanh(self.h_t(t_node)) * t_w[..., None]).sum(dim=2) * known_t[..., None]

            flags = torch.stack(
                [known_e, known_s, known_t, conf_e, conf_s, conf_t], dim=-1
            )
            desc = torch.cat(
                [e_fixed, e_learn, s_fixed, s_learn, t_fixed, t_learn, flags, grid],
                dim=-1,
            )
            return {
                "desc": desc,
                "e_srf": e_srf,
                "known_e": ke_active,
                "same_mech": same_mech,
                "known": flags[..., :3],
                "conf": flags[..., 3:6],
            }

    def forward(
        self,
        layouts: Sequence[Sequence[object]],
        pitch: Sequence[float | Sequence[float] | None],
        dates: Sequence[str | None] | None = None,
        windows: Sequence[float | None] | None = None,
        mask: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if self.version == "v2":
            return self.forward_v2_detailed(layouts, pitch, dates, windows, mask)["desc"]
        n = len(layouts)
        if n == 0:
            dev = self.mod_es.weight.device
            return torch.zeros((0, 0, 200), dtype=torch.float32, device=dev)
        b = len(layouts[0])
        if any(len(row) != b for row in layouts):
            raise ValueError("All rows in layouts must have equal length B")
        if len(pitch) != n:
            raise ValueError(f"len(pitch)={len(pitch)} != N={n}")
        if dates is not None and len(dates) != n:
            raise ValueError(f"len(dates)={len(dates)} != N={n}")
        if windows is not None and len(windows) != n:
            raise ValueError(f"len(windows)={len(windows)} != N={n}")

        dev = self.mod_es.weight.device
        if b == 0:
            return torch.zeros((n, 0, 200), dtype=torch.float32, device=dev)

        m_dict = self._resolve_mask(mask, n, b, dev)

        # Gather cached per-band E/S/M tables on CPU.
        info = [[_get_band_info(band) for band in row] for row in layouts]
        ke_max = max(info[i][j][0][1].shape[0] for i in range(n) for j in range(b))
        ks_max = max(info[i][j][1][1].shape[0] for i in range(n) for j in range(b))

        e_fixed_np = np.zeros((n, b, 32), dtype=np.float32)
        e_phi_np = np.zeros((n, b, ke_max, 32), dtype=np.float32)
        e_w_np = np.zeros((n, b, ke_max), dtype=np.float32)
        known_e_np = np.zeros((n, b), dtype=np.float32)
        conf_e_np = np.zeros((n, b), dtype=np.float32)

        s_fixed_np = np.zeros((n, b, 32), dtype=np.float32)
        s_feat_np = np.zeros((n, b, ks_max, 34), dtype=np.float32)
        s_w_np = np.zeros((n, b, ks_max), dtype=np.float32)
        known_s_np = np.zeros((n, b), dtype=np.float32)
        conf_s_np = np.zeros((n, b), dtype=np.float32)

        m_vec_np = np.zeros((n, b, 20), dtype=np.float32)
        m_val_np = np.zeros((n, b, 20), dtype=np.bool_)
        illum_e_dep_np = np.zeros((n, b), dtype=np.bool_)

        for i in range(n):
            for j in range(b):
                (ef, ephi, ew, ke, ce), (sf, sfeat, sw, ks, cs), (mv, mval, ie) = info[
                    i
                ][j]
                e_fixed_np[i, j] = ef
                e_phi_np[i, j, : ephi.shape[0]] = ephi
                e_w_np[i, j, : ew.shape[0]] = ew
                known_e_np[i, j] = ke
                conf_e_np[i, j] = ce

                s_fixed_np[i, j] = sf
                s_feat_np[i, j, : sfeat.shape[0]] = sfeat
                s_w_np[i, j, : sw.shape[0]] = sw
                known_s_np[i, j] = ks
                conf_s_np[i, j] = cs

                m_vec_np[i, j] = mv
                m_val_np[i, j] = mval
                illum_e_dep_np[i, j] = ie

        # Grid log1p(dx_m, dy_m) per scene (Section 4.2 & 6.1).
        grid_np = np.zeros((n, 2), dtype=np.float32)
        for i, p_i in enumerate(pitch):
            if p_i is None:
                continue
            if isinstance(p_i, (tuple, list, np.ndarray)):
                dx, dy = float(p_i[0]), float(p_i[1])
            else:
                dx = dy = float(p_i)
            if np.isfinite(dx) and dx > 0.0:
                grid_np[i, 0] = math.log1p(dx)
            if np.isfinite(dy) and dy > 0.0:
                grid_np[i, 1] = math.log1p(dy)

        # Temporal fixed basis and modulation inputs (Section 3.2 & 3.3).
        t_fixed_np = np.zeros((n, b, 32), dtype=np.float32)
        t_phi_np = np.zeros((n, b, 1, 32), dtype=np.float32)
        t_w_np = np.zeros((n, b, 1), dtype=np.float32)
        known_t_np = np.zeros((n, b), dtype=np.float32)
        conf_t_np = np.zeros((n, b), dtype=np.float32)
        t_mod_np = np.zeros((n, b, 4), dtype=np.float32)

        # Support linear-composite temporal quadrature only when explicitly declared on band.
        kt_max = 1
        lin_comp_rows: list[tuple[int, int, float, float]] = []
        if dates is not None:
            for i in range(n):
                d_val = _parse_utc_days(dates[i])
                if d_val is None:
                    continue
                win_raw = None if windows is None else windows[i]
                win_days = (
                    float(win_raw)
                    if (
                        win_raw is not None
                        and np.isfinite(win_raw)
                        and float(win_raw) > 0.0
                    )
                    else None
                )
                phi_single = _t_basis_points(
                    np.array([d_val], dtype=np.float64), self._t_periods
                )[0]
                for j in range(b):
                    band = layouts[i][j]
                    lc_attr = getattr(band, "linear_composite", None)
                    known_t_np[i, j] = 1.0
                    conf_t_np[i, j] = 0.85 if win_days is not None else 1.0
                    if win_days is not None:
                        t_mod_np[i, j, 0] = math.log1p(win_days)
                        t_mod_np[i, j, 2] = 1.0
                    if lc_attr is not None:
                        t_mod_np[i, j, 1] = float(bool(lc_attr))
                        t_mod_np[i, j, 3] = 1.0

                    if bool(lc_attr) and win_days is not None:
                        kt_max = 32
                        lin_comp_rows.append((i, j, d_val, win_days))
                    else:
                        t_fixed_np[i, j] = phi_single.astype(np.float32)
                        t_phi_np[i, j, 0] = phi_single.astype(np.float32)
                        t_w_np[i, j, 0] = 1.0

        if kt_max > 1:
            t_phi_full = np.zeros((n, b, kt_max, 32), dtype=np.float32)
            t_w_full = np.zeros((n, b, kt_max), dtype=np.float32)
            t_phi_full[:, :, 0, :] = t_phi_np[:, :, 0, :]
            t_w_full[:, :, 0] = t_w_np[:, :, 0]
            q_offsets = (np.arange(kt_max, dtype=np.float64) + 0.5) / float(
                kt_max
            ) - 0.5
            for i, j, d_val, win_days in lin_comp_rows:
                # Analytical uniform linear-composite integral over [d - W/2, d + W/2].
                att = np.sinc(win_days / self._t_periods)
                phi_c = _t_basis_points(
                    np.array([d_val], dtype=np.float64), self._t_periods
                )[0]
                t_fixed_np[i, j] = np.concatenate(
                    [phi_c[:16] * att, phi_c[16:] * att]
                ).astype(np.float32)
                pts = d_val + win_days * q_offsets
                t_phi_full[i, j] = _t_basis_points(pts, self._t_periods).astype(
                    np.float32
                )
                t_w_full[i, j] = 1.0 / float(kt_max)
            t_phi_np, t_w_np = t_phi_full, t_w_full

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            e_fixed = torch.from_numpy(e_fixed_np).to(dev)
            e_phi = torch.from_numpy(e_phi_np).to(dev)
            e_w = torch.from_numpy(e_w_np).to(dev)
            known_e = torch.from_numpy(known_e_np).to(dev)
            conf_e = torch.from_numpy(conf_e_np).to(dev)

            s_fixed = torch.from_numpy(s_fixed_np).to(dev)
            s_feat = torch.from_numpy(s_feat_np).to(dev)
            s_w = torch.from_numpy(s_w_np).to(dev)
            known_s = torch.from_numpy(known_s_np).to(dev)
            conf_s = torch.from_numpy(conf_s_np).to(dev)

            t_fixed = torch.from_numpy(t_fixed_np).to(dev)
            t_phi = torch.from_numpy(t_phi_np).to(dev)
            t_w = torch.from_numpy(t_w_np).to(dev)
            known_t = torch.from_numpy(known_t_np).to(dev)
            conf_t = torch.from_numpy(conf_t_np).to(dev)
            t_mod_in = torch.from_numpy(t_mod_np).to(dev)

            m_vec = torch.from_numpy(m_vec_np).to(dev)
            m_val = torch.from_numpy(m_val_np).to(dev)
            illum_e_dep = torch.from_numpy(illum_e_dep_np).to(dev)
            grid = torch.from_numpy(grid_np).to(dev)[:, None, :].expand(n, b, 2)

            # Apply metadata masks (True = keep) before computing derived fields or learned bases.
            keep_e = m_dict["E"].float()
            keep_s = m_dict["S"].float()
            keep_t = m_dict["T"].float()
            keep_m = m_dict["M"]
            keep_grid = m_dict["grid"].float()

            known_e = known_e * keep_e
            conf_e = conf_e * keep_e
            e_fixed = e_fixed * known_e[..., None]

            known_s = known_s * keep_s
            conf_s = conf_s * keep_s
            s_fixed = s_fixed * known_s[..., None]

            known_t = known_t * keep_t
            conf_t = conf_t * keep_t
            t_fixed = t_fixed * known_t[..., None]

            grid = grid * keep_grid[..., None]

            # Populate derived slot 18 (spatial support confidence) only when both S and M are kept.
            s_slot_valid = (known_s > 0.0) & keep_m
            m_vec = m_vec.clone()
            m_val = m_val.clone()
            m_vec[..., 18] = torch.where(s_slot_valid, conf_s, torch.zeros_like(conf_s))
            m_val[..., 18] = s_slot_valid

            # Prevent masked E wavelength from leaking through radiance illumination flag (slot 1).
            clear_slot1 = illum_e_dep & (~m_dict["E"])
            m_vec[..., 1] = torch.where(
                clear_slot1, torch.zeros_like(m_vec[..., 1]), m_vec[..., 1]
            )
            m_val[..., 1] = m_val[..., 1] & (~clear_slot1)

            # Apply M mask: zero all mechanism slots and validity bits when M is masked.
            m_val = m_val & keep_m[..., None]
            m_vec = m_vec * m_val.float()

            # Shared E/S mechanism FiLM modulation (0.25 * tanh, strictly zero when no field is valid).
            has_m = m_val.any(dim=-1, keepdim=True).float()
            es_mod_in = torch.cat([m_vec, m_val.float()], dim=-1)  # [N, B, 40]
            raw_g_es, raw_b_es = self.mod_es(es_mod_in).chunk(2, dim=-1)
            gamma_es = (0.25 * torch.tanh(raw_g_es)) * has_m
            beta_es = (0.25 * torch.tanh(raw_b_es)) * has_m

            # Learned E basis: sum_j w_j * tanh((1 + gamma) * h_E(phi0(u_j)) + beta).
            he = self.h_e(e_phi)  # [N, B, K_e, 32]
            e_nodes = torch.tanh(
                (1.0 + gamma_es[:, :, None, :]) * he + beta_es[:, :, None, :]
            )
            e_learn = (e_nodes * e_w[..., None]).sum(dim=2) * known_e[..., None]

            # Learned S basis: sum_j w_j * tanh((1 + gamma) * h_S([phi0(r_j), asinh(r_j)]) + beta).
            hs = self.h_s(s_feat)  # [N, B, K_s, 32]
            s_nodes = torch.tanh(
                (1.0 + gamma_es[:, :, None, :]) * hs + beta_es[:, :, None, :]
            )
            s_learn = (s_nodes * s_w[..., None]).sum(dim=2) * known_s[..., None]

            if dates is None:
                flags = torch.stack(
                    [known_e, known_s, known_t, conf_e, conf_s, conf_t], dim=-1
                )
                return torch.cat(
                    [
                        e_fixed,
                        e_learn,
                        s_fixed,
                        s_learn,
                        torch.zeros_like(e_fixed).repeat(1, 1, 2),
                        flags,
                        grid,
                    ],
                    dim=-1,
                )

            # Independent T modulation (only window & composite type; zero when date/T masked or no window).
            t_mod_masked = t_mod_in * known_t[..., None]
            has_t_mod = (t_mod_masked[..., 2:3] + t_mod_masked[..., 3:4]).clamp_max(1.0)
            raw_g_t, raw_b_t = self.mod_t(t_mod_masked).chunk(2, dim=-1)
            gamma_t = (0.25 * torch.tanh(raw_g_t)) * has_t_mod
            beta_t = (0.25 * torch.tanh(raw_b_t)) * has_t_mod

            ht = self.h_t(t_phi)  # [N, B, K_t, 32]
            t_nodes = torch.tanh(
                (1.0 + gamma_t[:, :, None, :]) * ht + beta_t[:, :, None, :]
            )
            t_learn = (t_nodes * t_w[..., None]).sum(dim=2) * known_t[..., None]

            flags = torch.stack(
                [known_e, known_s, known_t, conf_e, conf_s, conf_t], dim=-1
            )  # [N, B, 6]
            return torch.cat(
                [e_fixed, e_learn, s_fixed, s_learn, t_fixed, t_learn, flags, grid],
                dim=-1,
            )

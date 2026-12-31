"""Sensor-free operator features; wavelengths in micrometres, distances in metres."""

from datetime import date
from functools import lru_cache
import math
import numpy as np
import torch
from torch import nn
from .data import params

UNITS = {"um": 1, "µm": 1, "μm": 1, "nm": 1e-3, "m": 1e6, "cm": 1e4}
# Physical semantics only. No instrument or dataset identifiers.
PRODUCTS = ("reflectance", "radiance", "lst", "gamma0", "sigma0", "dn")
POL = {
    "H": (1, 0, 0),
    "V": (-1, 0, 0),
    "R": (0, 0, 1),
    "L": (0, 0, -1),
    "D": (0, 1, 0),
    "A": (0, -1, 0),
    "unpolarized": (0, 0, 0),
    "insensitive": (0, 0, 0),
}


def stokes(s):
    if isinstance(s, tuple):
        if len(s) != 3 or np.linalg.norm(s) > 1.000001:
            raise ValueError(s)
        return [*s, 1, 0, 0]
    return [
        *POL.get(s, (0, 0, 0)),
        int(s in POL),
        int(s == "unpolarized"),
        int(s == "insensitive"),
    ]


@lru_cache(2048)
def spectrum(p):
    if p.srf.samples:
        a = np.array(p.srf.samples)
        x = a[:, 0] * UNITS[p.srf.unit]
        w = a[:, 2].clip(0) * a[:, 3].clip(0)
    elif p.center.summary:
        c = p.center.summary[0] * UNITS[p.center.unit]
        b = (
            p.bandwidth.summary[0] * UNITS[p.bandwidth.unit]
            if p.bandwidth.summary
            else 0
        )
        t, w = np.polynomial.legendre.leggauss(16)
        x = c + t * b / 2
    else:
        return np.zeros((16, 2), "f"), [0.0] * 5
    ok = (x > 0) & (w > 0) & np.isfinite(x + w)
    if not ok.any():
        return np.zeros((16, 2), "f"), [0.0] * 5
    u = np.log(x[ok])
    w = w[ok] / w[ok].sum()
    mu = w @ u
    sd = np.sqrt(w @ (u - mu) ** 2)
    # Equal-mass quadrature with conditional bin means; moments above use full SRF.
    edges = np.linspace(0, 1, 17)
    r = w.cumsum()
    l = r - w
    mass = (np.minimum(edges[1:, None], r) - np.maximum(edges[:-1, None], l)).clip(0)
    return np.stack([(mass @ u) / mass.sum(1), mass.sum(1)], 1).astype("f"), [
        mu,
        sd,
        1,
        float(bool(p.srf.samples)),
        float(bool(p.bandwidth.summary or p.srf.samples)),
    ]


def pair(x):
    if isinstance(x, (list, tuple)):
        return x[0], x[-1]
    return x, x


_META_KEYS = (
    "psf_xy_m",
    "incidence_deg",
    "view_zenith_deg",
    "view_azimuth_deg",
    "sun_zenith_deg",
    "sun_azimuth_deg",
    "excitation",
    "detector",
    "processing_level",
)


def _hashable(v):
    if isinstance(v, list):
        return tuple(_hashable(x) for x in v)
    return v


@lru_cache(4096)
def _feature_cached(b, pitch_key, native, meta_key):
    meta = dict(zip(_META_KEYS, meta_key))
    p = b.physics
    nodes, feat = spectrum(p)
    u = b.quantity

    def log(x):
        return math.log(max(x, 1e-9)) if x else 0.0

    # Missing PSF is never replaced with the pixel pitch.
    psf = meta.get("psf_xy_m")
    px, py = pair(pitch_key)
    nx, ny = pair(p.gsd.summary or native)
    fx, fy = pair(psf)
    spatial = [log(t) for t in (nx, ny, px, py, fx, fy)] + [
        float(bool(x)) for x in (nx, ny, px, py, fx, fy)
    ]
    angles = []
    for k in (
        "incidence_deg",
        "view_zenith_deg",
        "view_azimuth_deg",
        "sun_zenith_deg",
        "sun_azimuth_deg",
    ):
        v = meta.get(k)
        r = math.radians(v or 0)
        angles.extend(
            [math.sin(r), math.cos(r) if v is not None else 0.0, float(v is not None)]
        )
    active = b.tx_pol is not None or u in ("gamma0", "sigma0")
    emission = u == "lst"
    reflected = u == "reflectance"
    excitation = meta.get("excitation")
    if excitation is None:
        excitation = (
            "active"
            if active
            else "thermal"
            if emission
            else "solar"
            if reflected
            else None
        )
    detect = meta.get("detector")
    if detect is None:
        detect = (
            "power"
            if active
            else "intensity"
            if u in ("reflectance", "lst", "radiance")
            else None
        )
    proc = meta.get("processing_level") or ""
    fields = (
        *feat,
        *spatial,
        *angles,
        *stokes(b.tx_pol),
        *stokes(b.rx_pol),
        *(float(excitation == k) for k in ("active", "thermal", "solar", None)),
        *(float(detect == k) for k in ("power", "intensity", "complex", None)),
        *(float(u == k) for k in PRODUCTS),
        float(u != "dn" and u in PRODUCTS),
        float(proc == "GRD"),
        float(proc == "RTC"),
        float(proc == "L2A" or proc == "L2SP"),
    )
    return nodes, fields


def feature(b, pitch, native, meta):
    pitch_key = tuple(pitch) if isinstance(pitch, (list, tuple)) else pitch
    meta_key = tuple(_hashable(meta.get(k)) for k in _META_KEYS)
    return _feature_cached(b, pitch_key, native, meta_key)


@lru_cache(4096)
def _temporal_cached(date_str, window, has_window_key):
    d = date.fromisoformat(date_str[:10]) if date_str else None
    t = 2 * math.pi * (d.timetuple().tm_yday - 1) / 365.2425 if d else 0.0
    return (
        (d - date(2000, 1, 1)).days / 365.2425 if d else 0.0,
        math.sin(t),
        math.cos(t) if d else 0.0,
        float(d is not None),
        math.log1p(window or 0),
        float(has_window_key or bool(window)),
    )


def temporal(v, meta):
    return _temporal_cached(v.date, v.window, "window_days" in meta)


@lru_cache(2048)
def _dup_matrix(bands):
    return tuple(
        tuple(
            float(i == j or (a == b and bool(a.physics.center.summary)))
            for j, b in enumerate(bands)
        )
        for i, a in enumerate(bands)
    )


def physical(views, metadata, device):
    n = len(views)
    width = max(len(v.bands) for v in views)
    x = np.zeros((n, width, 16, 2), dtype=np.float32)
    z = np.zeros((n, width, 62), dtype=np.float32)
    t = np.empty((n, 6), dtype=np.float32)
    dup = np.zeros((n, width, width), dtype=np.float32)
    for idx, (v, m) in enumerate(zip(views, metadata, strict=True)):
        nb = len(v.bands)
        p = v.pitch
        pitch_key = tuple(p) if isinstance(p, (list, tuple)) else p
        meta_key = tuple(_hashable(m.get(k)) for k in _META_KEYS)
        natives = v.band_native_m
        for j, b in enumerate(v.bands):
            nodes, fields = _feature_cached(b, pitch_key, natives[j], meta_key)
            x[idx, j] = nodes
            z[idx, j] = fields
        t[idx] = _temporal_cached(v.date, v.window, "window_days" in m)
        dup[idx, :nb, :nb] = _dup_matrix(v.bands)
    return tuple(torch.from_numpy(k).to(device) for k in (x, z, t, dup))


class Operator(nn.Module):
    def __init__(self):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(3, 48), nn.SiLU(), nn.Linear(48, 32))
        self.shared = nn.Sequential(
            nn.Linear(62 + 32, 128), nn.SiLU(), nn.Linear(128, 128), nn.LayerNorm(128)
        )
        self.entry_role = nn.Linear(128, 128)
        self.predict_role = nn.Linear(134, 128)

    def forward(self, raw):
        nodes, f, t, _ = raw
        u, w = nodes.unbind(-1)
        h = self.phi(torch.stack([u / 12, torch.tanh(u), torch.tanh(u * 3)], -1))
        shared = self.shared(torch.cat([f, (h * w[..., None]).sum(-2)], -1))
        time = t[:, None].expand(-1, f.size(1), -1)
        return self.entry_role(shared), self.predict_role(torch.cat([shared, time], -1))


def relative(src, dst, idx):
    # Per query: relative spectral moments, native & work scale, geometry, polarization,
    # and signed time. Never suppress the learned endpoints for unlike mechanisms.
    _, s, t, _ = src
    _, b, u, _ = dst
    i, j = idx.T
    delta = b[:, :, :44] - s[i, :, :44]
    ok = b[:, :, 2] * s[i, :, 2]
    delta[..., :2] *= ok[..., None]
    delta[..., 5:11] *= b[:, :, 11:17] * s[i, :, 11:17]
    dt = (u - t[i]) * (u[:, 3:4] * t[i, 3:4])
    dt[:, 4:5] = (u[:, 4:5] - t[i, 4:5]) * u[:, 5:6] * t[i, 5:6]
    return torch.cat([delta, dt[:, None].expand(-1, delta.size(1), -1)], -1)

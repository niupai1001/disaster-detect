"""One joint Fourier measurement operator. All wavelengths in um, lengths in m, time in days.

The 64 complex coordinates share the same frequency index. Products below
evaluate a joint integral under a separable response approximation, not
three learned axis encoders. Paired response nodes override this assumption.
Only quadrature is cached. The trainable phase and kernel generator stay live.
"""

import math
from datetime import date
from functools import lru_cache

import numpy as np
import torch
from torch import nn

from .data import DEST, read

UNITS = {"um": 1, "µm": 1, "μm": 1, "nm": 1e-3, "m": 1e6, "cm": 1e4, "mm": 1e3}
LENGTH = {"m": 1.0, "km": 1e3, "cm": 1e-2, "mm": 1e-3}
PRODUCTS = ("reflectance", "toa", "radiance", "lst", "gamma0", "sigma0", "dn")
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
ANGLES = (
    "incidence_deg",
    "view_zenith_deg",
    "view_azimuth_deg",
    "sun_zenith_deg",
    "sun_azimuth_deg",
)
N = 64
# Deterministic log-spaced test frequencies. No sensor, band or land class anchors.
# Permutations give mixed low/high frequencies instead of an aligned diagonal.
_j = np.arange(N)
OMEGA = np.geomspace(1.0, 512.0, N)
_az = np.pi * (3 - np.sqrt(5)) * _j
KXY = (2 * np.pi / np.geomspace(1.0, 65536.0, N)[(19 * _j) % N])[:, None] * np.stack(
    (np.cos(_az), np.sin(_az)), 1
)
OT = 2 * np.pi / np.geomspace(4.0, 365.2425 * 64, N)[(37 * _j) % N]
OT[::8] = 2 * np.pi / 365.2425
WINDOW_RATE = np.geomspace(0.125, 8, N)[(31 * _j + 7) % N] * np.cos(_az + 7)
LOG_SCALE = np.stack(
    [
        np.geomspace(0.125, 8, N)[(h * _j + o) % N] * np.cos(_az + o)
        for h, o in ((7, 1), (11, 2), (13, 3), (17, 4), (23, 5), (29, 6))
    ]
)
EPOCH = date(2000, 1, 1)
CONTEXT = 6 + 6 + 15 + 12 + len(PRODUCTS) + 8 + 2
# Context fields: spectral support, spatial availability, geometry, Stokes,
# product, excitation/detection, provenance for joint and PSF samples.
GEOM = slice(12, 27)


def stokes(p):
    if isinstance(p, (list, tuple)):
        if len(p) != 3 or not np.isfinite(p).all() or np.linalg.norm(p) > 1.000001:
            raise ValueError("Invalid Stokes coordinates")
        return [*p, 1.0, 0.0, 0.0]
    return [*POL.get(p, (0, 0, 0)), p in POL, p == "unpolarized", p == "insensitive"]


def pair(x):
    if isinstance(x, (list, tuple)):
        return x[0], x[-1]
    return x, x


def positive(x):
    if not math.isfinite(x) or x <= 0:
        raise ValueError("Nonpositive or nonfinite measurement scale")
    return x


def normalized(weights):
    if not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("Invalid response mass")
    return weights / weights.sum()


def expectation(phases, mass):
    # In the repository a response sample carries an explicit quadrature weight.
    return (normalized(mass)[:, None] * np.exp(1j * phases)).sum(0)


@lru_cache(4096)
def spectrum(p, applicable=True):
    """Quadrature on the complete observed curve, never on a synthetic passband."""
    c = (
        positive(p.center.summary[0] * UNITS[p.center.unit])
        if p.center.summary
        else None
    )
    w = (
        positive(p.bandwidth.summary[0] * UNITS[p.bandwidth.unit])
        if p.bandwidth.summary
        else None
    )
    srf = p.srf
    measured = applicable and bool(srf.samples) and srf.status == "observed"
    if measured:
        a = np.asarray(srf.samples, dtype=float)
        x = a[:, 0] * UNITS[srf.unit]
        if not np.isfinite(a).all() or np.any(x <= 0) or np.any(a[:, 3] < 0):
            raise ValueError("Invalid SRF coordinates")
        mass = np.maximum(0, a[:, 2]) * a[:, 3]
        moment = expectation(np.log(x)[:, None] * OMEGA, mass)
    elif c is not None:
        # Point evaluation of the reported centre/carrier; NOT an inferred SRF.
        moment = np.exp(1j * OMEGA * np.log(c))
    else:
        moment = np.ones(N, complex)
    fields = (
        math.log(c) if c else 0.0,
        math.log(w) if w else 0.0,
        bool(c),
        bool(w),
        bool(measured),
        applicable,
    )
    return moment, fields


@lru_cache(4096)
def spatial(p, pitch, native, reported):
    psf = getattr(p, "psf", None)
    factor = np.ones(N, complex)
    known = False
    size = reported
    if psf and psf.samples and psf.status == "observed":
        a = np.asarray(psf.samples, dtype=float)
        if not np.isfinite(a).all() or np.any(a[:, 3] < 0):
            raise ValueError("Invalid PSF coordinates")
        factor = expectation(
            (a[:, :2] * LENGTH[psf.unit]) @ KXY.T, np.maximum(0, a[:, 2]) * a[:, 3]
        )
        known = True
    if psf and psf.summary and size is None:
        size = tuple(t * LENGTH[psf.unit] for t in psf.summary[:2])
    raw = (*pair(native), *pair(pitch), *pair(size))
    logs = np.array(
        [math.log(positive(float(v))) if v is not None else 0.0 for v in raw]
    )
    flags = tuple(v is not None for v in raw)
    return factor, logs, flags, known


@lru_cache(4096)
def time_response(stamp, window, known_window, samples, uniform):
    d = date.fromisoformat(stamp[:10]) if stamp else None
    days = (d - EPOCH).days if d else 0
    window = float(window or 0.0)
    if window < 0 or not np.isfinite(window):
        raise ValueError("Invalid acquisition window")
    kernel = np.ones(N, complex)
    if samples:
        # Nodes are (day offset from the supplied reference date, mass).
        a = np.asarray(samples, float)
        if d is None or a.ndim != 2 or a.shape[1] != 2 or not np.isfinite(a).all():
            raise ValueError("Invalid time response")
        kernel = expectation(a[:, :1] * OT, a[:, 1])
    elif uniform and window:
        # A boxcar integral is valid ONLY for a declared uniform centred average.
        if d is None:
            raise ValueError("Missing reference date for average")
        kernel = np.sinc(OT * window / (2 * np.pi))
    # The window length is recorded even if actual weights are unknown.
    phase = days * OT + math.log1p(window) * WINDOW_RATE
    fields = (
        days / 365.2425,
        float(d is not None),
        math.log1p(window),
        float(known_window),
        float(bool(samples)),
        float(uniform),
    )
    return kernel * np.exp(1j * phase), fields


def joint_response(nodes):
    """Optional nonseparable (wavelength_um, x_m, y_m, day_offset, mass) rows."""
    a = np.asarray(nodes, dtype=float)
    if (
        a.ndim != 2
        or a.shape[1] != 5
        or np.any(a[:, 0] <= 0)
        or not np.isfinite(a).all()
    ):
        raise ValueError("Invalid joint response")
    return expectation(
        np.log(a[:, :1]) * OMEGA + a[:, 1:3] @ KXY.T + a[:, 3:4] * OT, a[:, 4]
    )


def feature(b, pitch, native, meta, temporal_moment, joint=None):
    p = b.physics
    u = b.quantity
    active = b.tx_pol is not None or u in ("sigma0", "gamma0")
    spectral, info = spectrum(p, not active and u != "lst")
    width = meta.get("psf_xy_m")
    psf, logs, flags, observed = spatial(
        p,
        tuple(pair(pitch)),
        tuple(pair(native)),
        None if width is None else tuple(pair(width)),
    )
    if joint is not None:
        spectral = joint_response(joint)
        psf = 1.0
    z = spectral * psf * temporal_moment * np.exp(1j * (logs @ LOG_SCALE))
    geometry = []
    for key in ANGLES:
        v = meta.get(key)
        a = math.radians(v or 0)
        geometry.extend(
            (math.sin(a), math.cos(a) if v is not None else 0.0, v is not None)
        )
    ex = meta.get("excitation")
    det = meta.get("detector")
    ctx = (
        *info,
        *flags,
        *geometry,
        *stokes(b.tx_pol),
        *stokes(b.rx_pol),
        *(u == k for k in PRODUCTS),
        *(ex == k for k in ("active", "thermal", "solar", None)),
        *(det == k for k in ("power", "intensity", "complex", None)),
        joint is not None,
        observed,
    )
    if len(ctx) != CONTEXT or not np.isfinite(ctx).all():
        raise ValueError("Invalid observation metadata")
    return np.r_[z.real, z.imag], (*ctx, *logs)


@lru_cache(1)
def vocab():
    return {tuple(x): j + 1 for j, x in enumerate(read(DEST / "census.json")["vocab"])}


def registration(b):
    """Exact channel registration for the ID control only, never a similarity rule."""
    a = b.physics.center
    um = round(a.summary[0] * UNITS[a.unit], 7) if a.summary else None
    return repr((b.quantity, um, b.tx_pol, b.rx_pol))


@lru_cache(1)
def identity_map():
    return read(DEST / "census.json")["identity_map"]


def physical(views, metadata, device, *, identity=False):
    n = len(views)
    w = max(len(v.bands) for v in views)
    z = np.zeros((n, w, 2 * N), "f")
    m = np.zeros((n, w, CONTEXT + 6), "f")
    t = np.zeros((n, 6), "f")
    ids = np.zeros((n, w), np.int64)
    for i, (v, meta) in enumerate(zip(views, metadata, strict=True)):
        samples = tuple(tuple(row) for row in (meta.get("temporal_samples") or ()))
        uniform = meta.get("temporal_response") == "uniform_centered"
        window = meta.get("window_days")
        window = v.window if window is None else window
        if uniform and (samples or not window):
            raise ValueError(
                "Supply either explicit acquisition weights or a positive uniform window"
            )
        time, t[i] = time_response(
            v.date,
            window,
            meta.get("window_days") is not None or bool(v.window),
            samples,
            uniform,
        )
        native = v.band_native_m
        # A supplied per-band footprint overrides nominal platform values. Retain
        # anisotropy where the View only exposes a legacy scalar fallback.
        if not v.native_bands:
            native = tuple(
                b.physics.gsd.summary or n for b, n in zip(v.bands, native, strict=True)
            )
        joint = meta.get("joint_response") or {}
        for j, b in enumerate(v.bands):
            band = meta.get("_band", j)
            nodes = joint.get(str(band), joint.get(band))
            if nodes is not None and (samples or uniform):
                raise ValueError("Duplicate time response for joint nodes")
            z[i, j], m[i, j] = feature(b, v.pitch, native[j], meta, time, nodes)
            # Identity is carried only for the ID control. The physical path never uses it.
            if identity:
                if meta.get("payload"):
                    ids[i, j] = vocab().get((meta["payload"], band), 0)
                else:
                    ids[i, j] = identity_map().get(registration(b), 0)
    return tuple(torch.from_numpy(a).to(device) for a in (z, m, t, ids))


class Operator(nn.Module):
    """A single complex moment vector; context rotates instead of diluting differences."""

    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        if mode == "id":
            # Do not move the random stream for the rest of the paired model.
            with torch.random.fork_rng(devices=[]):
                self.ids = nn.Embedding(len(vocab()) + 1, 2 * N)
                nn.init.normal_(self.ids.weight, std=2**-0.5)
        elif mode != "phys":
            raise ValueError(mode)
        self.phase = nn.Linear(CONTEXT + 6 + 6, N, bias=False)
        self.mix = nn.Linear(2 * N, 2 * N, bias=False)
        nn.init.orthogonal_(self.mix.weight)

    def forward(self, raw):
        z, m, t, idx = raw
        if self.mode == "id":
            z = self.ids(idx.long())
            # Retain unit, space and time controls, not measured band identity.
            m = m.clone()
            m[..., :6] = 0
            m[..., 27:39] = 0
        phase = self.phase(torch.cat((m, t[:, None].expand(-1, m.size(1), -1)), dim=-1))
        a, b = z.chunk(2, -1)
        c, s = phase.cos(), phase.sin()
        d = torch.cat((a * c - b * s, a * s + b * c), -1)
        return self.mix(d)


def relative(src, dst, idx):
    _, a, t, _ = src
    _, b, u, _ = dst
    i = idx[:, 0]
    a, t = a[i], t[i]
    dt = (u[:, 0] - t[:, 0]) * u[:, 1] * t[:, 1]
    dw = (u[:, 2] - t[:, 2]) * u[:, 3] * t[:, 3]
    scales = (b[..., -6:] - a[..., -6:]) * a[..., 6:12] * b[..., 6:12]
    angles = a[..., GEOM].unflatten(-1, (5, 3))
    target = b[..., GEOM].unflatten(-1, (5, 3))
    x, y, k = angles.unbind(-1)
    p, q, h = target.unbind(-1)
    geo = torch.stack(((p * y - q * x) * k * h, (p * x + q * y) * k * h, k * h), -1)
    return torch.cat(
        (
            torch.stack((dt, dw), -1)[:, None].expand(-1, a.size(1), -1),
            scales,
            geo.flatten(-2),
        ),
        -1,
    )

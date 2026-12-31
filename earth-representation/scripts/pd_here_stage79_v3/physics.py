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
EPOCH = date(2000, 1, 1)
CONTEXT = 6 + 6 + 15 + 21 + len(PRODUCTS) + 8 + 2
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
    # Catalog promotes only verified detector/platform means to observed.
    measured = (
        applicable
        and bool(srf.samples)
        and srf.status == "observed"
        and "derived_gaussian" not in srf.source.lower()
    )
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
    window = float(window) if window is not None else 0.0
    if window < 0 or not np.isfinite(window):
        raise ValueError("Invalid acquisition window")
    kernel = np.ones(N, complex)
    if samples:
        # Nodes are (day offset from the supplied reference date, mass).
        a = np.asarray(samples, float)
        if a.ndim != 2 or a.shape[1] != 2 or not np.isfinite(a).all():
            raise ValueError("Invalid time response")
        kernel = expectation(a[:, :1] * OT, a[:, 1])
    elif uniform and window:
        # A boxcar integral is valid ONLY for a declared uniform centred average.

        kernel = np.sinc(OT * window / (2 * np.pi))
    # The window length is recorded even if actual weights are unknown.
    angle = (
        2
        * math.pi
        * (d.timetuple().tm_yday - 1)
        / (date(d.year, 12, 31).timetuple().tm_yday)
        if d
        else 0.0
    )
    return kernel, (
        days,
        float(d is not None),
        math.log1p(window),
        float(known_window),
        float(bool(samples)),
        float(uniform),
        math.sin(angle),
        math.cos(angle) if d else 0.0,
    )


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


def natives(v):
    out = []
    for j, b in enumerate(v.bands):
        a = b.physics.gsd
        xy = (
            pair(v.native_bands[j])
            if v.native_bands
            else (
                tuple(t * LENGTH[a.unit] for t in pair(a.summary))
                if a.summary
                else pair(v.native)
            )
        )
        out.append(tuple(positive(float(x)) for x in xy))
    return tuple(out)


def feature(b, pitch, native, meta, time, joint=None, identity=False):
    p = b.physics
    active = b.tx_pol is not None or b.quantity in ("gamma0", "sigma0")
    if identity or b.quantity == "lst":
        spectral, info = np.ones(N, complex), (0.0,) * 6
    else:
        spectral, info = spectrum(p, not active)
    width = meta.get("psf_xy_m")
    psf, logs, flags, observed = spatial(
        p,
        tuple(pair(pitch)),
        tuple(native),
        None if width is None else tuple(pair(width)),
    )
    if joint is not None:
        if b.quantity == "lst":
            raise ValueError("LST has no wavelength nodes")
        if identity:
            a = np.asarray(joint, float)
            z = expectation(a[:, 1:3] @ KXY.T + a[:, 3:4] * OT, a[:, 4])
        else:
            z = joint_response(joint)
    else:
        z = spectral * psf * time
    geometry = []
    for key in ANGLES:
        v = meta.get(key)
        a = math.radians(v or 0)
        geometry.extend(
            (math.sin(a), math.cos(a) if v is not None else 0.0, v is not None)
        )
    ex, det = meta.get("excitation"), meta.get("detector")
    tx, rx = stokes(b.tx_pol), stokes(b.rx_pol)
    pol = (0.0,) * 15
    if not identity and (any(tx[:3]) or any(rx[:3])):
        pol = (*tx[:3], *rx[:3], *np.outer(tx[:3], rx[:3]).ravel())
    ctx = (
        *info,
        *flags,
        *geometry,
        *pol,
        *((0.0,) * 6 if identity else (*tx[3:], *rx[3:])),
        *(b.quantity == k for k in PRODUCTS),
        *(ex == k for k in ("active", "thermal", "solar", None)),
        *(det == k for k in ("power", "intensity", "complex", None)),
        joint is not None,
        observed,
    )
    if len(ctx) != CONTEXT or not np.isfinite(ctx).all():
        raise ValueError("Invalid fields")
    return np.r_[z.real, z.imag], (*ctx, *logs)


@lru_cache(1)
def vocab():
    return {tuple(x): j + 1 for j, x in enumerate(read(DEST / "census.json")["vocab"])}


def registration(b):
    """Exact channel registration for the ID control only, never a similarity rule."""
    a = b.physics.center
    um = a.summary[0] * UNITS[a.unit] if a.summary and b.quantity != "lst" else None
    return repr((b.quantity, um, b.tx_pol, b.rx_pol))


@lru_cache(1)
def identity_map():
    return read(DEST / "census.json")["identity_map"]


def channel_index(meta, j, count):
    if meta.get("band_indices") is not None:
        return meta["band_indices"][j]
    # Archive S2 four-band order B02,B03,B04,B08. Index in the full ten-band training layout.
    if (
        meta.get("payload") == "S2_MSI"
        and count == 4
        and meta.get("obs_id", "").startswith("o_s2:")
    ):
        return (0, 1, 2, 6)[j]
    return j


def physical(views, metadata, device, *, identity=False):
    n = len(views)
    w = max(len(v.bands) for v in views)
    z = np.zeros((n, w, 2 * N), "f")
    m = np.zeros((n, w, CONTEXT + 6), "f")
    t = np.zeros((n, 10), "f")
    ids = np.zeros((n, w), np.int64)
    for i, (v, meta) in enumerate(zip(views, metadata, strict=True)):
        samples = tuple(tuple(row) for row in (meta.get("temporal_samples") or ()))
        uniform = meta.get("temporal_response") == "uniform_centered"
        from .data import clock

        c = clock(meta, v)
        window = c["window_days"]
        if uniform and (samples or not window):
            raise ValueError(
                "Supply either explicit acquisition weights or a positive uniform window"
            )
        time, fields = time_response(
            c["acq_date"],
            window,
            window is not None,
            samples,
            uniform,
        )
        t[i] = (*fields, c["state"] == "instant", c["state"] == "unknown_composite")
        native = (meta["_native"],) if "_native" in meta else natives(v)
        joint = meta.get("joint_response") or {}
        for j, b in enumerate(v.bands):
            band = channel_index(
                meta, meta.get("_band", j), meta.get("_count", len(v.bands))
            )
            nodes = joint.get(str(band), joint.get(band))
            if nodes is not None and (samples or uniform):
                raise ValueError("Duplicate time response for joint nodes")
            z[i, j], m[i, j] = feature(
                b, v.pitch, native[j], meta, time, nodes, identity
            )
            # Identity is carried only for the ID control. The physical path never uses it.
            if identity:
                ids[i, j] = register(meta, band, b)[0]
    return tuple(torch.from_numpy(a).to(device) for a in (z, m, t, ids))


def register(meta, band, b):
    if meta.get("payload"):
        k = vocab().get((meta["payload"], band))
        state = "unknown"
    else:
        k = (
            identity_map().get(registration(b))
            if b.physics.center.summary and b.quantity != "lst"
            else None
        )
        state = (
            "conflict"
            if k == 0
            else ("missing" if not b.physics.center.summary else "unknown")
        )
    return (
        (k, "unique")
        if k
        else (
            -(PRODUCTS.index(b.quantity) + 1)
            if b.quantity in PRODUCTS
            else -len(PRODUCTS) - 1,
            state,
        )
    )


def complex_product(z, w, conjugate=False):
    a, b = z.chunk(2, -1)
    x, y = w.chunk(2, -1)
    if conjugate:
        y = -y
    return torch.cat([a * x - b * y, b * x + a * y], -1)


SUPPORT = 5
STATE = CONTEXT - 30 - 1 + SUPPORT
CALENDAR = 4
AUX = CALENDAR + 30 + STATE
REL = 2 * (2 + 6) + len(ANGLES) * 3
PAIR = 6 * N + 2 * AUX + REL


def fields(raw):
    _, m, t, _ = raw
    pol = m[..., 27:42]
    geom = m[..., GEOM]
    date = torch.stack([torch.asinh(t[:, 0] / 365.2425), t[:, 1], t[:, 6], t[:, 7]], -1)
    support = t[:, [3, 4, 5, 8, 9]][:, None].expand(-1, m.size(1), -1)
    state = torch.cat([m[..., :1], m[..., 2:12], m[..., 42:CONTEXT], support], -1)
    scales = torch.cat(
        [m[..., -6:], m[..., 1:2], t[:, None, 2:3].expand(-1, m.size(1), -1)], -1
    )
    return (
        state,
        pol,
        scales,
        torch.cat([state, pol, geom, date[:, None].expand(-1, m.size(1), -1)], -1),
    )


class Operator(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        if mode == "id":
            with torch.random.fork_rng(devices=[]):
                self.ids = nn.Embedding(len(vocab()), 2 * N)
                nn.init.normal_(self.ids.weight, std=2**-0.5)
            quantities = read(DEST / "census.json").get(
                "quantities", [""] * len(vocab())
            )
            rows = torch.tensor(
                [[q == name for q in quantities] for name in (*PRODUCTS, None)],
                dtype=torch.float,
            )
            rows[rows.sum(1) == 0] = 1
            self.register_buffer("fallback", rows / rows.sum(1, True))
        elif mode != "phys":
            raise ValueError(mode)
        self.phase = nn.Linear(STATE + 1, N, bias=False)
        self.pol_phase = nn.Linear(15, N, bias=False)
        nn.init.normal_(self.pol_phase.weight, std=math.pi / 4)
        self.scale = nn.Linear(8, N, bias=False)
        self.mix = nn.Linear(2 * N, 2 * N, bias=False)
        nn.init.orthogonal_(self.mix.weight)

    def coordinates(self, raw):
        z, m, t, idx = raw
        if self.mode == "id":
            table = torch.cat([self.ids.weight, self.fallback @ self.ids.weight])
            z = complex_product(
                z, table[torch.where(idx > 0, idx - 1, len(self.ids.weight) - idx - 1)]
            )
        energy = z.square().sum(-1, True)
        state, pol, scale, _ = fields(raw)
        phi = (
            self.phase(torch.cat([state, energy / N], -1))
            + self.pol_phase(pol)
            + math.pi / 8 * self.scale(scale).tanh()
        )
        return complex_product(
            z * ((N + 1) / (1 + energy)).sqrt(), torch.cat([phi.cos(), phi.sin()], -1)
        )

    def forward(self, raw):
        return self.mix(self.coordinates(raw))


def relative(src, dst, idx):
    _, a, t, _ = src
    _, b, u, _ = dst
    i = idx[:, 0]
    a, t = a[i], t[i]
    dt = u[:, 1] * t[:, 1]
    dw = u[:, 3] * t[:, 3]
    active = a[..., 6:12] * b[..., 6:12]

    def expand(x):
        return x[:, None, None].expand(-1, a.size(1), 1)

    x, y, k = a[..., GEOM].unflatten(-1, (len(ANGLES), 3)).unbind(-1)
    p, q, h = b[..., GEOM].unflatten(-1, (len(ANGLES), 3)).unbind(-1)
    geo = torch.stack(((p * y - q * x) * k * h, (p * x + q * y) * k * h, k * h), -1)
    return torch.cat(
        [
            expand(torch.asinh(u[:, 0] - t[:, 0]) * dt),
            expand((u[:, 2] - t[:, 2]) * dw),
            (b[..., -6:] - a[..., -6:]) * active,
            expand(dt),
            expand(dw),
            active,
            geo.flatten(-2),
        ],
        -1,
    )

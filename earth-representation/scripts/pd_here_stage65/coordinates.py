"""Dimensionless isometric lifts. Axis masks travel separately."""

import operator
from datetime import UTC, datetime
from functools import lru_cache, reduce

import numpy as np
from pd_here_vnext.measurement import descriptor, phys

DOMAINS = ("reflectance", "gamma0", "lst", "dn", "toa", "radiance")
# Normalized Walsh matrix, no learned scale, sign clipping or translation.
H = np.ones((1, 1))
while len(H) < 64:
    H = np.block([[H, H], [H, -H]])
H = (H / 8).astype("f")


def lift(x):
    return np.asarray(x, "f") @ H[: len(x)]


def stokes(p, active):
    if p is None:
        return [0, 0, 0, int(active), int(not active)]
    s = (
        {"V": (-1, 0, 0), "H": (1, 0, 0), "L": (0, 0, -1), "R": (0, 0, 1)}[p]
        if isinstance(p, str)
        else p
    )
    if not np.isclose(np.linalg.norm(s), 1):
        raise ValueError("Stokes")
    return [*s, 0, 0]


@lru_cache(8192)
def electromagnetic(b):
    a = phys(b)
    q = getattr(b, "quantity", "reflectance")
    known = bool(a.center.summary)
    width = bool(a.bandwidth.summary)
    scale = {"nm": 0.001, "um": 1, "µm": 1, "μm": 1, "m": 1e6, "cm": 1e4}
    ratio = (
        (
            a.bandwidth.summary[0]
            * scale[a.bandwidth.unit]
            / (a.center.summary[0] * scale[a.center.unit])
        )
        if known and width
        else 0
    )
    # descriptor(Physics) performs response-weighted quadrature in log wavelength.
    spectrum = descriptor(a)[:25] if known else np.zeros(25)
    pol = reduce(
        operator.iadd,
        (stokes(getattr(b, k, None), q == "gamma0") for k in ("tx_pol", "rx_pol")),
        [],
    )
    return lift(
        [
            *spectrum,
            np.log1p(ratio),
            known,
            width,
            bool(a.srf.samples),
            getattr(a.srf, "status", None) == "measured",
            *pol,
            *np.eye(len(DOMAINS))[DOMAINS.index(q)],
        ]
    )


@lru_cache(4096)
def temporal(date, window):
    if not date:
        return np.zeros(64, "f")
    t = datetime.fromisoformat(date)
    t = t.replace(tzinfo=UTC) if t.tzinfo is None else t.astimezone(UTC)
    y = datetime(t.year, 1, 1, tzinfo=UTC)
    phase = 2 * np.pi * (t - y) / (y.replace(year=y.year + 1) - y)
    return lift(
        [
            (t.timestamp() / 86400 - 10957) / 365.2425,
            np.cos(phase),
            np.sin(phase),
            np.log1p(window),
        ]
    )


def point(v, x=0.0, y=0.0):
    e = np.stack([electromagnetic(b) for b in v.bands])
    ok = bool(v.pitch and v.native)
    s = (
        lift([x / 1000, y / 1000, np.log(v.native), np.log(v.pitch)])
        if ok
        else np.zeros(64, "f")
    )
    t = temporal(v.date, v.window)
    p = np.concatenate([e, np.broadcast_to(s, e.shape), np.broadcast_to(t, e.shape)], 1)
    flags = np.array(
        [[bool(phys(b).center.summary), ok, bool(v.date)] for b in v.bands]
    )
    return p, flags


def displacement(a, b):
    x, m = point(a)
    y, n = point(b)
    valid = m.all(0) & n.all(0)
    return (y.mean(0) - x.mean(0)) * valid.repeat(64), valid


@lru_cache(4096)
def layout_table(layout):
    e = np.stack(list(map(electromagnetic, layout)))
    order = sorted(range(len(e)), key=lambda i: tuple(e[i]))
    return (
        e[order],
        order,
        [DOMAINS.index(getattr(layout[i], "quantity", "reflectance")) for i in order],
    )

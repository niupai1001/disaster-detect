from datetime import date
from functools import lru_cache

import numpy as np
import torch
from pd_here_stage79_v2.split_rules import protected


def days(x, y):
    from .data import clock

    x, y = clock(x), clock(y)
    if not x["acq_date"] or not y["acq_date"]:
        return None
    return (
        date.fromisoformat(y["acq_date"][:10]) - date.fromisoformat(x["acq_date"][:10])
    ).days


def stratum(x, y):
    a, b = x["payload"], y["payload"]
    if protected(a, b):
        return "held"
    if {a, b} in ({"L8_OLI", "L8_TIRS"}, {"L9_OLI2", "L9_TIRS2"}) and days(x, y) == 0:
        return "landsat"
    return "temporal" if a == b else "seen"


def eligible(x, y, exclude=False):
    dt = days(x, y)
    if dt is None:
        return False
    from .data import clock

    windows = [clock(a)["window_days"] for a in (x, y)]
    if None in windows:
        return False
    w = max(windows)
    k = stratum(x, y)
    return (
        k != "held"
        and not (exclude and k == "landsat")
        and ((abs(dt) <= 7 and w <= 7) or (k == "temporal" and w <= 16))
    )


@lru_cache(48)
def overlay(n, g, m, h):
    # Intersect both native crop pixel lattices in metres. Keep true target token origins including padding.
    lo = min(n * g, m * h) / 2
    e = np.unique(
        np.round(
            np.clip(
                np.r_[(np.arange(n + 1) - n / 2) * g, (np.arange(m + 1) - m / 2) * h],
                -lo,
                lo,
            ),
            8,
        )
    )
    mid = (e[1:] + e[:-1]) / 2
    i, j = [
        np.floor(mid / p + k / 2).astype("i").clip(0, k - 1)
        for p, k in ((g, n), (h, m))
    ]

    def flat(x, k):
        return (x[:, None] * k + x).ravel()

    return (
        flat(i, n),
        flat(j, m),
        np.outer(np.diff(e), np.diff(e)).ravel(),
        [
            (
                flat((i + (224 - n) // 2) // st, 224 // st),
                flat((j + (224 - m) // 2) // st, 224 // st),
            )
            for st in (16, 32)
        ],
    )


def latent(a, b, vis):
    i, j, w, levels = overlay(a.n, a.pitch, b.n, b.pitch)
    mass = w * (a.q.any(0).numpy().ravel()[i] & b.q.any(0).numpy().ravel()[j])
    seen = mass * vis.any(0).numpy().ravel()[i]
    for (src, dst), side in zip(levels, (14, 7)):
        n = side**2
        # A coarse source token cannot supervise independent finer target tokens.
        if (224 // side) * a.pitch > (224 // side) * b.pitch + 1e-6:
            yield tuple(
                torch.empty(0, dtype=dt)
                for dt in (torch.long, torch.float, torch.long, torch.long, torch.float)
            )
            continue
        full = np.bincount(dst, mass, minlength=n)
        den = np.bincount(dst, seen, minlength=n)
        ok = (full >= 0.8 * (224 // side * b.pitch) ** 2 - 1e-6) & (den > 1e-6)
        ids = np.flatnonzero(ok)
        keep = ok[dst] & (seen > 0)
        k = dst[keep] * n + src[keep]
        u, inv = np.unique(k, return_inverse=True)
        weight = (
            np.bincount(inv.ravel(), seen[keep]) / den[u // n]
            if len(u)
            else np.array([])
        )
        yield tuple(
            torch.as_tensor(t, dtype=dt)
            for t, dt in zip(
                (ids, den[ids], np.searchsorted(ids, u // n), u % n, weight),
                (torch.long, torch.float, torch.long, torch.long, torch.float),
            )
        )


def evaluate(x, y):
    from .data import clock

    return days(x, y) is not None and all(
        clock(o)["window_days"] is not None for o in (x, y)
    )


def lineage(x, y):
    if {x["payload"], y["payload"]} in ({"L8_OLI", "L8_TIRS"}, {"L9_OLI2", "L9_TIRS2"}):
        return (
            "cross_day"
            if days(x, y) != 0
            else (
                "same_product"
                if x.get("parent_product")
                and x["parent_product"] == y.get("parent_product")
                else "same_day_proxy"
            )
        )
    return "other"

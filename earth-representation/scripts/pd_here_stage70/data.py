"""One local metric frame per aligned pair. Keep raster pitch distinct from nominal support."""

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from pd_here_stage65.panel import FAST, GOLD, ROOT, SSL, arr
from pd_here_vnext.measurement import Band


@dataclass(frozen=True)
class View:
    x: torch.Tensor
    q: torch.Tensor
    bands: tuple
    pitch: float
    native: float
    date: str | None
    offset: float = 0.0
    window: float = 0.0
    native_bands: tuple = ()

    @property
    def band_native_m(self):
        if self.native_bands:
            return self.native_bands
        from pd_here_vnext.measurement import phys

        return tuple(
            max(phys(b).gsd.summary or (self.native,))
            if self.unit == "reflectance"
            else self.native
            for b in self.bands
        )

    @property
    def band_scale(self):
        return tuple(max(1, round(w / self.pitch)) for w in self.band_native_m)

    @property
    def unit(self):
        return self.bands[0].quantity

    @property
    def n(self):
        return self.x.size(-1)

    def hide(self, m):
        q = self.q & ~m
        return replace(self, x=self.x.masked_fill(~q, 0), q=q)

    def packed(self):
        from pd_here_vnext.data import pack

        l = (224 - self.n) // 2

        def pad(t):
            return pack(F.pad(t[None], (l, 224 - self.n - l) * 2))

        return pad(self.x), pad(self.q)


def sensor(c, w, g):
    from encoder_v4.data import Attribute, Physics

    def attr(v):
        return (
            Attribute("estimated", "um", "nominal passband", (v,)) if v else Attribute()
        )

    return Physics(
        center=attr(c),
        bandwidth=attr(w),
        gsd=Attribute("estimated", "m", "nominal", (g, g)),
    )


def radar():
    return tuple(Band(sensor(55465.76, 575, 20), "gamma0", "V", rx) for rx in "VH")


def thermal():
    return (Band(sensor(10.895, 0.59, 100), "lst"),)


def view(x, q, b, p, n, t, db=False):
    x = torch.as_tensor(np.array(x, dtype="f"))
    q = torch.as_tensor(np.array(q, dtype=bool)).expand_as(x) & x.isfinite()
    x = torch.where(q, x, 0.0)
    if db:
        x = 10 ** (x / 10)
    assert len(b) == len(x) and x.shape[-2] == x.shape[-1] <= 224
    return View(x.masked_fill(~q, 0), q, tuple(b), p, n, t)


@lru_cache(None)
def gold_file(key, n):
    shape = {"sr_f16": (6, 88, 88), "st_f16": (1, 88, 88), "valid_u8": (88, 88)}[key]
    return np.memmap(
        GOLD / (key + ".mmap"),
        mode="r",
        dtype="uint8" if key == "valid_u8" else "float16",
        shape=(n, *shape),
    )


def gold(p, i):
    t = p.gold[i]["landsat_datetime"]

    def get(k):
        return gold_file(k, len(p.gold))[i]

    q = get("valid_u8")
    return view(get("sr_f16"), q, tuple(map(Band, p.opt.spec[1])), 30, 30, t), view(
        get("st_f16"), q, thermal(), 30, 100, t
    )


def pair(p, k, r):
    i, a, b = r["i"], r["a"], r["b"]
    s = tuple(map(Band, p.opt.spec[0]))
    if k == "s2_hls":
        from pd_here_stage65.panel import HLS

        def read_hls(key, date, pitch):
            return view(
                arr(HLS, key + "_refl")[tuple(i)],
                arr(HLS, key + "_valid")[tuple(i)],
                s,
                pitch,
                pitch,
                date,
            )

        return read_hls("s2", a, 10), read_hls("hls", b, 30)
    if k == "gold":
        return gold(p, i)
    if k == "ssl_sar":

        def get(key):
            return arr(SSL, key)[tuple(i)]

        x = get("s2_u16").astype("f") / 10000
        y = get("s1_f16")
        return view(x, (get("s2_cloud_u8") == 0) & (x > 0), s, 10, 10, a), view(
            y, np.isfinite(y), radar(), 10, 20, b, True
        )
    sync = k.startswith("sync")
    path = p.fast[i]["s2_landsat_cache"] if sync else p.pairs[k][i]["cache"]
    with np.load(ROOT / path) as z:
        d, e = map(float, z["spacing_xy_m"])
        assert abs(d - e) < 1e-4

        def optical(key, bands, n, date):
            return view(
                z[key], np.unpackbits(z[key + "_qa"], axis=-1), bands, d, n, date
            )

        left = optical("s2", s, 10, a)
        if sync:
            sar = k == "sync_sar"
            right = view(
                arr(FAST, "s1_db_f16" if sar else "th_kelvin_f16")[i],
                arr(FAST, "s1_valid_u8" if sar else "th_valid_u8")[i],
                radar() if sar else thermal(),
                d if sar else 30,
                20 if sar else 100,
                b,
                sar,
            )
        else:
            if k == "s2_landsat":
                bands = tuple(map(Band, p.opt.spec[1]))
            elif k == "s2_modis":
                bands = tuple(
                    Band(sensor(c / 1000, w / 1000, 500))
                    for c, w in zip(
                        [645, 858, 469, 555, 1240, 1640, 2130],
                        [50, 35, 20, 20, 20, 24, 50],
                    )
                )
            else:
                bands = tuple(
                    Band(sensor(c, None, 1), "dn") for c in (0.66, 0.55, 0.48, 0.83)
                )
            right = optical("source", bands, p.pairs[k][i].get("native_gsd_m", 30), b)
    if k == "s2_modis":
        right = replace(right, window=8.0, native=500.0)
    return left, right


def evidence(v):
    return replace(v, x=v.x.asinh()) if v.unit == "gamma0" else v


def single(p, key):
    """Historical single-only cache, already on its working grid. Never use as a geographic peer."""
    unit = "dn" if p.single[key].endswith("_dn") else "reflectance"
    bands = tuple(Band(b, unit) for b in p.opt.bands[key])

    def unpack(field):
        e = p.opt.meta[key]["fields"][field]
        x = p.opt.raw[field][e["offset"] : e["offset"] + e["count"]]
        return (
            x.reshape(56, 56, len(bands), 4, 4)
            .transpose(2, 0, 3, 1, 4)
            .reshape(len(bands), 224, 224)
        )

    geo = p.opt.geo[key]
    # For self-reconstruction retain pixel indices; the larger axis ratio bounds both supports.
    pitch = min(geo["spacing_yx_m"])
    native = max(max(yx) for yx in geo["native_yx_m"])
    band_m = tuple(float(max(b.physics.gsd.summary)) for b in bands)
    assert len(band_m) == len(bands)
    return replace(
        view(unpack("target"), unpack("valid"), bands, pitch, native, None),
        native_bands=band_m,
    )


def members(p):
    yield from (("single", str(i)) for i in sorted(p.single))
    for k, rows in sorted(p.pool.items()):
        yield from ((k, i) for i in range(len(rows)))


def materialize(p, key):
    k, i = key
    return (single(p, i),) if k == "single" else pair(p, k, p.pool[k][i])


def preload(p, stats=False):
    """Keep FP32 CPU views. OS file pages for the immutable source can be evicted."""
    from concurrent.futures import ThreadPoolExecutor

    def get(key):
        views = materialize(p, key)
        values = []
        for v in views:
            if not stats:
                continue
            z = evidence(v)
            # One fixed quota per view, evenly spaced quantiles of valid raster indices.
            a = z.x.numpy().ravel()
            idx = np.flatnonzero(z.q.numpy())
            if not len(idx):
                p.empty.append((key, v.unit))
                continue
            values.append((v.unit, a[idx[np.arange(256) * len(idx) // 256]]))
        return key, views, values

    p.resident = {}
    p.empty = []
    samples = defaultdict(list)
    with ThreadPoolExecutor(10) as pool:
        for key, views, values in pool.map(get, members(p)):
            p.resident[key] = views
            for unit, a in values:
                samples[unit].append(a)
    return samples


def fit(p):
    samples = preload(p, True)
    stats = {}
    for k, values in samples.items():
        x = np.concatenate(values)
        l, m, h = np.quantile(x, [0.25, 0.5, 0.75])
        scale = float(h - l) or float(x.std())
        assert np.isfinite(scale) and scale > 0
        stats[k] = [float(m), scale, len(x)]
    assert sum(x[2] for x in stats.values()) == 256 * (
        len(p.single) + 2 * sum(map(len, p.pool.values())) - len(p.empty)
    )
    return stats


def diagnostic_ids(p, count=48):
    import random

    from pd_here_stage65.panel import OUT, read

    fp = read(OUT / "stage6_preflight/single_footprints.json")
    ids = sorted(p.single)
    random.Random(6700).shuffle(ids)
    boxes = []
    selected = []
    for k in ids:
        v = p.resident["single", k][0]
        if (
            len(v.bands) < 9
            or v.unit != "reflectance"
            or v.n != 224
            or v.q[:, 48:176, 48:176].float().mean() <= 0.5
        ):
            continue
        x, y, r, t = fp[k]
        if any(
            x <= u + 0.01 and r >= a - 0.01 and y <= w + 0.01 and t >= b - 0.01
            for a, b, u, w in boxes
        ):
            continue
        boxes.append(fp[k])
        selected.append(k)
        if len(selected) == count:
            return selected
    raise ValueError(("insufficient separated parents", len(selected)))

"""Physical arrays only. All product-specific decoding ends here."""

import hashlib, json, math, random, threading
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from pd_here_stage68.data import View
from pd_here_stage76.data_eo30k import (
    Data,
    archive,
    acquisition,
    OPT,
    view,
    Band,
    sensor,
)
from pd_here.data import CompactData
from pd_here_stage73c import sample_view
from pd_here_vnext.data import pack as pack_patches
from eo73_batched.support import Cells, layout

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/pd_here_s60/stage79_v2"


def read(p):
    return json.loads(p.read_bytes())


def save(p, x):
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(x, ensure_ascii=False, allow_nan=False), encoding="utf8")
    t.replace(p)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


# Values here describe stored arrays: the other archives already contain decoded K,
# linear power, radiance or reflectance and are read by the verified storage adapters.
SCHEMA = {
    "S2_MSI": ("s2", 1e-4, 0, "reflectance", 10),
    "CB4A_MUX": ("mux", 1e-4, 0, "reflectance", 16),
    "L8_TIRS": ("ls_oli_st", 0.00341802, 149.0, "lst", 2240 / 75),
    "L8_OLI": ("ls_oli_st", 0.0000275, -0.2, "reflectance", 2240 / 75),
}


class Inputs(CompactData):
    def __init__(self, cache_size: int = 12000):
        super().__init__(cache_size=256)
        self.m = read(OUT / "manifest.json")
        self.obs = self.m["obs"]
        self.p.single.update(
            {
                r["id"]: r["domain"]
                for r in self.p.opt.tr
                if "opt_s:" + r["id"] in self.obs
            }
        )
        self.index = {
            i: (s, j) for s, ids in self.m["by"].items() for j, i in enumerate(ids)
        }
        self.groups = {s: {"note": ""} for s in self.m["by"]}
        self._v2_lock = threading.Lock()
        self._v2_cache = {}
        self._v2_max = int(cache_size)
        self.get = self._get_fast

    def _pack_view(self, v: View):
        x = v.x
        xh = x.half()
        if torch.equal(xh.float(), x):
            xc, xmode = xh, 1
        else:
            xi = torch.round(x * 10000.0).clamp(-32768, 32767).to(torch.int16)
            if torch.equal(xi.float() / 10000.0, x):
                xc, xmode = xi, 2
            else:
                xc, xmode = x, 0
        q_np = v.q.numpy()
        shared = bool((q_np == q_np[0:1]).all())
        qb = np.packbits((q_np[0:1] if shared else q_np).reshape(-1))
        return (
            xc,
            xmode,
            qb,
            shared,
            tuple(v.q.shape),
            v.bands,
            v.pitch,
            v.native,
            v.date,
            v.offset,
            v.window,
            v.native_bands,
        )

    @staticmethod
    def _unpack_view(rec) -> View:
        (
            xc,
            xmode,
            qb,
            shared,
            qshape,
            bands,
            pitch,
            native,
            date,
            offset,
            window,
            native_bands,
        ) = rec
        x = xc.float() if xmode == 1 else (xc.float() / 10000.0 if xmode == 2 else xc)
        if shared:
            q0 = (
                np.unpackbits(qb, count=qshape[1] * qshape[2])
                .reshape(1, qshape[1], qshape[2])
                .astype(bool)
            )
            q = torch.from_numpy(q0).expand(qshape).contiguous()
        else:
            q = torch.from_numpy(
                np.unpackbits(qb, count=math.prod(qshape)).reshape(qshape).astype(bool)
            )
        return View(x, q, bands, pitch, native, date, offset, window, native_bands)

    def _get_fast(self, i: str) -> View:
        rec = self._v2_cache.get(i)
        if rec is not None:
            return self._unpack_view(rec)
        with self._v2_lock:
            rec = self._v2_cache.get(i)
            if rec is None:
                v = self.load(i)
                rec = self._pack_view(v)
                if len(self._v2_cache) < self._v2_max:
                    self._v2_cache[i] = rec
                return v
        return self._unpack_view(rec)

    def load(self, i):
        o = self.obs[i]
        p = o["payload"]
        f = o["file_path"]
        assert not any(k in p.upper() for k in ("SPOT", "ENMAP", "RGB"))
        if not i.startswith(("o:", "o_")):
            v = Data._get(self, i)
        else:
            assert f.endswith(".npz"), (i, f)
            n = o["native_gsd_m"]
            j = int(i.rsplit(":e", 1)[1]) if i.startswith("o_t:") else 0
            with np.load(ROOT / f, allow_pickle=False) as z:
                if p in SCHEMA and (p in ("S2_MSI", "CB4A_MUX") or "ls_oli_st" in z):
                    key, a, b, u, g = SCHEMA[p]
                    raw = z["frames"][j] if "frames" in z else z[key]
                    if "frames" in z:
                        assert str(z["dates"][j]) == o["acq_date"]
                    if key == "ls_oli_st":
                        raw = raw[6:] if u == "lst" else raw[:6]
                    q = (raw > 0) & (raw < 65535)
                    if key == "mux":
                        q = (raw >= -1000) & (raw <= 16000) & (raw != 0)
                        if "cmask" in z:
                            q &= z["cmask"] == 127
                    if not o["calibration_ok"]:
                        a, b, u = 1.0, 0.0, "dn"
                    bands = tuple(
                        Band(sensor(c, w, n), u)
                        for c, w in OPT.get(p, [(10.895, 0.59)])
                    )
                    v = view(raw.astype("f") * a + b, q, bands, g, n, acquisition(o))
                else:
                    v = archive(o, z, j)
        if len(v.bands) == 3 and p != "ASTER_VNIR" and p != "ASTER_VNIR_TIR":
            raise ValueError("unapproved three-band view")
        if not v.q.any():
            raise ValueError("empty support")
        if not o["calibration_ok"]:
            v = replace(v, bands=tuple(replace(b, quantity="dn") for b in v.bands))
        elif v.unit == "dn":
            raise ValueError("undeclared DN conversion " + i)
        return replace(v, window=o["window_days"] or v.window, date=acquisition(o))


def visible(v, key, seed):
    if seed is None:
        return v.q
    rng = random.Random(f"79:{seed}:{key}")
    avail = v.q.flatten(1).any(1).nonzero().flatten().tolist()
    keep, masked = sample_view(v.bands, avail, rng)
    if len(keep) == 3 and any(not v.bands[k].physics.center.summary for k in keep):
        keep = keep[:2]
    q = torch.zeros_like(v.q)
    q[keep] = v.q[keep]
    if masked or len(keep) == len(avail):
        hole = torch.zeros(196, dtype=torch.bool)
        hole[rng.sample(range(196), 98)] = True
        t = (224 - v.n) // 2
        mask = (
            hole.view(14, 14)
            .repeat_interleave(16, 0)
            .repeat_interleave(16, 1)[t : t + v.n, t : t + v.n]
        )
        if (q & ~mask).any():
            q &= ~mask
        else:
            q[:, ::2] = False
    return q


class Support(Cells):
    """Exact intersection of source QA, actual visibility and destination band QA."""

    def __init__(self, a, b, qa, qb, vis, step):
        self.key = (a.n, a.pitch, b.n, b.pitch, step)
        self.size = 0
        z = layout(self.key)
        if z is None:
            return
        n, i, j, c, w = z
        m = w * (qa.flatten()[i] & qb.flatten()[j])

        def area(x):
            return w.new_zeros(n * n).scatter_add_(0, c, x)

        full = area(m)
        m = m * vis.flatten()[i]
        den = area(m)
        ok = (full >= 0.8 - 1e-5) & (den > 1e-6)
        self.size = int(ok.sum())
        if not self.size:
            return
        self.remap = ok.long().cumsum(0) - 1
        self.area = torch.where(ok[c], m / den[c].clamp_min(1e-12), 0.0)
        self.weight = den[ok] * step**2


def matched(a, b, q, grid):
    step = max(float(grid), *a.band_native_m, *b.band_native_m, a.pitch, b.pitch)
    buckets = defaultdict(list)
    for j, m in enumerate(b.q):
        buckets[m.numpy().tobytes()].append(j)
    for js in buckets.values():
        cell = Support(a, b, a.q.any(0), b.q[js[0]], q.any(0), step)
        if cell.size:
            y = cell.read(b.x[js], 1, True)
            for k, j in enumerate(js):
                yield j, cell, y[:, k]


def keys(b):
    p = b.physics
    u = b.quantity
    mech = u + "|" + str(b.tx_pol) + str(b.rx_pol)
    return [u, mech, mech + "|" + str((p.center.summary, p.bandwidth.summary))]


def robust(x):
    l, c, h = np.quantile(x, [0.16, 0.50, 0.84])
    return float(c), max(float(h - l) / 2, 1e-6)


def lookup(table, b):
    return next(
        (table[k] for k in reversed(keys(b)) if k in table), [0.0, 1.0, 1.0, 1.0]
    )


def root_lookup(table, b):
    row = table.get(b.quantity)
    return [row[0], row[1]] if row is not None else [0.0, 1.0]


def params(v, vis, stats):
    if v.unit == "dn":
        x = v.x[vis].numpy()
        c, s = robust(x) if len(x) else (0.0, 1.0)
        return [[c, max(s, 1.0), 1.0, 1.0]] * len(v.bands)
    return [lookup(stats, b) for b in v.bands]


def params_both(v, vis, stats):
    if v.unit == "dn":
        x = v.x[vis].numpy()
        c, s = robust(x) if len(x) else (0.0, 1.0)
        s = max(s, 1.0)
        n = len(v.bands)
        return [[c, s, 1.0, 1.0]] * n, [[c, s]] * n
    return [lookup(stats, b) for b in v.bands], [root_lookup(stats, b) for b in v.bands]


def pack_one(t, n):
    l = (224 - n) // 2
    if l or n != 224:
        t = torch.nn.functional.pad(t[None], (l, 224 - n - l) * 2)
    else:
        t = t[None]
    return pack_patches(t)


def transform(x, c, s):
    return torch.asinh((x - c) / s)


def linear_transform(x, c, s, clip=10.0):
    return ((x - c) / s).clamp(-clip, clip)


def inverse(z, c, s):
    return c + s * torch.sinh(z)

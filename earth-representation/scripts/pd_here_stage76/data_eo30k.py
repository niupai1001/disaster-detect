"""Frozen EO30K. A registered relation alone never authorizes a ground intersection."""

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime
from functools import lru_cache

import numpy as np
import torch
from pd_here_stage68.data import Band, gold, pair, sensor, single, view
from pd_here_stage73.batch import panel

from . import DEST, ROOT, SHA

# Nominal passband center and width, micrometres. Unknown response stays unknown.
# https://asterweb.jpl.nasa.gov/characteristics.Asp
# https://sentiwiki.copernicus.eu/web/olci-products
# https://modis.gsfc.nasa.gov/about/specifications.php
# https://data.inpe.br/stac/browser/collections/CB4A-MUX-L4-SR-1
OPT = {
    "ASTER_VNIR": [(0.56, 0.08), (0.66, 0.06), (0.82, 0.08)],
    "ASTER_TIR": [(8.3, 0.35), (8.65, 0.35), (9.1, 0.35), (10.6, 0.7), (11.3, 0.7)],
    "CB4A_MUX": [(0.485, 0.07), (0.555, 0.07), (0.66, 0.06), (0.83, 0.12)],
    "OLCI_EFR": [
        (0.49, 0.01),
        (0.56, 0.01),
        (0.665, 0.01),
        (0.70875, 0.01),
        (0.865, 0.02),
    ],
    "MODIS_43A4": [
        (0.645, 0.05),
        (0.8585, 0.035),
        (0.469, 0.02),
        (0.555, 0.02),
        (1.24, 0.02),
        (1.64, 0.024),
        (2.13, 0.05),
    ],
    "L5_TM": [
        (0.485, 0.07),
        (0.56, 0.08),
        (0.66, 0.06),
        (0.83, 0.14),
        (1.65, 0.2),
        (2.215, 0.27),
    ],
    "L7_ETM": [
        (0.485, 0.07),
        (0.56, 0.08),
        (0.66, 0.06),
        (0.835, 0.13),
        (1.65, 0.2),
        (2.22, 0.26),
    ],
    "L8_OLI": [
        (0.4825, 0.065),
        (0.5625, 0.075),
        (0.655, 0.05),
        (0.865, 0.04),
        (1.61, 0.1),
        (2.2, 0.2),
    ],
    "S2_MSI": [(0.49, 0.065), (0.56, 0.035), (0.665, 0.03), (0.842, 0.115)],
    "NAIP": [(0.66, None), (0.55, None), (0.48, None), (0.83, None)],
}
OPT["MODIS_TERRA"] = OPT["MODIS_43A4"]
OPT["L9_OLI2"] = OPT["L8_OLI"]


def catalog():
    raw = (DEST.parent / "stage75_eo30k/split_5k_v1.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SHA
    table = (DEST / "catalog.json").read_bytes()
    assert (
        hashlib.sha256(table).hexdigest()
        == "ac6b836abb9cc5811a676b8527707589b8dc43b29e093f60e0b46817c202ad49"
    )
    return json.loads(raw), json.loads(table)


def acquisition(o):
    s = o["parent_product"]
    t = o["acq_date"]
    if o["payload"].startswith("MODIS"):
        m = re.search(r"\.A(\d{7})\.", s)
        if m:
            return datetime.strptime(m[1], "%Y%j").date().isoformat()
    if o["payload"] == "VIIRS_LST":
        m = re.search(r"_s(20\d{6})", s)
        if m:
            return datetime.strptime(m[1], "%Y%m%d").date().isoformat()
    if o["payload"] == "TREESATAI_AERIAL":
        return None
    return t or None


def archive(o, z, ind):
    p = o["payload"]
    n = o["native_gsd_m"]
    a = acquisition(o)

    def make(x, qa, pitch, unit, bands=None, native=n, window=0):
        x = np.asarray(x, dtype="f")
        if x.ndim == 2:
            x = x[None]
        if bands is None:
            params = OPT.get(p, [(None, None)] * len(x))
            bands = tuple(Band(sensor(c, w, native), unit) for c, w in params)
        assert len(bands) == len(x)
        if x.shape[-1] > 224:
            i = (x.shape[-1] - 224) // 2
            x = x[..., i : i + 224, i : i + 224]
            qa = qa[..., i : i + 224, i : i + 224]
        return replace(view(x, qa, bands, pitch, native, a), window=window)

    if p in ("SLSTR_LST", "VIIRS_LST"):
        key = next(
            k
            for k in ("lst_frames", "lst_k", "slstr_lst_k", "viirs_lst_k", "viirs_lst")
            if k in z
        )
        m = "valid" if "valid" in z else ("slstr_v" if p == "SLSTR_LST" else "viirs_v")
        x, q = z[key], z[m]
        if key == "lst_frames":
            x, q = x[ind], q[ind]
        return make(x, q & (x >= 220) & (x <= 355), n, "lst")
    if p == "OLCI_EFR":
        x = z["olci"]
        return make(x, z["olci_v"] & (x > 0), 300, "radiance")
    if p in ("MODIS_43A4", "MODIS_TERRA"):
        x = z["modis_frames"][ind] if "modis_frames" in z else z["modis"]
        nbar = p == "MODIS_43A4"
        return make(
            x.astype("f") * 1e-4,
            ((x >= 0) & (x <= 32766)) if nbar else ((x >= -100) & (x <= 16000)),
            750 if nbar else 500,
            "reflectance",
            window=16 if nbar else 8,
        )
    if p == "S1_SAR":
        x = z["s1"]
        pitch = 40 if x.shape[-1] == 112 else (16 if "mux" in z else 10)
        return make(
            x,
            (x > 0) & (z.get("valid", True)),
            pitch,
            "gamma0",
            tuple(Band(sensor(55465.76, 575, n), "gamma0", "V", rx) for rx in "VH"),
        )
    if p.startswith("ASTER"):
        # Joint record uses the VNIR view only; TIR can be selected separately without resizing.
        tir = p == "ASTER_TIR" or (p == "ASTER_VNIR_TIR" and ind % 2 == 1)
        key = "ASTER_TIR" if tir else "ASTER_VNIR"
        x = z["tir" if tir else "vnir"]
        g = 90 if tir else 15
        return make(
            x,
            x > 0,
            g,
            "dn",
            tuple(Band(sensor(c, w, g), "dn") for c, w in OPT[key]),
            g,
        )
    if p == "CB4A_MUX":
        if "frames" in z:
            assert str(z["dates"][ind]) == a
            x = z["frames"][ind]
        else:
            x = z["mux"]
        # CMASK zeros can also be a missing-mask sentinel. No certified SR target.
        return make(x, x > 0, 16, "dn")
    if p == "S2_MSI":
        x = z["s2"]
        return make(x, (x > 0) & (x < 65535), 10, "dn")
    if p == "NAIP":
        x = z["naip"]
        return make(x, (x != 0).any(0), 2, "dn")
    if p == "SPACENET_VHR":
        x = z["data"]
        return make(x, (x != 0).any(0), n, "dn")
    if "ls_oli_st" in z:
        x = z["ls_oli_st"]
        # C2 SR/ST original QA absent in this product; source only.
        x = x[6:] if "TIRS" in p else x[:6]
        bands = (Band(sensor(10.895, 0.59, 100), "dn"),) if "TIRS" in p else None
        return make(x, x > 0, 2240 / 75, "dn", bands)
    if "qa" in z:
        x = z["sr" if "sr" in z else "ls"]
        return make(
            x.astype("f") * 0.0000275 - 0.2,
            ((z["qa"] & 63) == 0) & (x > 0) & (x < 65535),
            2240 / 75,
            "reflectance",
        )
    raise KeyError(p)


def loader():
    p = panel()
    fast = {x["id"]: i for i, x in enumerate(p.fast)}
    gg = {(x["landsat_id"], x["anchor_id"]): i for i, x in enumerate(p.gold)}
    ss = {x["sample_id"]: i for i, x in enumerate(p.ssl)}
    pp = {
        x["id"]: (k, i)
        for k in ("s2_landsat", "s2_naip", "s2_modis")
        for i, x in enumerate(p.pairs[k])
    }
    for i, x in enumerate(p.fast):
        if x["id"] not in pp:
            pp[x["id"]] = ("s2_landsat", len(p.pairs["s2_landsat"]))
            p.pairs["s2_landsat"].append({"cache": x["s2_landsat_cache"]})

    @lru_cache(None)
    def ws(k):
        return torch.load(
            (ROOT / "training-runs/pd_here/_temporal_s2_v1_cache") / (k + ".pt"),
            map_location="cpu",
            weights_only=False,
            mmap=True,
        )

    def fetch(o):
        t, i, *u = o["obs_id"].split(":")
        a = o["acq_date"]
        if t == "ws_s2":
            d = ws(o["source_dataset"])
            j = int(u[0])
            return view(
                d["x"][j].float().numpy() / 10000,
                d["valid"][j].numpy(),
                tuple(map(Band, p.opt.spec[0])),
                float(d["spacing_m"][j]),
                10,
                a,
            )
        if t.startswith("gold"):
            return gold(p, gg[i, u[0]])[int(t == "gold_tirs")]
        if t.startswith("ssl"):
            k, j = "ssl_sar", [ss[i], int(u[0][1:])]
        elif t in ["anc_s1", "anc_tirs"]:
            k, j = ("sync_th" if t == "anc_tirs" else "sync_sar"), fast[i]
        else:
            k, j = pp[i]
        return pair(p, k, {"i": j, "a": a, "b": a})[
            int(t not in ("anc_s2", "ssl_s2", "naip_s2", "mod_s2"))
        ]

    return p, fetch


class Data:
    def __init__(self):
        self.split, t = catalog()
        audit_path = DEST / "load_audit.json"
        self.empty = (
            set(json.loads(audit_path.read_bytes())["fail"])
            if audit_path.exists()
            else set()
        )
        assert all(i.startswith("o_t:tmod26:") for i in self.empty)

        self.obs = t["obs"]
        self.groups = t["groups"]
        self.rel = t["rel"]
        self.p, self.fetch = loader()
        self.by_site = {g["site_id"]: g for g in self.split["train"] + self.split["h1"]}
        self.names = sorted({o["payload"] for o in self.obs.values()})
        self.index = {
            i: (x["group_id"], j)
            for x in self.by_site.values()
            for j, i in enumerate(x["obs_ids"])
        }
        self.by_id = {x["group_id"]: x for x in self.by_site.values()}
        self.order = {
            k: [g for g in self.split["train"] if g["subtype"][0] == k] for k in "SPMT"
        }
        assert [len(x) for x in self.order.values()] == [750, 2250, 1000, 1000]

        self.get = lru_cache(2048)(self._get)

    def _get(self, i, variant=0):
        o = self.obs[i]
        gid, j = self.index[i]
        g = self.groups[gid]
        if g["note"].endswith(".npz"):
            with np.load(ROOT / g["note"], allow_pickle=False) as z:
                v = archive(o, z, variant if o["payload"] == "ASTER_VNIR_TIR" else j)
        elif i.startswith("opt_s:"):
            v = single(self.p, i[6:])
        elif i.startswith("ts_aer:"):
            import rasterio

            with rasterio.open(
                ROOT
                / "data/raw/crosssat/treesatai_half/aerial_half/aerial"
                / (i.split(":")[1] + ".tif")
            ) as ds:
                assert ds.count == 4
                x = ds.read(
                    window=rasterio.windows.Window(
                        (ds.width - 224) // 2, (ds.height - 224) // 2, 224, 224
                    )
                )
                v = view(
                    x,
                    x.any(0),
                    [Band(sensor(None, None, 0.2), "dn")] * 4,
                    0.2,
                    0.2,
                    None,
                )
        else:
            v = self.fetch(o)
        if not v.q.any():
            raise ValueError("empty valid support " + i)
        return replace(v, date=acquisition(o))

    def directions(self, g, part="train"):
        for rid, e in g["edges"].items():
            if e[0] != part or not e[3]:
                continue
            r = self.rel[rid]
            for j, ok in enumerate(e[3]):
                if ok:
                    a, b = (r["obs_a"], r["obs_b"])[:: 1 - 2 * j]
                    assert self.obs[b]["calibration_ok"] and e[-1] == "replay"
                    yield a, b, rid

    def plan(self, epoch):
        rng = random.Random(7600 + epoch)
        # Each block of 20 has 3 S, 9 P, 4 M, 4 T. Round robin over shuffled subtypes.
        pools = {}
        for k, gs in self.order.items():
            buckets = defaultdict(list)
            for g in gs:
                buckets[g["subtype"]].append(g)
            for rows in buckets.values():
                rng.shuffle(rows)
            pools[k] = []
            while any(buckets.values()):
                keys = list(buckets)
                rng.shuffle(keys)
                pools[k].extend(buckets[t].pop() for t in keys if buckets[t])
            rng.shuffle(pools[k])
        result = []
        for _ in range(250):
            block = []
            for k in "SSSPPPPPPPPPMMMMTTTT":
                g = pools[k].pop()
                choices = defaultdict(list)
                for a, b, r in self.directions(g):
                    choices[a].append((b, r))
                seed = int(g["group_id"].split("_")[-1]) + epoch
                possible = sorted(set(choices or g["obs_ids"]) - self.empty)
                if g["subtype"].startswith("M") and choices:
                    possible = [
                        a
                        for a in possible
                        if len(choices[a]) >= min(2, max(map(len, choices.values())))
                    ]
                a = possible[seed % len(possible)]
                opts = sorted(choices[a])
                if k == "T" and opts:
                    selected = [
                        x for x in opts if (g["edges"][x[1]][6] >= 30) == bool(seed % 2)
                    ]
                    opts = selected or opts
                take = 2 if k == "M" else 1
                targets = [
                    opts[(seed + j) % len(opts)] for j in range(min(take, len(opts)))
                ]
                block.append((a, targets))
            rng.shuffle(block)
            result.extend(block)
        return result


def audit(data):
    from concurrent.futures import ThreadPoolExecutor

    counts = defaultdict(Counter)
    fail = {}
    dates = Counter()
    contracts = defaultdict(Counter)

    def check(g):
        result = []
        for i in g["obs_ids"]:
            try:
                v = data.get(i)
                if data.obs[i]["payload"] == "ASTER_VNIR_TIR":
                    data.get(i, 1)
                result.append((i, str(tuple(v.x.shape)), v.unit, v.pitch, v.date))
            except (OSError, ValueError, KeyError, RuntimeError, AssertionError) as exc:
                result.append((i, repr(exc)))
        return result

    for part in ("train", "h1"):
        with ThreadPoolExecutor(6) as ex:
            for g, res in zip(
                data.split[part], ex.map(check, data.split[part]), strict=True
            ):
                k = part + "/" + g["subtype"]
                c = counts[k]
                c["groups"] += 1
                c["usable_groups"] += int(any(len(r) == 5 for r in res))
                c["observations"] += len(res)
                c["loaded_observations"] += sum(len(r) == 5 for r in res)
                c["loaded"] += int(all(len(r) == 5 for r in res))
                for r in res:
                    if len(r) != 5:
                        fail[r[0]] = r[1]
                        continue
                    i, shape, u, pitch, t = r
                    o = data.obs[i]
                    dates[
                        "corrected"
                        if t != o["acq_date"] and t
                        else ("unknown" if not t else "unchanged")
                    ] += 1
                    contracts[o["payload"]][
                        f"{shape} {u} pitch={pitch:.6g} native={o['native_gsd_m']} original={o['unit']}"
                    ] += 1
                for e in g["edges"].values():
                    c["registered"] += 1
                    c["active_x"] += int(bool(e[3]))
                    c["C2"] += e[4]
                    c["C3"] += e[5]
                    if e[-1] == "blocked":
                        c["missing_transform_or_qa"] += 1
                c["rate"] = c["loaded"] / c["groups"]
    print(len(fail), list(fail.items())[:3], flush=True)
    return {"counts": counts, "fail": fail, "dates": dates, "contracts": contracts}


if __name__ == "__main__":
    torch.set_num_threads(1)
    data = Data()
    report = audit(data)
    (DEST / "load_audit.json").write_text(json.dumps(report, indent=2))

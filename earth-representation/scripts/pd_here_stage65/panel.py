"""Train-only membership. Read immutable cohort and pixel caches, never their old sampling plan."""

import hashlib
import json
import math
import random
from collections import defaultdict
from datetime import UTC, datetime

import numpy as np
import shapely as sh
from pd_here_vnext.schedule import OUT, ROOT
from pd_here_vnext.schedule import Panel as OpticalCache
from pyproj import Transformer

DEST = OUT / "stage65"
MM = ROOT / "training-runs/pd_here/_mm_cache"
SYNC = ROOT / "data/raw/multisensor/s1_thermal_sync_v1"
GOLD = MM / "ssl4eo_thermal_gold_fast"
HLS = MM / "mt_mm_joint_v1_fast/train"
SSL = MM / "ssl4eo_s12_8shards_fast"
FAST = MM / "s1_thermal_sync_fast"


def read(p):
    return json.loads(p.read_bytes())


def lines(p):
    return [json.loads(l) for l in p.read_bytes().splitlines() if l]


def arr(d, k):
    return np.load(d / (k + ".npy"), mmap_mode="r")


def box(r):
    if r.get("bbox"):
        return r["bbox"]
    x, y = r["lon"], r["lat"]
    dy = 0.014
    dx = dy / math.cos(math.radians(y))
    return [x - dx, y - dy, x + dx, y + dy]


def tile_box(t):
    # Conservative MGRS 100 km square plus Sentinel tile overlap
    zone = int(t[:2])
    band = "CDEFGHJKLMNPQRSTUVWX".index(t[2])
    x = ("ABCDEFGHJKLMNPQRSTUVWXYZ".index(t[3]) % 8 + 1) * 100000
    y = (
        ("ABCDEFGHJKLMNPQRSTUV".index(t[4]) - (5 if zone % 2 == 0 else 0)) % 20
    ) * 100000
    tr = Transformer.from_crs(32600 + 100 * (band < 10) + zone, 4326, always_xy=True)
    while tr.transform(x, y + 100000)[1] < band * 8 - 80:
        y += 2000000
    return tr.transform_bounds(x - 15000, y - 15000, x + 115000, y + 115000)


class Panel:
    def __init__(self):
        self.opt = OpticalCache()
        self.sync = lines(SYNC / "manifest.jsonl")
        sar = self.sync + lines(SYNC.parent / "mt_mm_joint_v1/manifest.jsonl")
        held = [r for r in sar if r.get("sar_split") in ("VAL_SAR", "TEST_SAR")]
        forbidden = {r["id"] for r in held}
        comps = {r.get("spatial_component_id") for r in held} - {None}
        self.gold = read(GOLD / "meta.json")["records"]
        gh = [r for r in self.gold if r["split"] != "TRAIN"]
        anchors = {r["anchor_id"] for r in gh}
        groups = {r["geo_group"] for r in gh}
        guard = read(OUT / "multisensor_prep/unified_holdout_boxes_0p05.json")[
            "buffered_boxes_by_source"
        ]
        boxes = [b for v in guard.values() for b in v]
        protected = [box(r) for r in held + gh]
        ret = {
            p.stem: read(p)
            for p in (OUT / "eval_v3_retrieval300").glob("*_members.json")
        }
        assert len(ret) == 4 and all(len(v) == 300 for v in ret.values())
        eval_ids = (
            {str(r["id"]) for rows in ret.values() for r in rows}
            | forbidden
            | set(map(str, anchors))
        )
        spot = {r["id"] for r in ret["unseen_s2_spot_300_members"]}
        ws = [
            r["bounds"]
            for r in read(OUT / "temporal_v1/worldstrat_shard0_metadata.json")
            if r["id"] in spot
        ]
        assert len(ws) == 300
        from prepare_multisensor_holdout_and_probe import sen12_nc_wgs84_box

        protected += [
            sen12_nc_wgs84_box(
                ROOT.parent / "landslide-seg/data/sen12" / (r["id"] + ".nc")
            )
            for name in ("s2_landsat_300_members", "unseen_s2_enmap_300_members")
            for r in ret[name]
        ]
        protected += ws + [
            tile_box(t) for t in {r["tile"] for r in ret["s2_venus_300_members"]}
        ]
        boxes.extend(
            (x - 0.05, y - 0.05, u + 0.05, v + 0.05) for x, y, u, v in protected
        )
        index = sh.STRtree(sh.box(*np.array(boxes).T))

        def legal(b):
            return b is not None and not index.query(sh.box(*b)).size

        fp = read(OUT / "stage6_preflight/single_footprints.json")
        self.single = {
            r["id"]: r["domain"] for r in self.opt.tr if legal(fp.get(r["id"]))
        }
        assert not any(
            any(w in k.lower() for w in ("spot", "enmap", "mados")) for k in self.single
        )
        self.pool = defaultdict(list)

        def add(k, r, i, a, b, zero=False):
            if not legal(box(r)):
                return
            self.pool[k].append(
                {
                    "bbox": box(r),
                    "i": i,
                    "id": str(r.get("id", r.get("sample_id", r.get("anchor_id")))),
                    "lon": r["lon"],
                    "lat": r["lat"],
                    "a": a,
                    "b": b,
                    "zero": zero,
                }
            )

        self.pairs = read(OUT / "stage6_preflight/pairs_frozen_v2_ready.json")[
            "families"
        ]
        for k in ("s2_landsat", "s2_modis", "s2_naip"):
            for i, r in enumerate(self.pairs[k]):
                if r["id"] not in forbidden and (k != "s2_landsat" or not r["dt_days"]):
                    add(k, r, i, r["s2_date"], r["other_date"])
        self.fast = read(FAST / "meta.json")["records"]
        raw = {
            r["id"]: r
            for r in self.sync
            if r["sar_split"] == "TRAIN_SAR"
            and r.get("spatial_component_id") not in comps
        }
        for i, r in enumerate(self.fast):
            if r["id"] not in raw:
                continue
            f = raw[r["id"]]
            if r["has_s1"] and abs(f["s1_meta"]["s1_dt_days"]) <= 7:
                add("sync_sar", f, i, r["s2_date"], f["s1_meta"]["s1_datetime"])
            if (
                r["has_th"]
                and abs(
                    (
                        datetime.fromisoformat(r["s2_date"])
                        - datetime.fromisoformat(f["other_date"])
                    ).days
                )
                <= 7
            ):
                add("sync_th", f, i, r["s2_date"], f["other_date"])
        for i, r in enumerate(read(HLS / "meta.json")["anchors"]):
            if (
                r["sar_split"] != "TRAIN_SAR"
                or r["spatial_component_id"] in comps
                or r["id"] in forbidden
            ):
                continue
            for j, f in enumerate(r["frames"]):
                if f["has_hls"] and abs(f["hls_dt_s2_days"]) <= 7:
                    add(
                        "s2_hls",
                        r,
                        [i, j],
                        *(
                            datetime.fromtimestamp(f[t], UTC).isoformat()
                            for t in ("s2_ts", "hls_ts")
                        ),
                    )
                    break
        self.ssl = read(SSL / "meta.json")["records"]
        valid = arr(SSL, "s1_ok") & arr(SSL, "s2_ok")
        for i, r in enumerate(self.ssl):
            if r["sample_id"] in anchors:
                continue
            for j, dt in enumerate(r["s2_s1_dt_days"]):
                if valid[i, j] and dt is not None and abs(dt) <= 7:
                    add("ssl_sar", r, [i, j], r["s2_times"][j], r["s1_times"][j])
        for i, r in enumerate(self.gold):
            if (
                r["split"] == "TRAIN"
                and r["anchor_id"] not in anchors
                and r["geo_group"] not in groups
            ):
                add("gold", r, i, r["landsat_datetime"], r["landsat_datetime"], True)
        rng = random.Random(6401)
        self.audit = {
            "optical_candidates": 3478,
            "missing_bbox": sum(not fp.get(r["id"]) for r in self.opt.tr),
            "optical_kept": len(self.single),
            "guard_boxes": len(boxes),
            "sar_held": len(held),
            "gold_held": len(gh),
            "retrieval_ids": 1200,
            "eligible": {k: len(v) for k, v in self.pool.items()},
            "unverified_geo": ["MADOS: no CRS, excluded by dataset identity"],
            "holdout_sources": list(guard),
        }
        # Matched quarters and 10-degree cells, distinct sites. Keep complete dyads.
        for k, v in self.pool.items():
            rng.shuffle(v)
            bins = defaultdict(list)
            selected = []
            used = set()
            for r in v:
                key = (
                    math.floor(r["lon"] / 10),
                    math.floor(r["lat"] / 10),
                    (int(r["a"][5:7]) - 1) // 3,
                    (int(r["b"][5:7]) - 1) // 3,
                )
                if r["id"] in used:
                    continue
                peers = bins[key]
                j = next(
                    (
                        j
                        for j, p in enumerate(peers)
                        if p["id"] != r["id"]
                        and p["id"] not in used
                        and math.hypot(
                            (r["lon"] - p["lon"]) * math.cos(math.radians(r["lat"])),
                            r["lat"] - p["lat"],
                        )
                        > 0.12
                    ),
                    None,
                )
                if j is None:
                    peers.append(r)
                    continue
                other = peers.pop(j)
                selected.extend([other, r])
                used.update((other["id"], r["id"]))
                if len(selected) >= (1304 if k == "s2_landsat" else 512):
                    break
            self.pool[k] = selected
        self.audit["frozen"] = {k: len(v) for k, v in self.pool.items()}
        assert len(self.pool) == 8 and min(map(len, self.pool.values())) >= 4
        ids = set(self.single) | {r["id"] for rows in self.pool.values() for r in rows}
        assert not ids & eval_ids, ids & eval_ids
        assert all(
            not any(x in k.lower() for x in ("spot", "enmap", "dem:")) for k in ids
        )
        self.audit.update(
            eval_id_hits=len(ids & eval_ids),
            box_hits=sum(not legal(fp[k]) for k in self.single)
            + sum(not legal(r["bbox"]) for v in self.pool.values() for r in v),
            excluded=3478 - len(self.single),
            inputs=["optical", "S1", "ST_B10"],
        )
        self.batches = []
        for ep in range(80):
            ids = sorted(self.single)
            rng.shuffle(ids)
            self.batches.extend([list(x) for x in np.array_split(ids, 109)])
        self.events = []
        queues = defaultdict(list)
        for step in range(0, 8720, 4):
            k = sorted(self.pool)[(step // 4) % 8]
            if not queues[k]:
                queues[k] = list(range(0, len(self.pool[k]), 2))
                rng.shuffle(queues[k])
            self.events.append((k, queues[k].pop()))
        self.manifest = {
            "optical": sorted(self.single),
            "pairs": self.pool,
            "events": self.events,
            "batch_hash": hashlib.sha256(json.dumps(self.batches).encode()).hexdigest(),
        }
        self.audit["sha256"] = hashlib.sha256(
            json.dumps(self.manifest, sort_keys=True).encode()
        ).hexdigest()
        print(self.audit, flush=True)

    def freeze(self):
        DEST.mkdir(exist_ok=True, parents=True)
        for name, data in [
            ("panel.json", json.dumps(self.manifest, sort_keys=True)),
            ("panel.sha256", self.audit["sha256"]),
            ("audit.json", json.dumps(self.audit, indent=2)),
        ]:
            path = DEST / name
            if path.exists() and path.read_bytes() != data.encode():
                raise RuntimeError(f"frozen panel drift: {path}")
            path.write_bytes(data.encode())

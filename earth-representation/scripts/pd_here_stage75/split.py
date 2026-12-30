"""Spatial holdout shared by every arm. Gold is excluded in BOTH directions."""

import hashlib
import json
import math

from pd_here_stage73.batch import OUT, panel, peers, read

from . import DEST, SHA

SPLIT = DEST / "h1_split_v1.json"
SENSORS = {
    "gold": ("l8", "tir"),
    "s2_hls": ("s2", "hls"),
    "s2_landsat": ("s2", "l8"),
    "s2_modis": ("s2", "modis"),
    "s2_naip": ("s2", "naip"),
    "ssl_sar": ("s2", "s1"),
    "sync_sar": ("s2", "s1"),
    "sync_th": ("s2", "tir"),
}


def freeze():
    import shapely as sh

    p = panel()
    fp = read(OUT / "stage6_preflight/single_footprints.json")
    boxes = [sh.box(*fp[k]) for k in sorted(p.single)]
    boxes.extend(sh.box(*r["bbox"]) for r in p.pool["s2_landsat"][:16])
    protected = sh.STRtree(boxes)
    chosen = []
    report = {"panel": SHA, "single": len(p.single), "B": "gold", "pools": {}}
    for key, rows in sorted(p.pool.items()):
        picked = []
        for j, r in enumerate(rows):
            assert math.isfinite(r["lat"] + r["lon"])
            box = sh.box(*r["bbox"])
            assert (
                box.is_valid
                and box.area > 0
                and box.covers(sh.Point(r["lon"], r["lat"]))
            )
            if (
                len(picked) < 32
                and not protected.query(box).size
                and not any(box.intersects(t) for t in chosen)
            ):
                picked.append(j)
                chosen.append(box)
        assert len(picked) == 32, key
        report["pools"][key] = {
            "size": len(rows),
            "test": picked,
            "members": [rows[j] for j in picked],
            "sensors": SENSORS[key],
            "bands": [[v.unit, len(v.bands)] for v in peers(p, key, 0)],
        }
    test = sh.STRtree(chosen)
    for key, rows in p.pool.items():
        item = report["pools"][key]
        excluded = [
            j for j, r in enumerate(rows) if test.query(sh.box(*r["bbox"])).size
        ]
        item.update(
            excluded=excluded, train=len(rows) - len(excluded), paired=key != "gold"
        )
        assert item["train"] > 0
    assert all(not test.query(box).size for box in boxes)
    report.update(
        overlaps=0, reverse_gold=0, endpoint_training=["s2_landsat", "sync_th"]
    )
    DEST.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, sort_keys=True, indent=2, allow_nan=False)
    if SPLIT.exists():
        assert SPLIT.read_text() == data
    else:
        SPLIT.write_text(data)
    return report


def frozen_panel():
    p = panel()
    data = json.loads(SPLIT.read_bytes())
    assert data["panel"] == SHA and len(p.single) == 3248
    for k, info in data["pools"].items():
        exclude = set(info["excluded"])
        p.pool[k] = [r for j, r in enumerate(p.pool[k]) if j not in exclude]
        assert len(p.pool[k]) == info["train"]
    return p


def digest():
    return hashlib.sha256(SPLIT.read_bytes()).hexdigest()

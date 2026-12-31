"""Dataset loaders for EO Scorecard (official splits + per-event / per-scene cluster unit IDs)."""

from __future__ import annotations

import csv
from pathlib import Path

import torch

from . import ROOT

PANGAEA_CACHE = ROOT / "training-runs" / "pd_here" / "_pangaea_tier2_cache"
SEN12_CACHE = (
    ROOT
    / "training-runs"
    / "pd_here"
    / "_eval_v3_cache"
    / "sen12_bitemporal_official.pt"
)
CHESAPEAKE_CACHE = (
    ROOT
    / "training-runs"
    / "pd_here"
    / "_eval_v3_cache"
    / "chesapeake_naip_official.pt"
)
SEN1FLOODS_RAW = ROOT / "data" / "raw" / "sen1floods11_v1.1" / "v1.1"
CHESAPEAKE_RAW = ROOT / "data" / "raw" / "chesapeake_naip"
BIOMASSTERS_RAW = ROOT / "data" / "raw" / "biomassters"

S2_10_BANDS = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12")
NAIP_4_BANDS = (
    "B04",
    "B03",
    "B02",
    "B08",
)  # Red, Green, Blue, NearInfrared (exact GeoBench order!)


def _load_sen1floods_events(split_csv: Path) -> list[str]:
    rows = [r for r in csv.reader(split_csv.open(encoding="utf-8")) if r]
    return [r[0].split("_")[0] for r in rows]


def load_sen12_landslides() -> dict:
    """Official Sen12Landslides bi-temporal benchmark (3,012 train / 758 val / 945 test) with exact `event_id`."""
    if not SEN12_CACHE.exists():
        return {"status": "MISSING_DATA", "expected_path": str(SEN12_CACHE)}
    d = torch.load(SEN12_CACHE, map_location="cpu", weights_only=False)
    rows = d["rows"]
    splits = {}
    for sp in ("train", "val", "test"):
        idx = [i for i, r in enumerate(rows) if r["split"] == sp]
        splits[sp] = {
            "x_post": d["x_post"][idx].float(),
            "valid_post": d["valid_post"][idx],
            "x_pre": d["x_pre"][idx].float(),
            "valid_pre": d["valid_pre"][idx],
            "mask": d["mask"][idx].long(),
            "units": [rows[i]["event_id"] for i in idx],
        }
    return {
        "status": "READY",
        "name": "sen12_landslides",
        "bands": list(S2_10_BANDS),
        "dx": 10.0,
        "dy": 10.0,
        "num_classes": 2,
        "ignore_index": 255,
        "metric_kind": "fg_iou",
        "splits": splits,
    }


def load_pangaea_official(ds_name: str, ev_pt, *, splits=None) -> dict:
    if splits is not None:
        # Joint v10 resolves per-image platform and named channels in the split reader.
        from pd_here_stage79_v3.partitions import dataset

        return dataset(ds_name, splits)
    """Official full-split loader for sen1floods11_s2, mados, hls from frozen PANGAEA cache."""
    cache_name = "sen1floods11" if ds_name == "sen1floods11_s2" else ds_name
    fp = PANGAEA_CACHE / f"{cache_name}.pt"
    if not fp.exists():
        return {"status": "MISSING_DATA", "expected_path": str(fp)}
    raw = torch.load(fp, map_location="cpu", weights_only=False)
    meta = raw["meta"]
    dname = meta["name"]
    ds_bands = meta["bands"]
    want_raw = ev_pt.PDHereTier2Encoder.DS_TO_RAW_BANDS[dname]
    want_pd = ev_pt.PDHereTier2Encoder.DS_TO_PD_BANDS[dname]
    idxs = [ds_bands.index(b) for b in want_raw]
    scale = float(meta["scale_to_reflectance"])

    sp_dir = SEN1FLOODS_RAW / "splits" / "flood_handlabeled"
    csv_map = {
        "train": sp_dir / "flood_train_data.csv",
        "val": sp_dir / "flood_valid_data.csv",
        "test": sp_dir / "flood_test_data.csv",
    }

    splits = {}
    for sp in ("train", "val", "test"):
        imgs = (raw[sp]["images"][:, idxs].float() * scale).clamp(0.0, 2.0)
        tgts = raw[sp]["targets"].long()
        if ds_name == "sen1floods11_s2" and csv_map[sp].exists():
            units = _load_sen1floods_events(csv_map[sp])
            assert len(units) == len(imgs), (
                f"Event CSV mismatch: {len(units)} vs {len(imgs)}"
            )
        else:
            units = [f"{ds_name}_{sp}_{i:04d}" for i in range(len(imgs))]
        splits[sp] = {"x": imgs, "mask": tgts, "units": units}

    metric_kind = "miou" if int(meta["num_classes"]) > 2 else "fg_iou"
    return {
        "status": "READY",
        "name": ds_name,
        "bands": list(want_pd),
        "dx": 30.0 if ds_name == "hls" else 10.0,
        "dy": 30.0 if ds_name == "hls" else 10.0,
        "num_classes": int(meta["num_classes"]),
        "ignore_index": int(meta["ignore_index"]),
        "metric_kind": metric_kind,
        "splits": splits,
    }


def load_sen1floods11_s1(*, splits=None) -> dict:
    if splits is not None:
        # Joint v10 resolves per-image platform and named channels in the split reader.
        from pd_here_stage79_v3.partitions import dataset

        return dataset("sen1floods11_s1", splits)
    """Official Sen1Floods11 S1-only HandLabeled benchmark (252 train / 89 val / 90 test, 10 flood events).

    Converts native Sentinel-1 dB (VV, VH) -> linear gamma0 matching Stage 68/73 `view(..., db=True)`,
    preserving NaN pixel masks in `qa` so `FrozenEncoderAdapter` applies `asinh()` once on valid pixels.
    """
    s1_dir = SEN1FLOODS_RAW / "data" / "flood_events" / "HandLabeled" / "S1Hand"
    lbl_dir = SEN1FLOODS_RAW / "data" / "flood_events" / "HandLabeled" / "LabelHand"
    sp_dir = SEN1FLOODS_RAW / "splits" / "flood_handlabeled"
    if not (s1_dir.exists() and any(s1_dir.glob("*.tif"))):
        return {"status": "MISSING_DATA", "expected_path": str(s1_dir)}

    import numpy as np
    import rasterio
    from pd_here_stage68.data import radar

    csv_map = {
        "train": sp_dir / "flood_train_data.csv",
        "val": sp_dir / "flood_valid_data.csv",
        "test": sp_dir / "flood_test_data.csv",
    }
    splits = {}
    for sp, csv_fp in csv_map.items():
        rows = [r for r in csv.reader(csv_fp.open(encoding="utf-8")) if r]
        xs, qas, ys, units = [], [], [], []
        for s1_fn, lbl_fn in rows:
            with rasterio.open(s1_dir / s1_fn) as ds:
                arr = ds.read().astype(np.float32)  # [2, 512, 512] in dB (VV, VH)
            with rasterio.open(lbl_dir / lbl_fn) as ds:
                lbl = ds.read(1).astype(np.int64)  # [512, 512], values {-1, 0, 1}
            valid = np.isfinite(arr)
            lin = np.where(
                valid,
                np.power(10.0, np.clip(np.where(valid, arr, 0.0), -60.0, 30.0) / 10.0),
                0.0,
            )
            xs.append(torch.from_numpy(lin.astype(np.float32)))
            qas.append(torch.from_numpy(valid))
            ys.append(torch.from_numpy(lbl))
            units.append(s1_fn.split("_")[0])
        splits[sp] = {
            "x": torch.stack(xs, dim=0),
            "qa": torch.stack(qas, dim=0),
            "mask": torch.stack(ys, dim=0),
            "units": units,
        }

    return {
        "status": "READY",
        "name": "sen1floods11_s1",
        "bands": list(radar()),
        "dx": 10.0,
        "dy": 10.0,
        "num_classes": 2,
        "ignore_index": -1,
        "metric_kind": "fg_iou",
        "splits": splits,
    }


def load_chesapeake_naip(*, splits=None) -> dict:
    if splits is not None:
        # Joint v10 resolves per-image platform and named channels in the split reader.
        from pd_here_stage79_v3.partitions import dataset

        return dataset("chesapeake_naip", splits)
    """Official GeoBench m-chesapeake NAIP 4-band (Red, Green, Blue, NIR) benchmark (3000/1000/1000).

    Labels are 1..6 (Water, Tree Canopy, Low Vegetation, Barren, Impervious Other, Impervious Road)
    with 0 as nodata/background (`ignore_index=0`). `units` are exact LILA source GeoTIFF tiles
    (119 unique geographic blocks on test, 30 on val) for block-level paired bootstrap.
    """
    if not CHESAPEAKE_CACHE.exists():
        return {"status": "MISSING_DATA", "expected_path": str(CHESAPEAKE_CACHE)}
    d = torch.load(CHESAPEAKE_CACHE, map_location="cpu", weights_only=False)
    from pd_here_stage68.data import Band, sensor

    # NAIP 1m aerial RGB+NIR uncalibrated digital numbers (normalized 0..1 -> unit="dn")
    naip_specs = [
        Band(sensor(0.665, 0.060, 1.0), "dn"),  # Red
        Band(sensor(0.560, 0.060, 1.0), "dn"),  # Green
        Band(sensor(0.490, 0.065, 1.0), "dn"),  # Blue
        Band(sensor(0.842, 0.115, 1.0), "dn"),  # NearInfrared
    ]
    splits = {}
    for sp in ("train", "val", "test"):
        splits[sp] = {
            "x": d["splits"][sp]["x"].float(),
            "mask": d["splits"][sp]["mask"].long(),
            "units": d["splits"][sp]["units"],
        }
    return {
        "status": "READY",
        "name": "chesapeake_naip",
        "bands": naip_specs,
        "legacy_band_names": list(NAIP_4_BANDS),
        "dx": 1.0,
        "dy": 1.0,
        "num_classes": 7,  # classes 1..6 active; 0 is ignore_index
        "ignore_index": 0,
        "metric_kind": "miou",
        "splits": splits,
    }


def check_missing_primary_datasets() -> dict:
    """Audit availability of the 3 external datasets required by Section 5."""
    s1_dir = SEN1FLOODS_RAW / "data" / "flood_events" / "HandLabeled" / "S1Hand"
    return {
        "sen1floods11_s1": {
            "ready": s1_dir.exists() and any(s1_dir.glob("*.tif")),
            "expected_dir": str(s1_dir),
            "source": "blumenstiel/Sen1Floods11 (S1Hand)",
            "role": "Primary Endpoint #1 (Cross-modal single-source S1 water IoU/F1)",
        },
        "chesapeake_naip": {
            "ready": CHESAPEAKE_CACHE.exists(),
            "expected_dir": str(CHESAPEAKE_CACHE),
            "source": "afland/chesapeake-geobench-spatial-reconversion (NAIP 4-band RGB+NIR)",
            "role": "Primary Endpoint #2 (Cross-platform aerial land cover mIoU; footprints registered)",
        },
        "biomassters": {
            "ready": BIOMASSTERS_RAW.exists() and any(BIOMASSTERS_RAW.rglob("*.tif")),
            "expected_dir": str(BIOMASSTERS_RAW),
            "source": "https://www.drivendata.org/competitions/99/biomass-estimation/ (S1/S2 AGB RMSE)",
            "role": "Secondary / Exploratory quantitative regression (Mg/ha)",
        },
    }

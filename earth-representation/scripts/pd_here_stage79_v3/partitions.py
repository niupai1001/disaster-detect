"""Validation-only source lists. No mixed tensor archive is opened."""

from pathlib import Path
import csv, json, hashlib
import torch
import numpy as np
from .descriptors import (
    audit_processing,
    layout_counts,
    bind,
    S2,
    S30,
    MADOS,
    NAIP,
    hls,
)
from .data import DEST, ROOT, save

RAW = ROOT / "data/raw"


def cache(task, split):
    import h5py, rasterio, tifffile

    if split not in ("train", "val"):
        raise ValueError("forbidden partition")
    root = DEST / "partitions"
    from .data import V17

    if DEST.name == "stage79_joint_v19":
        path = V17 / "partitions" / f"{task}_{split}.pt"
        if path.parent != V17 / "partitions" or task not in {
            "hls",
            "mados",
            "sen1floods11_s1",
            "sen1floods11_s2",
            "chesapeake_naip",
        }:
            raise ValueError(task)
        a = json.loads(path.with_suffix(".json").read_bytes())
        if (a["version"], a["task"], a["split"]) != (17, task, split):
            raise ValueError("partition metadata")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != a["sha"]:
                raise ValueError("partition digest")
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{task}_{split}.pt"
    sources = {}

    def track(p):
        if any(t in ("test", "validation") for t in p.parts) or "flood_test" in p.name:
            raise ValueError(str(p))
        with p.open("rb") as f:
            sources[str(p.relative_to(ROOT))] = hashlib.file_digest(
                f, "sha256"
            ).hexdigest()
        return p

    def read(p, band=None):
        with rasterio.open(track(p)) as ds:
            return ds.read(band, out_shape=(240, 240)) if band else ds.read()

    layouts = []

    def bound(x, p, names, unit, pitch, calibration, select=None, native=None):
        t = torch.as_tensor(x)
        rec = bind(t, torch.isfinite(t), p, names, unit, pitch, {}, calibration, native)
        if select:
            rec = rec.select(select)
        view = rec.view()
        layouts.append((p, view.band_names, unit, calibration, native))
        return view.x.numpy()

    def rows():
        if task == "chesapeake_naip":
            base = RAW / "chesapeake_naip/chesapeake_geobench_v02_reconversion"
            folder = base / (
                "regenerated_train_seed0_hdf5"
                if split == "train"
                else "exact_test_valid_hdf5/valid"
            )
            for f in sorted(folder.glob("*.hdf5")):
                with h5py.File(track(f)) as a:
                    meta = json.loads(a.attrs["sidecar"])
                    assert meta["split"] == ("valid" if split == "val" else split)
                    yield (
                        bound(
                            np.stack([a[k][:] for k in NAIP]),
                            "NAIP",
                            NAIP,
                            "dn",
                            1,
                            "dn",
                        ),
                        a["label"][:],
                        meta["source_file"],
                        None,
                    )
        elif task.startswith("sen1floods"):
            base = RAW / "sen1floods11_v1.1/v1.1"
            name = "valid" if split == "val" else split
            manifest = track(base / f"splits/flood_handlabeled/flood_{name}_data.csv")
            folder = base / "data/flood_events/HandLabeled"
            for f, l in csv.reader(manifest.read_text().splitlines()):
                sensor = "S1Hand" if task.endswith("_s1") else "S2Hand"
                with rasterio.open(
                    track(folder / sensor / f.replace("S1Hand", sensor))
                ) as ds:
                    raw = ds.read().astype("f")
                    desc = ds.descriptions
                if sensor == "S1Hand":
                    if desc != ("VV", "VH"):
                        raise ValueError(desc)
                    q = np.isfinite(raw)
                    x = bound(
                        np.where(q, 10 ** (raw.clip(-60, 30) / 10), 0),
                        "S1_SAR",
                        desc,
                        "gamma0",
                        10,
                        "linear",
                    )
                else:
                    keys = tuple(
                        "B%02d" % int(n[1:]) if n != "B8A" else n for n in desc
                    )
                    if set(keys) != set((*S2, "B01", "B09", "B10")):
                        raise ValueError(desc)
                    x = bound(raw, "S2_MSI_FAMILY", keys, "reflectance", 10, "L1C", S2)
                    x = np.nan_to_num(x).astype("e").astype("f") / 10000
                    q = None
                yield x, read(folder / "LabelHand" / l)[0], f.split("_")[0], q
        elif task == "hls":
            index = track(
                ROOT
                / "training-runs/pd_here/public_tests_baseline7/hls_official/split.json"
            )
            for j, n in enumerate(json.loads(index.read_bytes())[split]):
                platform, keys = hls(n)
                p = RAW / "hls_burn_scars/training" / n
                x = tifffile.imread(track(p)).astype("f")
                x[x == 9999] = 0
                yield (
                    bound(
                        np.nan_to_num(x).transpose(2, 0, 1).astype("e"),
                        platform,
                        keys,
                        "reflectance",
                        30,
                        "harmonized",
                        native=30,
                    ),
                    tifffile.imread(
                        track(p.with_name(n.replace("_merged.tif", ".mask.tif")))
                    ),
                    str(j),
                    None,
                )
        elif task == "mados":
            base = RAW / "mados"
            names = track(base / f"splits/{split}_X.txt").read_text().split()
            for n in sorted(names):
                tile, crop = n.rsplit("_", 1)
                folder = base / tile
                paths = sorted(
                    folder.glob(f"*/*L2R_rhorc*_{crop}.tif"),
                    key=lambda p: int(p.stem.split("_")[-2]),
                )
                if len(paths) != 11:
                    raise ValueError(n)
                waves = tuple(int(p.stem.split("_")[-2]) for p in paths)
                if waves not in MADOS:
                    raise ValueError(waves)
                x = bound(
                    np.stack([read(p, 1) for p in paths]),
                    MADOS[waves],
                    ("B01", *S2),
                    "reflectance",
                    10,
                    "rhorc",
                    S2,
                )
                yield (
                    np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype("e"),
                    read(folder / f"10/{tile}_L2R_cl_{crop}.tif")[0].astype("i") - 1,
                    n,
                    None,
                )
        else:
            raise ValueError(task)

    records = path.with_suffix(".json")
    if records.exists():
        audit = json.loads(records.read_bytes())
        if (
            audit["version"] == 17
            and audit["split"] == split
            and audit["task"] == task
            and audit["reader"]
            == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        ):
            for f, h in audit["sources"].items():
                track(ROOT / f)
                if sources[f] != h:
                    raise ValueError(f)
            with path.open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == audit["sha"]
            return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    units = []
    for x, y, u, q in rows():
        if not units:
            n = {
                "chesapeake_naip": (3000, 1000),
                "sen1floods11_s1": (252, 89),
                "sen1floods11_s2": (252, 89),
            }.get(task)
            count = (
                n[split == "val"]
                if n
                else (
                    len((RAW / f"mados/splits/{split}_X.txt").read_text().split())
                    if task == "mados"
                    else len(
                        json.loads(
                            (
                                ROOT
                                / "training-runs/pd_here/public_tests_baseline7/hls_official/split.json"
                            ).read_bytes()
                        )[split]
                    )
                )
            )
            data = dict(
                x=torch.empty((count, *x.shape)),
                mask=torch.empty((count, *y.shape), dtype=torch.long),
                units=units,
            )
            if q is not None:
                data["qa"] = torch.empty((count, *q.shape), dtype=torch.bool)
        i = len(units)
        units.append(u)
        data["x"][i] = (
            torch.as_tensor(x).float()
            if task in ("chesapeake_naip", "sen1floods11_s1")
            else torch.as_tensor(x).float().clamp(0, 2)
        )
        data["mask"][i] = torch.as_tensor(y.astype("int64"))
        if q is not None:
            data["qa"][i] = torch.as_tensor(q)
    if not units or len(units) != count:
        raise ValueError((task, split, len(units)))
    tmp = path.with_suffix(".tmp")
    data["layouts"] = layouts
    torch.save(data, tmp)
    tmp.replace(path)
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    save(
        records,
        dict(
            version=17,
            split=split,
            task=task,
            sources=sources,
            processing=audit_processing(layout_counts(layouts)),
            platforms={
                k: sum(a[0] == k for a in layouts) for k in set(a[0] for a in layouts)
            },
            count=count,
            sha=digest,
            reader=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        ),
    )
    return data


def dataset(task, splits):
    bands = S2
    dx = 10
    nc = 2
    ignore = -1
    if task == "hls":
        bands, dx = S30, 30
    if task == "mados":
        nc = 15
    if task == "sen1floods11_s1":
        bands = ("VV", "VH")
    if task == "chesapeake_naip":
        nc, dx, ignore, bands = 7, 1, 0, NAIP
    return dict(
        status="READY",
        bands=bands,
        dx=dx,
        dy=dx,
        num_classes=nc,
        ignore_index=ignore,
        metric_kind="miou" if nc > 2 else "fg_iou",
        splits={s: cache(task, s) for s in splits},
    )

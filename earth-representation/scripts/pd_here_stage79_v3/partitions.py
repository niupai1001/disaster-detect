"""Validation-only source lists. No mixed tensor archive is opened."""

from pathlib import Path
import csv, json, hashlib
import torch
import numpy as np
from .data import DEST, ROOT, save

RAW = ROOT / "data/raw"


def cache(task, split):
    import h5py, rasterio, tifffile

    if split not in ("train", "val"):
        raise ValueError("forbidden partition")
    root = DEST / "partitions"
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
                        np.stack(
                            [a[k][:] for k in ("Red", "Green", "Blue", "NearInfrared")]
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
                x = read(folder / sensor / f.replace("S1Hand", sensor)).astype("f")
                q = np.isfinite(x)
                if sensor == "S1Hand":
                    x = np.where(q, 10 ** (x.clip(-60, 30) / 10), 0)
                else:
                    x = (
                        np.nan_to_num(x[[1, 2, 3, 4, 5, 6, 7, 8, 11, 12]])
                        .astype("e")
                        .astype("f")
                        / 10000
                    )
                    q = None
                yield x, read(folder / "LabelHand" / l)[0], f.split("_")[0], q
        elif task == "hls":
            index = track(
                ROOT
                / "training-runs/pd_here/public_tests_baseline7/hls_official/split.json"
            )
            for j, n in enumerate(json.loads(index.read_bytes())[split]):
                p = RAW / "hls_burn_scars/training" / n
                x = tifffile.imread(track(p)).astype("f")
                x[x == 9999] = 0
                yield (
                    np.nan_to_num(x).transpose(2, 0, 1).astype("e"),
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
                x = np.stack([read(p, 1) for p in paths[1:]])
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
            audit["version"] == 7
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
    torch.save(data, tmp)
    tmp.replace(path)
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    save(
        records,
        dict(
            version=7,
            split=split,
            task=task,
            sources=sources,
            count=count,
            sha=digest,
            reader=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        ),
    )
    return data


def dataset(task, splits):
    from pd_here_stage68.data import Band, sensor, radar
    from eo_scorecard.datasets import S2_10_BANDS

    bands = S2_10_BANDS
    dx = 10
    nc = 2
    ignore = -1
    if task == "hls":
        bands = ("B02", "B03", "B04", "B8A", "B11", "B12")
        dx = 30
    if task == "mados":
        nc = 15
    if task == "sen1floods11_s1":
        bands = radar()
    if task == "chesapeake_naip":
        nc = 7
        dx = 1
        ignore = 0
        bands = tuple(
            Band(sensor(c, w, 1), "dn")
            for c, w in ((0.665, 0.060), (0.560, 0.060), (0.490, 0.065), (0.842, 0.115))
        )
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

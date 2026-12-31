"""V10 canonical band identities and record-level pixel/QA binding."""

from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
import json, re
import numpy as np
import torch
from pd_here_stage68.data import Band, View, sensor
from pd_here_stage76.data_eo30k import OPT
from encoder_v4.data import Attribute

ROOT = Path(__file__).resolve().parents[2] / "data/physics"
S2 = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12")
S30 = ("B02", "B03", "B04", "B8A", "B11", "B12")
L30 = tuple(f"B{j:02}" for j in range(2, 8))
NAIP = ("Red", "Green", "Blue", "NearInfrared")
MADOS = {
    (443, 492, 560, 665, 704, 740, 783, 833, 865, 1614, 2202): "S2A",
    (442, 492, 559, 665, 704, 739, 780, 833, 864, 1610, 2186): "S2B",
}
CSV = {
    "L8_OLI": "landsat8_oli",
    "L9_OLI2": "landsat9_oli2",
    **{k: k.lower() for k in ("S2A", "S2B", "S2C")},
}
FAMILY = {
    "S2_MSI_FAMILY": ("S2A", "S2B"),
    "MODIS_43A4": ("MODIS_TERRA", "MODIS_AQUA"),
    "OLI_FAMILY": ("L8_OLI", "L9_OLI2"),
}
NOMINAL = {
    "NAIP": tuple(zip((0.665, 0.560, 0.490, 0.842), (0.060, 0.060, 0.065, 0.115))),
    "S1_SAR": ((55465.76, 575),) * 2,
    "L8_TIRS": ((10.895, 0.59),),
    "L9_TIRS2": ((10.895, 0.59),),
    "SLSTR_LST": ((None, None),),
    "VIIRS_LST": ((None, None),),
    **{k: OPT[k] for k in ("ASTER_VNIR", "ASTER_TIR", "CB4A_MUX", "OLCI_EFR")},
}
GSD = {
    "NAIP": 1,
    "S1_SAR": 20,
    "L8_TIRS": 100,
    "L9_TIRS2": 100,
    "SLSTR_LST": 1000,
    "VIIRS_LST": 750,
    "ASTER_VNIR": 15,
    "ASTER_TIR": 90,
    "CB4A_MUX": 16,
    "OLCI_EFR": 300,
    "TREESATAI_AERIAL": 0.2,
}


def hls(name):
    m = re.search(r"HLS[.](S30|L30)[.]", name)
    if not m:
        raise ValueError(name)
    if m[1] == "S30":
        return "S2_MSI_FAMILY", S30
    return (
        "L9_OLI2" if "LC09" in name else "L8_OLI" if "LC08" in name else "OLI_FAMILY"
    ), L30


def platform(meta):
    p = meta["payload"]
    key = " ".join(
        str(meta.get(k, "")) for k in ("parent_product", "obs_id", "platform")
    )
    if p == "S2_MSI":
        match = re.search(r"S2[ABC](?=[_ .:/-]|$)", key.upper())
        return match[0] if match else "S2_MSI_FAMILY"
    if p in ("L8_OLI", "L9_OLI2", "L8_TIRS", "L9_TIRS2"):
        match = re.search("LC0[89]_", key)
        if match:
            return (("L8_OLI", "L9_OLI2") if "OLI" in p else ("L8_TIRS", "L9_TIRS2"))[
                match[0] == "LC09_"
            ]
    return p


def names(p, n):
    if p.startswith("S2"):
        return {
            10: S2,
            4: ("B02", "B03", "B04", "B08"),
        }[n]
    if p in ("L8_OLI", "L9_OLI2", "OLI_FAMILY"):
        return {6: L30, 7: ("B01", *L30)}[n]
    if p in ("L5_TM", "L7_ETM"):
        return ("B01", "B02", "B03", "B04", "B05", "B07")
    if p == "NAIP":
        return NAIP
    if p == "S1_SAR":
        return ("VV", "VH")
    if p == "GEOEYE1":
        return ("Blue", "Green", "Red", "NIR1")
    if p == "OLCI_EFR":
        return ("Oa04", "Oa06", "Oa08", "Oa11", "Oa17")
    if p == "ASTER_TIR":
        return tuple(f"B{i}" for i in range(10, 15))
    return tuple(f"B{i + 1:02}" for i in range(n))


@lru_cache(None)
def table(p):
    return np.genfromtxt(
        ROOT / "srf" / (CSV[p] + "_srf.csv"), delimiter=",", names=True
    )


@lru_cache(None)
def multi():
    return json.loads((ROOT / "multisat_v1/catalog.json").read_bytes())["bands"]


@lru_cache(None)
def curve(p, name):
    if p in FAMILY:
        a, b = [curve(k, name) for k in FAMILY[p]]
        x = np.union1d(a[0], b[0])
        return (
            x,
            sum(np.interp(x, t[0], t[1], left=0, right=0) for t in (a, b)) / 2,
            "official mean: " + a[2] + " + " + b[2],
        )
    if p in CSV:
        a = table(p)
        return a["wavelength_nm"], a[name.replace("B0", "B")], CSV[p] + "_srf.csv"
    if p.startswith("MODIS"):
        k = ("MYD" if p == "MODIS_AQUA" else "MOD") + "09A1/sur_refl_b" + name[1:]
    elif p == "GEOEYE1":
        k = "GEOEYE01/" + name
    else:
        k = ("LT05" if p == "L5_TM" else "LE07") + "/SR_B" + name[-1]
    a = multi()[k]["srf"]
    if a["unit"] != "nm" or (
        a["status"] != "observed"
        and not ("mcst.gsfc.nasa.gov" in a["source"] and "mean" in a["source"])
    ):
        raise ValueError(k)
    t = np.asarray(a["samples"])
    return t[:, 0], t[:, 2], a["source"]


@lru_cache(None)
def measured(p, name, g):
    x, y, source = curve(p, name)
    y = np.maximum(y, 0)
    step = np.gradient(x)
    step[[0, -1]] *= 0.5
    if not np.all(step > 0) or not y.max() > 0:
        raise ValueError((p, name))
    c = np.average(x, weights=y * step)
    if p.startswith("MODIS"):
        expected = (645, 858, 469, 555, 1240, 1640, 2130)[int(name[1:]) - 1]
        if abs(c - expected) > 25:
            raise ValueError((p, name, c))
    width = np.ptp(x[y >= y.max() / 2])
    a = Attribute(
        "observed",
        "nm",
        source,
        (),
        tuple(zip(x.tolist(), [0.0] * len(x), y.tolist(), step.tolist())),
    )
    return replace(sensor(float(c / 1000), float(width / 1000), g), srf=a)


@lru_cache(512)
def resolve(p, name, quantity, native=None):
    if p.startswith("S2"):
        g = (
            60
            if name in ("B01", "B09", "B10")
            else 10
            if name in ("B02", "B03", "B04", "B08")
            else 20
        )
    elif p.startswith("MODIS"):
        g = 500 if p == "MODIS_43A4" or name not in ("B01", "B02") else 250
    else:
        g = GSD.get(p, 30)
    if native is not None:
        g = native
    if p in NOMINAL:
        ph = sensor(*NOMINAL[p][names(p, len(NOMINAL[p])).index(name)], g)
    elif p in ("SPACENET_VHR", "TREESATAI_AERIAL"):
        ph = sensor(None, None, g)
    else:
        ph = measured(p, name, g)
    return Band(ph, quantity, *(name if p == "S1_SAR" else (None, None))), g


from typing import NamedTuple
from collections import Counter


class Processing(NamedTuple):
    reference_level: str = "unknown"
    atmospheric_correction: str = "unknown"
    brdf_normalized: bool | str = "unknown"
    bandpass_adjusted: bool | str = "unknown"
    reference_response: str = "unknown"


def processing(platform, quantity, calibration):
    # Audit only. No processing codes enter Operator or the identity registry.
    if calibration == "rhorc":
        return Processing("rayleigh_corrected", "rayleigh_only", False, False)
    if calibration == "harmonized":
        adjusted = platform.startswith("S2")
        return Processing("boa", "full", True, adjusted, "OLI-like" if adjusted else "unknown")
    if calibration == "L1C" or quantity == "toa":
        return Processing("toa", "none", False, False)
    if quantity == "dn":
        return Processing("uncalibrated_dn", "none")
    if quantity in ("gamma0", "sigma0"):
        return Processing("backscatter")
    if quantity == "radiance" and platform.startswith("OLCI"):
        return Processing("sensor_radiance", "none")
    if quantity == "reflectance" and platform.startswith(("S2", "L8_OLI", "L9_OLI", "CB4A", "MODIS")):
        return Processing("boa", "full", True if platform == "MODIS_43A4" else "unknown", False)
    return Processing()


def audit_processing(counts, training=None):
    rows = []
    for (platform, quantity, state), count in sorted(counts.items(), key=lambda item: str(item[0])):
        row = dict(platform=platform, quantity=quantity, processing=state._asdict(), channels=count)
        if training is not None:
            peers = [r for r in training if r["quantity"] == quantity]
            row["training_channels"] = sum(r["channels"] for r in peers if r["processing"] == row["processing"])
            row["field_support"] = {
                k: sum(r["channels"] for r in peers if r["processing"][k] == val)
                if val != "unknown" else None for k, val in row["processing"].items()
            }
        rows.append(row)
    return rows


def layout_counts(layouts):
    counts = Counter()
    for p, names, unit, cal, _ in layouts:
        counts[p, unit, processing(p, unit, cal)] += len(names)
    return counts


@dataclass(frozen=True)
class BoundView(View):
    band_names: tuple = ()
    platform: str = ""
    calibration: str = ""
    processing: tuple = ()


@dataclass(frozen=True)
class ChannelRecord:
    name: str
    x: torch.Tensor
    qa: torch.Tensor
    quantity: str
    calibration: str
    physics: object
    native_m: float
    tx_pol: str | None
    rx_pol: str | None
    processing: Processing


@dataclass(frozen=True)
class ObservationRecord:
    channels: tuple
    platform: str
    payload: str
    pitch: object
    date: str | None
    window: float | None
    metadata: tuple
    offset: float = 0.0

    def select(self, keys):
        order = tuple(b.name for b in self.channels)
        if not keys or len(set(keys)) != len(keys):
            raise ValueError(keys)
        return replace(
            self, channels=tuple(self.channels[order.index(k)] for k in keys)
        )

    def reorder(self, indices):
        if sorted(indices) != list(range(len(self.channels))):
            raise ValueError(indices)
        return replace(self, channels=tuple(self.channels[i] for i in indices))

    def view(self):
        c = self.channels
        return BoundView(
            torch.stack([b.x for b in c]),
            torch.stack([b.qa for b in c]),
            tuple(Band(b.physics, b.quantity, b.tx_pol, b.rx_pol) for b in c),
            self.pitch,
            max(b.native_m for b in c),
            self.date,
            self.offset,
            self.window,
            tuple(b.native_m for b in c),
            tuple(b.name for b in c),
            self.platform,
            c[0].calibration,
            tuple(b.processing for b in c),
        )


def bind(
    x, q, p, keys, quantity, pitch, meta, calibration=None, native=None, offset=0.0
):
    if len(keys) != len(set(keys)) or x.shape != q.shape:
        raise ValueError(keys)
    channels = []
    for name, a, m in zip(keys, x, q, strict=True):
        band, g = resolve(p, name, quantity, native)
        channels.append(
            ChannelRecord(
                name,
                a,
                m,
                quantity,
                calibration or quantity,
                band.physics,
                g,
                band.tx_pol,
                band.rx_pol,
                processing(p, quantity, calibration),
            )
        )
    return ObservationRecord(
        tuple(channels),
        p,
        meta.get("payload", p),
        pitch,
        meta.get("acq_date"),
        meta.get("window_days"),
        tuple(meta.items()),
        offset,
    )


def optical_ids(bands):
    # opt_s records have two storage permutations. Read the actual workbook
    # column names in cache order, without trusting the historic platform.
    ids = []
    for b in bands:
        label = b.physics.center.source.rsplit("_", 1)[-1]
        ids.append(label if label == "B8A" else f"B{int(label[1:]):02d}")
    if set(ids) != set(S2) - {"B06"} or len(ids) != 9:
        raise ValueError(ids)
    return tuple(ids)


def training(v, meta):
    p = platform(meta)
    if p == "ASTER_VNIR_TIR":
        p = {3: "ASTER_VNIR", 5: "ASTER_TIR"}[len(v.bands)]
    native = v.band_native_m[0] if p in ("SPACENET_VHR", "GEOEYE1") else None
    return bind(
        v.x,
        v.q,
        p,
        optical_ids(v.bands)
        if p.startswith("S2") and len(v.bands) == 9
        else names(p, len(v.bands)),
        v.unit,
        v.pitch,
        meta,
        native=native,
        offset=v.offset,
    ).view()

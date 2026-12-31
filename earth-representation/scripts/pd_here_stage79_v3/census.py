from collections import Counter, defaultdict
from pathlib import Path

from .batch import allrows, frozen
from .data import DEST, OUT, ROOT, Inputs, matched, save, sha, visible
from .geometry import days, eligible, latent, stratum
from .physics import identity_map, registration
from .physics import vocab as vocabulary


def lock():
    paths = [
        DEST / "availability.json",
        OUT / "manifest.json",
        *sorted(Path(__file__).parent.with_name("pd_here_stage79_v2").glob("*.py")),
    ]
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def census():
    DEST.mkdir(exist_ok=True)
    d = Inputs()
    _, bad = frozen()
    m = d.m
    assert len(m["train"]) == 3000 and not set(m["train"]) & set(m["h1"])
    assert not any(
        m["audit"][k]
        for k in ("site_overlap", "parent_overlap", "forbidden_train", "geo_overlap")
    )
    registration_keys = defaultdict(set)
    ledger = defaultdict(Counter)
    sites = defaultdict(set)
    vocab = set()
    counts = Counter()
    coverage = defaultdict(Counter)
    for s in m["train"]:
        for i in m["by"][s]:
            if i not in bad:
                v = d.get(i)
                cov = coverage[d.obs[i]["payload"]]
                cov["views"] += 1
                cov["timestamp"] += int(bool(v.date))
                cov["explicit_temporal_weights"] += int(
                    bool(d.obs[i].get("temporal_samples"))
                )
                cov["joint_nodes"] += int(bool(d.obs[i].get("joint_response")))
                for j, band in enumerate(v.bands):
                    p = band.physics
                    cov["bands"] += 1
                    cov["measured_srf"] += int(
                        bool(p.srf.samples)
                        and p.srf.status == "observed"
                        and band.quantity not in ("lst", "gamma0", "sigma0")
                        and band.tx_pol is None
                    )
                    cov["reported_centre"] += int(bool(p.center.summary))
                    cov["measured_psf"] += int(
                        bool(p.psf.samples) and p.psf.status == "observed"
                    )
                    registration_keys[registration(band)].add((d.obs[i]["payload"], j))
                vocab.update((d.obs[i]["payload"], j) for j in range(len(v.bands)))
        for i, j, g in m["eligible"][s]:
            x, y = d.obs[i], d.obs[j]
            assert stratum(x, y) != "held"
            if eligible(x, y):
                counts["legal"] += 1
                sites["legal"].add(s)
                if (
                    abs(days(x, y)) <= 7
                    and max(x["window_days"] or 0, y["window_days"] or 0) <= 7
                ):
                    counts["near"] += 1
                    counts["near_landsat"] += stratum(x, y) == "landsat"
    for ix, (i, es) in enumerate(allrows(d, bad)):
        x = d.obs[i]
        a = d.get(i)
        q = visible(a, i, 0)
        for j, g in es:
            y = d.obs[j]
            if not eligible(x, y):
                continue
            b = d.get(j)
            key = x["payload"] + "->" + y["payload"]
            k = stratum(x, y)
            vs = [] if b.unit == "dn" else list(matched(a, b, q, g))
            z = list(latent(a, b, q))
            for name in ("all", k, key):
                t = ledger[name]
                t["loaded"] += 1
                for tag, n in zip(
                    ("value", "C2", "C3"),
                    (sum(c.size for _, c, _ in vs), len(z[0][0]), len(z[1][0])),
                ):
                    t[tag + "_cells"] += n
                    t[tag + "_edges"] += int(n > 0)
                    if n:
                        sites[name + "_" + tag].add(x["site_id"])
        if ix % 1000 == 0:
            print(ix, flush=True)
    for k in set(ledger).intersection(("S2_MSI->SLSTR_LST", "S1_SAR->VIIRS_LST")):
        print(k, ledger[k])
        assert (
            ledger[k]["value_edges"]
            and not ledger[k]["C2_edges"]
            and not ledger[k]["C3_edges"]
        )
    print(counts, ledger["all"], flush=True)
    index = {k: i + 1 for i, k in enumerate(sorted(vocab))}
    mapping = {
        k: index[next(iter(v))] for k, v in registration_keys.items() if len(v) == 1
    }
    vocabulary.cache_clear()
    identity_map.cache_clear()
    save(
        DEST / "census.json",
        {
            "identity_map": mapping,
            "lock": lock(),
            "geometry": sha(Path(__file__).with_name("geometry.py")),
            "audit": m["audit"],
            "counts": counts,
            "coverage": coverage,
            "sites": {k: len(v) for k, v in sites.items()},
            "ledger": ledger,
            "vocab": sorted(vocab),
            "seed": 0,
            "updates": 0,
        },
    )

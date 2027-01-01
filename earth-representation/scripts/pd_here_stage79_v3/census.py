from collections import Counter, defaultdict
from pathlib import Path

from .batch import allrows, frozen
from .data import DEST, OUT, ROOT, Inputs, matched, save, sha, read
from .geometry import days, eligible, latent, stratum
from .physics import identity_map, registration, channel_index
from .physics import vocab as vocabulary


def lock():
    paths = [
        *[
            Path(__file__).with_name(k + ".py")
            for k in (
                "census",
                "physics",
                "geometry",
                "data",
                "batch",
                "statistics79",
                "descriptors",
            )
        ],
        *[
            ROOT / "data/physics/srf" / (n + "_srf.csv")
            for n in ("s2a", "s2b", "s2c", "landsat8_oli", "landsat9_oli2")
        ],
        ROOT / "data/physics/multisat_v1/catalog.json",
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
    qty = {}
    curves = {}
    from .descriptors import audit_processing

    states = Counter()
    platforms = defaultdict(Counter)
    counts = Counter()
    coverage = defaultdict(Counter)
    for s in m["train"]:
        for i in m["by"][s]:
            if i not in bad:
                v = d.get(i)
                platforms[v.platform]["views"] += 1
                platforms[v.platform]["order/" + ",".join(v.band_names)] += 1
                cov = coverage[d.obs[i]["payload"]]
                cov["views"] += 1
                cov["timestamp"] += int(bool(v.date))
                cov["explicit_temporal_weights"] += int(
                    bool(d.obs[i].get("temporal_samples"))
                )
                cov["joint_nodes"] += int(bool(d.obs[i].get("joint_response")))
                for j, band in enumerate(v.bands):
                    states[v.platform, band.quantity, v.processing[j]] += 1
                    j = channel_index(d.obs[i], j, len(v.bands))
                    p = band.physics
                    qty[d.obs[i]["payload"], j] = band.quantity
                    if (
                        p.srf.samples
                        and p.srf.status == "observed"
                        and band.quantity not in ("lst", "gamma0", "sigma0")
                    ):
                        platforms[v.platform]["measured"] += 1
                        if p not in curves:
                            curves[p] = audit_curve(p)
                        gap = curves[p]["center_error_nm"]
                        platforms[v.platform]["max_center_error_nm"] = max(
                            gap, platforms[v.platform]["max_center_error_nm"]
                        )
                        if gap > 5:
                            raise ValueError((i, j, gap))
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
                    vocab.add((d.obs[i]["payload"], j))
        for i, j, g in m["eligible"][s]:
            x, y = d.obs[i], d.obs[j]
            assert stratum(x, y) != "held"
            if eligible(x, y):
                counts["legal"] += 1
                sites["legal"].add(s)
                if (
                    abs(days(x, y)) <= 7
                    and max(x["window_days"], y["window_days"]) <= 7
                ):
                    counts["near"] += 1
                    counts["near_landsat"] += stratum(x, y) == "landsat"
    no_value, no_support = set(), set()
    for ix, (i, es) in enumerate(allrows(d, bad)):
        x = d.obs[i]
        a = d.get(i)
        q = a.q
        for j, g in es:
            y = d.obs[j]
            if not eligible(x, y):
                continue
            b = d.get(j)
            key = x["payload"] + "->" + y["payload"]
            k = stratum(x, y)
            vs = [] if b.unit == "dn" else list(matched(a, b, q, g))
            z = list(latent(a, b, q))
            if not any(c.size for _, c, _ in vs):
                no_value.add((i, j))
                if not any(len(row[0]) for row in z):
                    no_support.add((i, j))
            for name in (
                ("all", k, key, "excluded_run") if k != "landsat" else ("all", k, key)
            ):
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
        k: index[next(iter(v))] if len(v) == 1 else 0
        for k, v in registration_keys.items()
    }
    vocabulary.cache_clear()
    identity_map.cache_clear()
    old = {
        (a, b)
        for s in m["train"]
        for a, b, g in d.old[s]
        if eligible(
            dict(d.original[a], _clock=d.original[a]),
            dict(d.original[b], _clock=d.original[b]),
        )
    }
    new = {(a, b) for s in m["train"] for a, b, g in m["eligible"][s]}
    from .geometry import lineage

    sampled = Counter()
    for src, dst in old - new:
        counts["lost/" + d.obs[src]["payload"] + "->" + d.obs[dst]["payload"]] += 1
    d.exclude = False
    base = list(allrows(d, bad, 0))
    d.exclude = True
    for (a, e), (b, f) in zip(base, allrows(d, bad, 0), strict=True):
        assert a == b and all(stratum(d.obs[a], d.obs[j]) != "landsat" for j, g in f)
        sampled["sources"] += 1
        sampled["before"] += len(e)
        sampled["after"] += len(f)
        sampled["substitutes"] += len(set(f) - set(e))
        sampled["lost_all"] += int(bool(e) and not f)
        for j, g in e:
            sampled[lineage(d.obs[a], d.obs[j])] += 1
    grid = read(DEST / "availability.json")["grid"]
    streams = {}
    for exclude in (False, True):
        pairs = Counter(
            (d.obs[i]["payload"] + "->" + d.obs[j]["payload"])
            for i, j in new
            if i in grid and j in grid and eligible(d.obs[i], d.obs[j], exclude)
        )
        usable = Counter(
            d.obs[i]["payload"] + "->" + d.obs[j]["payload"]
            for i, j in new - no_support
            if i in grid and j in grid and eligible(d.obs[i], d.obs[j], exclude)
        )
        streams[str(exclude)] = dict(
            usable_edges=sum(usable.values()),
            usable_directions=usable,
            usable_cross_directions=sum(
                k.split("->")[0] != k.split("->")[1] for k in usable
            ),
            edges=sum(pairs.values()),
            directions=pairs,
            cross_directions=sum(k.split("->")[0] != k.split("->")[1] for k in pairs),
        )
    changes = dict(
        exclusion_epoch0=sampled,
        original=sum(map(len, d.old.values())),
        raw_candidates=sum(len(m["edges"].get(s, [])) for s in m["train"]),
        removal_reasons=Counter(
            (
                "conflict"
                if any(d.obs[i]["_clock"]["conflict"] for i in (a, b))
                else "time_support"
            )
            for a, b in old - new
        ),
        old=len(old),
        new=len(new),
        added=sorted(new - old),
        removed=sorted(old - new),
        conflicts={i: o["_clock"] for i, o in d.obs.items() if o["_clock"]["conflict"]},
        lineage=Counter(lineage(d.obs[a], d.obs[b]) for a, b in new),
        strata_changes=[
            (a, b)
            for a, b in new & old
            if stratum(d.original[a], d.original[b]) != stratum(d.obs[a], d.obs[b])
        ],
    )
    save(
        DEST / "index.json",
        dict(
            version=18,
            eligible=m["eligible"],
            no_support=sorted(no_support),
            no_value=sorted(no_value),
            changes=changes,
            clock={i: o["_clock"] for i, o in d.obs.items()},
        ),
    )
    save(
        DEST / "census.json",
        {
            "version": 18,
            "platforms": platforms,
            "streams": streams,
            "full_source": True,
            "grids": Counter(n for n, _ in grid.values()),
            "processing": audit_processing(states),
            "center_mismatches": 0,
            "missing_wavelength": {
                "SPACENET_VHR": "train npz data+bbox only, MS order undocumented",
                "TREESATAI_AERIAL": "no descriptions, fourth color interpretation alpha; NIR unverified",
            },
            "curves": list(curves.values()),
            "quantities": [qty[k] for k in sorted(vocab)],
            "index": sha(DEST / "index.json"),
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


def audit_curve(p):
    import numpy as np
    from .physics import UNITS, OMEGA, spectrum

    a = np.array(p.srf.samples, float)
    x = a[:, 0] * UNITS[p.srf.unit]
    wt = np.maximum(0, a[:, 2]) * a[:, 3]
    wt /= wt.sum()
    z, _ = spectrum(p)
    enriched = None
    if (
        len(x) > 1
        and np.all(np.diff(x) > 0)
        and np.allclose(np.diff(x), np.diff(x)[0])
        and np.ptp(a[:, 3]) < 1e-9
    ):
        # Numerical sensitivity only: subdivide the tabulated response linearly.
        grid = np.linspace(x[0], x[-1], (len(x) - 1) * 4 + 1)
        r = np.interp(grid, x, np.maximum(0, a[:, 2]))
        r[[0, -1]] *= 0.5
        ref = (r / r.sum()) @ np.exp(1j * np.outer(np.log(grid), OMEGA))
        enriched = float(abs(z - ref).max())
    return dict(
        center_error_nm=float(
            abs(x @ wt - p.center.summary[0] * UNITS[p.center.unit]) * 1000
        ),
        refined_linear_gap=enriched,
        provenance=p.srf.source,
        rule="discrete masses; uniform grid 4x linear sensitivity only",
        source=str(p.srf.status),
        nodes=len(x),
        max_gap_um=float(np.max(np.abs(np.diff(x)), initial=0)),
        max_phase=float(np.max(np.abs(np.diff(np.log(x))), initial=0) * 512),
        modulus=[float(abs(t).mean()) for t in np.array_split(z, 4)],
        center_gap=float(
            abs(
                z
                - np.exp(
                    1j * OMEGA * np.log(p.center.summary[0] * UNITS[p.center.unit])
                )
            ).mean()
        )
        if p.center.summary
        else None,
        discrete_error=float(
            abs(z - wt @ np.exp(1j * np.outer(np.log(x), OMEGA))).max()
        ),
        reference={
            str(k): float(
                abs(
                    wt @ np.exp(1j * np.outer(np.log(x), np.geomspace(1, k, 64)))
                ).mean()
            )
            for k in (32, 64, 512)
        },
    )

"""Run with the local Arrow interpreter. Read only the authorized v1 tables."""

import hashlib, json, random
from pathlib import Path
from collections import defaultdict, Counter
import pyarrow.parquet as pq
import shapely as sh

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/pd_here_s60"
D = ROOT / "outputs/eo_30k/eo30k_training"
OUT = BASE / "stage79_v2"


def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


from split_rules import protected as held


def build():
    files = [
        D / f
        for f in (
            "sites.parquet",
            "observations.parquet",
            "relations.parquet",
            "fast_3k_manifest.json",
        )
    ] + [BASE / "stage75_eo30k/split_5k_v1.json", BASE / "stage76/catalog.json"]
    hashes = {p.name: digest(p) for p in files}
    old = json.loads(files[-2].read_bytes())["h1"]
    catalog = json.loads(files[-1].read_bytes())
    H = {g["site_id"] for g in old}
    assert len(H) == 359
    fast = set(json.loads(files[3].read_bytes())["site_ids"])
    S = {g["site_id"]: g for g in pq.read_table(files[0]).to_pylist()}
    O = {o["obs_id"]: o for o in pq.read_table(files[1]).to_pylist()}
    by = defaultdict(list)
    for i, o in O.items():
        by[o["site_id"]].append(i)

    def fields(ids, k):
        return {S[i][k] for i in ids if S[i][k]}

    def parents(ids):
        return {
            O[i]["parent_product"]
            for sid in ids
            for i in by[sid]
            if O[i]["parent_product"]
        }

    def box(x):
        b = json.loads(x["bbox_json"])
        assert len(b) == 4 and b[0] <= b[2] and b[1] <= b[3], b
        return sh.box(*b)

    def footprint(s):
        return sh.envelope(
            sh.union_all([box(S[s])] + [box(O[i]) for i in by[s] if O[i]["bbox_json"]])
        )

    bounds = {s: footprint(s) for s in S}

    def exclude(pool, test):
        tree = sh.STRtree(
            [
                sh.box(x - 0.05, y - 0.05, u + 0.05, v + 0.05)
                for s in test
                for x, y, u, v in [bounds[s].bounds]
            ]
        )
        ps = parents(test)
        iso = fields(test, "iso_group")
        geo = fields(test, "geo_cell_5deg")
        return {
            s
            for s in pool - test
            if S[s]["iso_group"] not in iso
            and S[s]["geo_cell_5deg"] not in geo
            and not parents([s]) & ps
            and not len(tree.query(bounds[s]))
        }

    pool = exclude(set(S), H)
    rng = random.Random(79)
    # Independent probe fitting pool. H1 remains strictly evaluation only.
    candidates = sorted(
        s
        for s in pool - fast
        if s.startswith("anchor:")
        and {"S2_MSI", "S1_SAR"}
        <= set(
            S[s]["actual_payloads_json"]
            .strip("[]")
            .replace('"', "")
            .replace(" ", "")
            .split(",")
        )
        and "TIRS" in S[s]["actual_payloads_json"]
    )
    rng.shuffle(candidates)
    fit = set(candidates[:64])
    assert len(fit) >= 20, len(fit)
    pool = exclude(pool, fit)

    def sub(s):
        return S[s]["legacy_subtype"]

    train = set()
    for k, n in sorted(Counter(map(sub, fast)).items()):
        choices = sorted(s for s in pool if sub(s) == k)
        rng.shuffle(choices)
        choices.sort(key=lambda s: s not in fast)
        print(k, n, len(choices)) if len(choices) < n else None
        train.update(choices[:n])
    assert len(train) == 3000, len(train)
    assert train == exclude(train, H | fit)
    ids = train | H | fit
    obs = {i: O[i] for s in sorted(ids) for i in by[s]}
    edges = defaultdict(list)
    for batch in pq.ParquetFile(files[2]).iter_batches(batch_size=8192):
        for r in batch.to_pylist():
            s = r["site_id"]
            if s not in ids:
                continue
            a, b = r["src_obs_id"], r["dst_obs_id"]
            assert obs[a]["site_id"] == obs[b]["site_id"] == s
            ok = bool(
                r["legal"]
                and r["dst_calibration_ok"]
                and "quantitative" in r["allowed_supervision_types"].split(";")
            )
            edges[s].append(
                [a, b, ok, r["common_grid_m"], r["allowed_supervision_types"]]
            )
    # Only evaluation may recover the originally protected MSI/TIRS observations.
    B = []
    for g in old:
        for rid, e in g["edges"].items():
            if e[0] != "B":
                continue
            r = catalog["rel"][rid]
            a, b = r["obs_a"], r["obs_b"]
            assert held(obs[a]["payload"], obs[b]["payload"])
            for x, y in [(a, b), (b, a)]:
                if "TIRS" in e[1]:
                    if obs[y]["calibration_ok"]:
                        B.append([x, y, 160])
                else:
                    B.extend(
                        [x, y, gsize]
                        for i, j, ok, gsize, _ in edges[g["site_id"]]
                        if (i, j) == (x, y) and ok
                    )

    def forbidden(x, y):
        return held(obs[x]["payload"], obs[y]["payload"])

    eligible = {
        s: [[x, y, z] for x, y, ok, z, _ in edges[s] if ok and not forbidden(x, y)]
        for s in sorted(train)
    }
    assert all(not forbidden(x, y) for es in eligible.values() for x, y, _ in es)
    audit = dict(
        files=hashes,
        train=len(train),
        h1=len(H),
        probe_fit=len(fit),
        retained=len(train & fast),
        site_overlap=len(train & H),
        parent_overlap=len(parents(train) & parents(H)),
        geo_overlap=len(fields(train, "geo_cell_5deg") & fields(H, "geo_cell_5deg")),
        buffer_deg=0.05,
        forbidden_train=0,
        subtypes=Counter(map(sub, train)),
        B=len(B),
    )
    print(audit)
    assert all(digest(p) == hashes[p.name] for p in files)
    obj = dict(
        audit=audit,
        train=sorted(train),
        h1=sorted(H),
        fit=sorted(fit),
        obs=obs,
        by={s: by[s] for s in sorted(ids)},
        sites={s: S[s] for s in sorted(ids)},
        edges=edges,
        eligible=eligible,
        B=B,
    )
    (OUT / "manifest.json").write_text(
        json.dumps(obj, allow_nan=False), encoding="utf8"
    )


if __name__ == "__main__":
    build()

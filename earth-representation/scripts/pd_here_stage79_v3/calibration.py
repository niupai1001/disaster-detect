"""Frozen, cross-fitted C2 radiometric readout. No optimizer updates."""

from collections import defaultdict, Counter
import hashlib, json, random, math
import torch
from .data import Inputs, DEST, V17, REFERENCES, OUT, sha, read, save
from .model import Encoder, cell_target
from .batch import bundle
from .geometry import eligible

ROOT17 = V17 / "s79joint_v17_u"
ORIGIN = ROOT17 / "step_12000.pt"
EMA = ROOT17 / "ema_12000.pt"
HASH = {
    "step_12000.pt": "2cc9c7d7e77da6fbc03291ce1040004e3a329378801a5ee8fdbbe8d5a5c7f29c",
    "ema_12000.pt": "6fa18eb62f5d5cc4d5fdc2f74a02a5de95ebed70e8b895520b6afd9f39d4ed5e",
    "ema_14000.pt": "ac4a5743fd89bdbf7718a28fe79c2f7039eda6c9bff8ba5cbad8aa51f03cb409",
}
PAY = (
    "S2_MSI S1_SAR L8_OLI L9_OLI2 L8_TIRS SLSTR_LST OLCI_EFR VIIRS_LST CB4A_MUX".split()
)
CAL = DEST.parent / "stage79_joint_v18" / "calibration_12k.pt"
META = CAL.with_suffix(".json")


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pinned(path):
    if (
        path.resolve() != (ROOT17 / path.name).resolve()
        or digest(path) != HASH[path.name]
    ):
        raise ValueError("Unregistered fork asset")
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    assert ck["version"] == 17 and ck["step"] == int(path.stem.split("_")[-1])
    return ck


def reference(path=EMA):
    ck = pinned(path)
    enc = Encoder(False, entry_mode="single")
    enc.load_state_dict(
        ck["encoder"]
        if "encoder" in ck
        else {k[8:]: v for k, v in ck["net"].items() if k.startswith("encoder.")}
    )
    return enc.eval().requires_grad_(False).cuda()


def split(d):
    m = d.m
    sites = sorted(m["train"])
    parents = {
        s: {
            d.obs[x]["parent_product"]
            for x in m["by"][s]
            if d.obs[x].get("parent_product")
        }
        for s in sites
    }
    thermal = {
        s
        for s in sites
        if any(
            d.obs[a]["payload"] == "S2_MSI" and d.obs[b]["payload"] == "SLSTR_LST"
            for a, b, g in m["eligible"][s]
        )
    }

    def groups(ids, key):
        root = {s: s for s in ids}

        def find(a):
            while root[a] != a:
                root[a] = root[root[a]]
                a = root[a]
            return a

        seen = {}
        for s in ids:
            for p in sorted(parents[s] | {str(key(m["sites"][s]))}):
                root[find(s)] = find(seen.setdefault(p, s))
        g = defaultdict(list)
        for s in ids:
            g[find(s)].append(s)
        return list(g.values())

    # Whole geographic/lineage components; quarantine all co-members.
    blocks = groups(sites, lambda t: (math.floor(t["lon"]), math.floor(t["lat"])))
    random.Random(73).shuffle(blocks)
    options = {0: []}
    for block in blocks:
        n = len(thermal.intersection(block))
        if n:
            for k, v in list(options.items()):
                if k + n <= 24 and (
                    k + n not in options or len(v) + len(block) < len(options[k + n])
                ):
                    options[k + n] = v + block
    exclude = sorted(options[min(options, key=lambda k: abs(k - 20))])
    hold = sorted(thermal.intersection(exclude))
    assert 18 <= len(hold) <= 22
    # Preserve parent components first, then longitude quantile blocks.
    components = groups(sorted(set(sites) - set(exclude)), lambda t: t["site_id"])
    components.sort(key=lambda b: sum(m["sites"][s]["lon"] for s in b) / len(b))
    blocks = [[] for _ in range(16)]
    pos = 0
    for block in components:
        blocks[16 * pos // (len(sites) - len(exclude))].extend(block)
        pos += len(block)
    ab = [[], []]
    for i, block in enumerate(blocks):
        ab[i % 2].extend(block)
    products = [set().union(*(parents[s] for s in block)) for block in ab + [exclude]]
    assert all(not products[i] & products[j] for i, j in [(0, 1), (0, 2), (1, 2)])
    folds = {s: i for i, b in enumerate(ab) for s in b}
    assert len(folds) + len(exclude) == len(sites)
    return dict(
        site_fold=folds,
        fold_sizes=list(map(len, ab)),
        shared_sites=0,
        shared_parent_products=0,
        internal_slstr_holdout=hold,
        excluded=exclude,
        thermal_candidates=len(thermal),
        holdout_sha=hashlib.sha256(json.dumps(hold).encode()).hexdigest(),
    )


def representatives(d, folds):
    grid = read(DEST / "availability.json")["grid"]
    groups = defaultdict(dict)
    for s, f in folds.items():
        for k in d.m["by"][s]:
            p = d.obs[k]["payload"]
            if p in PAY and k in grid:
                groups[f, p].setdefault(s, k)
    ids = []
    for key in sorted(groups):
        rows = list(groups[key].values())
        random.Random(str(key)).shuffle(rows)
        ids.extend(rows[:160])
    assert len(groups) == 18, groups.keys()
    return ids


@torch.no_grad()
def samples(d, enc, ids, folds, op):
    out = [[], []]
    for start in range(0, len(ids), 16):
        keys = ids[start : start + 16]
        b = bundle(d, [(k, []) for k in keys], REFERENCES, None, cross=False)
        h = enc(b, True)[0][2].float()
        desc = op(b.raw)
        y, m = cell_target(b.x, b.qa, 14, b.scale[:, None].unbind(-1))
        mask = ((m > 0).sum(1) >= 2) & (m.sum(1).square() >= 1.8 * m.square().sum(1))
        for i, k in enumerate(keys):
            v = d.get(k)
            pay = d.obs[k]["payload"]
            for j in mask[i].nonzero().flatten().tolist():
                w = m[i, :, j]
                w = w / w.sum()
                x = h[i] - (w @ h[i])
                t = y[i, :, j] - w @ y[i, :, j]
                ok = w > 0
                out[folds[d.obs[k]["site_id"]]].append(
                    (
                        (v.bands[j].quantity, pay, v.band_names[j]),
                        x[ok],
                        desc[i, j],
                        t[ok],
                        w[ok],
                    )
                )
    return out


def system(rows):
    count = Counter(k for k, *_ in rows)
    pays = defaultdict(set)
    bands = Counter()
    for q, p, b in count:
        pays[q].add(p)
        bands[q, p] += 1
    xs = []
    ys = []
    ds = []
    gs = []
    for k, x, d, y, w in rows:
        q, p, b = k
        a = (w / (len(pays) * len(pays[q]) * bands[q, p] * count[k])).sqrt()
        xs.append(x * a[:, None])
        ys.append(y * a)
        ds.append(d)
        gs.append(len(w))
    x = torch.cat(xs).double()
    y = torch.cat(ys).double()
    # One descriptor per observation channel. Use segment sums instead of
    # materializing a design matrix with 65536 columns.
    d = torch.stack(ds).double()
    g = torch.arange(len(rows), device=x.device).repeat_interleave(
        torch.tensor(gs, device=x.device)
    )

    def transpose(t):
        tmp = x.new_zeros(len(rows), 512).index_add_(0, g, x * t[:, None])
        return tmp.T @ d

    def mv(b):
        return transpose((x * (d @ b.T)[g]).sum(1)) + 1e-3 * b

    return mv, transpose(y)


def solve(rows):
    mv, b = system(rows)
    z = torch.zeros_like(b)
    r = b.clone()
    p = r.clone()
    rr = r.square().sum()
    base = rr.clone()
    for i in range(5000):
        ap = mv(p)
        alpha = rr / (p * ap).sum()
        z += alpha * p
        r -= alpha * ap
        new = r.square().sum()
        if i % 10 == 0 and new < base * 8e-11:
            break
        p = r + (new / rr) * p
        rr = new
    err = float((mv(z) - b).norm() / b.norm())
    print("CG", i + 1, err, flush=True)
    assert err < 1e-5
    return z, dict(iterations=i + 1, relative_residual=err)


def score(rows, b):
    vals = defaultdict(list)
    for (_, p, _), x, d, y, w in rows:
        vals[p].append(
            torch.stack(
                [(w * (x @ (b.float() @ d) - y).square()).sum(), (w * y.square()).sum()]
            )
        )
    return {
        p: dict(channels=len(v), r2=float(1 - (t := torch.stack(v).sum(0))[0] / t[1]))
        for p, v in vals.items()
    }


def compare(rows, bs):
    ds = {}
    for (_, p, j), x, d, y, w in rows:
        ds.setdefault((p, j), d)
    x = torch.cat([x for (_, p, _), x, *_ in rows if p == "S2_MSI"][:40])
    summary = {}
    for p in PAY:
        d = torch.stack([v for (pay, _), v in ds.items() if p == pay])
        a, b = [d @ mat.float().T for mat in bs]
        summary[p] = dict(
            weight_cos=torch.cosine_similarity(a, b).tolist(),
            prediction_r=torch.cosine_similarity(x @ a.T, x @ b.T, dim=0).tolist(),
        )
    thermal = torch.stack(
        [
            next(v for (pay, _), v in ds.items() if p == pay)
            for p in ["L8_TIRS", "SLSTR_LST", "VIIRS_LST"]
        ]
    )
    return summary, torch.linalg.svdvals(thermal).tolist()


def calibrate():
    d = Inputs()
    meta = split(d)
    print(meta["fold_sizes"], len(meta["excluded"]), flush=True)
    folds = meta["site_fold"]
    ids = representatives(d, folds)
    ref = reference()
    op = ref.entry.operator
    rows = samples(d, ref, ids, folds, op)
    bs, cg = zip(*(solve(r) for r in rows))
    meta["cg"] = cg
    meta["compare"], meta["thermal_singular_values"] = compare(rows[0] + rows[1], bs)
    for name in ["ema", "online"]:
        if name == "online":
            rows = samples(d, reference(ORIGIN), ids, folds, op)
        meta[name] = {
            k: score(rows[1 - i], bs[i]) for i, k in enumerate(("A_to_B", "B_to_A"))
        }
    print(meta["ema"], flush=True)
    state = dict(
        B_A=bs[0].cpu(),
        B_B=bs[1].cpu(),
        ref_operator=op.cpu().state_dict(),
        version=18,
        **meta,
    )
    torch.save(state, CAL)
    save(
        META,
        dict(
            version=18,
            origins=HASH,
            calibration_sha=digest(CAL),
            manifest=sha(OUT / "manifest.json"),
            ridge=1e-3,
            ids=ids,
            **meta,
        ),
    )


def prepare():
    """Migrate sealed v17 metadata only, never validation image tensors."""
    from .runtime import partitions
    from .census import lock

    DEST.mkdir(exist_ok=True)
    gate = read(V17 / "s79joint_ep00_base_single_phys_73/preflight.json")
    assert (
        gate["passed"]
        and gate["partitions"] == partitions()
        and len(partitions()) == 10
    )
    for name in ("availability", "index", "census"):
        p = V17 / (name + ".json")
        assert sha(p) == gate["signature"][name]
        data = read(p)
        assert data["version"] == 17
        data["version"] = 18
        if name == "census":
            data.update(
                index=sha(DEST / "index.json"), lock=lock(), source_census_sha=sha(p)
            )
        save(DEST / p.name, data)


def support_audit():
    from .sampling import SiteStreams
    from .data import matched
    from dataclasses import replace
    from concurrent.futures import ThreadPoolExecutor

    d = Inputs()
    stream = SiteStreams(
        d, read(DEST / "availability.json")["grid"], read(META)["site_fold"]
    )

    def check(row):
        a, ((b, g),) = row
        x, y = d.get(a), d.get(b)
        x, y = [replace(v, q=v.q.all(0).expand_as(v.q)) for v in (x, y)]
        pair = next(matched(x, y, x.q, g), None)
        if pair is None:
            return (a, b, "empty")
        w = pair[1].weight.double()
        return (
            a,
            b,
            "valid"
            if len(w) >= 2 and w.sum() ** 2 >= 1.8 * w.square().sum()
            else "small",
        )

    with ThreadPoolExecutor(4) as pool:
        rows = list(
            pool.map(
                check,
                (
                    r
                    for dirs in stream.sites.values()
                    for edges in dirs.values()
                    for r in edges
                ),
            )
        )
    counts = Counter(x[-1] for x in rows)
    save(
        DEST / "support18.json",
        dict(counts=counts, rejected=[r for r in rows if r[-1] != "valid"]),
    )
    print(counts)
    assert not counts["empty"]

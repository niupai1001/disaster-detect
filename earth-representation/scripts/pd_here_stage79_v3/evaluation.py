"""Held-out physical errors, geographic frozen linear probes and Scorecard ABI."""

from collections import defaultdict
from dataclasses import replace

import numpy as np
import torch
from pd_here_stage72.batch import _is_exact_rgb, _wavelength_um
from torch.nn import functional as F

from .batch import bundle, frozen, physical
from .data import DEST, OUT, REFERENCES, matched, sha
from .geometry import days, protected, stratum, evaluate, lineage
from .physics import register, OMEGA, KXY, OT


def contract(arch="base", entry_mode="single"):
    if arch not in ARCHES or entry_mode not in ("dual", "single", "xband_integral"):
        raise ValueError(arch)
    base = dict(
        omega=OMEGA.tolist(),
        kxy=KXY.tolist(),
        ot=OT.tolist(),
        width=33,
        pol_dims=15,
        pol_init="pi/4",
        entry_init="isotropic",
        entry_scale="d/8+col_scale",
        scratch_init="swin_trunc_ls0.1",
        arch=arch,
        entry_mode=entry_mode,
        response="unified_zero_anchored_asinh",
        cross_source="full_qa",
        version=16,
        scale="pi/8",
        gain=[1, 0.25, 0.25],
        units=REFERENCES,
    )
    if entry_mode == "xband_integral":
        base.update(
            xband_heads=4,
            xband_norm="softrms",
            xband_agg="per_dim_softmax_zero_init",
        )
    return base


from .model import Encoder, ARCHES


def export_encoder(enc, path, stats, step=0):
    assert stats == frozen()[0]
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "format": "pd_here_stage79_joint",
            "version": 16,
            "arch": enc.arch,
            "contract": contract(enc.arch, enc.entry_mode),
            "entry_mode": enc.entry_mode,
            "input_mode": getattr(enc, "input_mode", "dual"),
            "backbone": getattr(enc, "backbone", "swin_base"),
            "step": step,
            "stats": stats,
            "manifest": sha(OUT / "manifest.json"),
            "registration_sha": sha(DEST / "census.json"),
            "encoder": enc.state_dict(),
        },
        tmp,
    )
    tmp.replace(path)


def load_encoder(path, device="cuda", *, for_inference=False):
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (
        ck.get("format") != "pd_here_stage79_joint"
        or ck.get("version") != 16
        or ck.get("contract") != contract(ck.get("arch"), ck.get("entry_mode"))
        or ck.get("stats") != REFERENCES
    ):
        raise ValueError("Incompatible joint encoder or measurement units")
    if for_inference:
        if ck["input_mode"] != "phys":
            raise ValueError("The ID ablation requires its original registration table")
    elif not (
        ck["manifest"] == sha(OUT / "manifest.json")
        and ck["registration_sha"] == sha(DEST / "census.json")
        and ck["stats"] == frozen()[0]
    ):
        raise ValueError("Evaluation requires the original manifest and registration")
    input_mode = ck.get("input_mode", "single")
    backbone = ck.get("backbone", "swin_base")
    with torch.random.fork_rng(devices=[]):
        enc = Encoder(
            False,
            input_mode=input_mode,
            backbone=backbone,
            arch=ck["arch"],
            entry_mode=ck["entry_mode"],
        )
    enc.load_state_dict(ck.pop("encoder"), strict=True)
    return enc.eval().requires_grad_(False).to(device), ck


class ScoreAdapter:
    ADAPTERS = ("stage79_v3",)

    def __init__(self, ckpt, adapter, ref_module, ev_module):
        assert adapter == "stage79_v3"
        self.enc, self.meta = load_encoder(ckpt)
        self.ref = ref_module
        self.ev = ev_module
        self._is_legacy_encode = False
        self.supports_multimodal = True
        self.reg = []

    @torch.no_grad()
    def encode(
        self,
        x_nchw,
        bands,
        dx,
        dy,
        qa_nchw=None,
        *,
        grid=None,
        layouts=None,
        metadata=None,
        capture=None,
    ):
        from .descriptors import bind, S2, S30, NAIP
        from .batch import scene

        if layouts is None:
            # Legacy named layouts only identify an instrument family.
            if all(isinstance(b, str) for b in bands):
                keys = tuple(bands)
                if keys == NAIP:
                    p, u = "NAIP", "dn"
                elif keys == ("VV", "VH"):
                    p, u = "S1_SAR", "gamma0"
                elif set(keys) <= set(S2):
                    p, u = "S2_MSI_FAMILY", "reflectance"
                else:
                    raise ValueError(keys)
                layouts = [
                    (p, keys, u, u, 30 if keys == S30 and dx == 30 else None)
                ] * len(x_nchw)
            else:
                if len(bands) == 4 and all(
                    getattr(t, "quantity", None) == "dn" for t in bands
                ):
                    layouts = [("NAIP", NAIP, "dn", "dn", None)] * len(x_nchw)
                elif tuple(getattr(t, "rx_pol", None) for t in bands) == ("V", "H"):
                    layouts = [
                        ("S1_SAR", ("VV", "VH"), "gamma0", "linear", None)
                    ] * len(x_nchw)
                else:
                    raise ValueError("Explicit channel layout required")
        x = x_nchw.float()
        q = torch.isfinite(x)
        if qa_nchw is not None:
            q = q & qa_nchw.bool()
        assert len(layouts) == len(x) and max(x.shape[-2:]) <= 224
        views = []
        metas = []
        for j, (platform, keys, unit, cal, native) in enumerate(layouts):
            if metadata is not None:
                meta = metadata[j]
            elif platform.startswith("S2"):
                meta = dict(
                    payload="S2_MSI",
                    band_indices=[S2.index(k) for k in keys],
                    window_days=0,
                )
            else:
                meta = dict(payload=platform, window_days=0)
            view = bind(
                x[j], q[j], platform, keys, unit, grid or (dx, dy), meta, cal, native
            ).view()
            if _is_exact_rgb([_wavelength_um(b) for b in view.bands]):
                raise ValueError("sealed RGB")
            views.append(view)
            metas.append(meta)
            if getattr(self, "audit", False):
                self.reg.append(
                    ([register(meta, i, b) for i, b in enumerate(view.bands)], 1)
                )
        b = scene(
            views,
            [v.q for v in views],
            metas,
            self.meta["stats"],
            next(self.enc.parameters()).device,
            identity=self.enc.input_mode == "id",
        )
        if capture is not None:
            capture.append(b)
        return self.enc(b, full=True)[0]


def batches(rows, size):
    for j in range(0, len(rows), size):
        yield rows[j : j + size]


def regression(y, p, w):
    w = w.double()
    w = w / w.sum()
    y = y.double()
    p = p.double()
    dy = y - w @ y
    dp = p - w @ p
    v = w @ dy.square()
    z = w @ dp.square()
    return {
        "mae": float(w @ (y - p).abs()),
        "within_mae": float(w @ (dy - dp).abs()),
        "zero_mae": float(w @ dy.abs()),
        "r": float((w @ (dy * dp)) / (v * z).sqrt()) if min(v, z) > 1e-15 else None,
        "r2": float(1 - w @ (y - p).square() / v) if v > 1e-15 else None,
        "within_r2": float(1 - w @ (dy - dp).square() / v) if v > 1e-15 else None,
    }


def summarize(rows):
    by = defaultdict(list)
    for s, x in rows:
        by[s].append(x)
    result = {"sites": len(by), "observations": len(rows)}
    for key in rows[0][1]:
        vals = [[r[key] for r in group if r[key] is not None] for group in by.values()]
        vals = [np.mean(x) for x in vals if x]
        result[key] = float(np.mean(vals)) if vals else None
    result["ratio"] = (
        result["within_mae"] / result["zero_mae"] if result["zero_mae"] else None
    )
    return result


@torch.no_grad()
def h1(d, net, stats, include_seen=True, limit=None):
    m = d.m
    directions = defaultdict(list)
    miss = {}
    for a, b, g in m["B"]:
        assert d.obs[a]["site_id"] in m["h1"] and d.obs[b]["calibration_ok"]
        if evaluate(d.obs[a], d.obs[b]):
            directions[a].append((b, g))
    if include_seen:
        for s in m["h1"]:
            for a, b, ok, g, _ in m["edges"].get(s, []):
                if (
                    ok
                    and evaluate(d.obs[a], d.obs[b])
                    and not protected(d.obs[a]["payload"], d.obs[b]["payload"])
                ):
                    if evaluate(d.obs[a], d.obs[b]):
                        directions[a].append((b, g))
    valid = []
    for a, targets in directions.items():
        if limit and len(valid) >= 8 * limit:
            break
        good = []
        for y, g in targets:
            try:
                d.get(a)
                d.get(y)
            except ValueError as e:
                if "empty support" not in str(e):
                    raise
                miss[a + "->" + y] = str(e)
                continue
            good.append((y, g))
        if good:
            valid.append((a, good))
    if limit:
        valid = valid[: 8 * limit]
    metrics = defaultdict(list)
    passed = set()
    records = []
    n = 0
    for rows in batches(valid, 8):
        b = bundle(d, rows, stats, None)
        t = b.cross
        if t is None:
            continue
        pred, _ = net.cross(b, *net.encoder(b))
        n += 1
        assert torch.isfinite(pred).all()
        for k, (a, y, j, u) in enumerate(t.labels):
            s = t.group == k
            name = d.obs[a]["payload"] + "->" + d.obs[y]["payload"]
            x, y0 = d.obs[a], d.obs[y]
            u = d.get(y).bands[j].quantity
            category = stratum(x, y0)
            dt = days(x, y0)
            name += "|" + category + "|" + lineage(x, y0) + "|" + u + "|" + str(j)
            records.append(
                dict(
                    site_id=x["site_id"],
                    src_id=a,
                    dst_id=y,
                    src_payload=x["payload"],
                    dst_payload=y0["payload"],
                    band=j,
                    quantity=u,
                    stratum=category,
                    dt_days=dt,
                    window_state=[o["_clock"]["state"] for o in (x, y0)],
                    lineage=lineage(x, y0),
                    cells=int(s.sum()),
                    area=float(t.weight[s].sum()),
                    **regression(t.y[s], pred[s], t.weight[s]),
                )
            )
            metrics[name].append(
                (
                    d.obs[a]["site_id"],
                    dict(
                        **regression(t.y[s], pred[s], t.weight[s]),
                        dt_days=days(d.obs[a], d.obs[y]),
                        area_m2=float(t.weight[s].sum()),
                        cells=int(s.sum()),
                    ),
                )
            )
            passed.add((a, y))
    totals = defaultdict(int)
    for a, y in passed:
        totals[d.obs[a]["payload"] + "->" + d.obs[y]["payload"]] += 1
    return {
        "batches": n,
        "by_observation": metrics,
        "effective": dict(totals),
        "records": records,
        "edge_count": len(passed),
        "missing": miss,
        "metrics": {k: summarize(v) for k, v in metrics.items()},
    }


def probe_rows(d, split):
    rows = []
    for s in d.m[split]:
        ids = d.m["by"][s]
        # Authorized probe pairs only: same anchor TIRS or an indexed quantitative SAR edge.
        pairs = [
            (a, b, g)
            for a, b, ok, g, _ in d.m["edges"].get(s, [])
            if ok
            and d.obs[a]["payload"] == "S2_MSI"
            and d.obs[b]["payload"] == "S1_SAR"
        ]
        if split == "fit" and s.startswith("anchor:"):
            pairs.extend(
                (a, b, 160)
                for a in ids
                for b in ids
                if a.startswith("anc_s2:")
                and b.startswith("anc_tirs:")
                and d.obs[b]["calibration_ok"]
            )
        elif split == "h1":
            pairs.extend(
                (a, b, g)
                for a, b, g in d.m["B"]
                if a in ids and d.obs[a]["payload"] == "S2_MSI"
            )
        for a in dict.fromkeys(r[0] for r in pairs):
            es = [
                (y, g) for x, y, g in pairs if x == a and evaluate(d.obs[a], d.obs[y])
            ]
            if es:
                rows.append((a, es))
    return rows


@torch.no_grad()
def features(d, enc, stats, split, limit=None):
    from dataclasses import replace

    rows = probe_rows(d, split)
    rows.sort(key=lambda r: -len({d.obs[y]["payload"] for y, g in r[1]}))
    if limit:
        rows = rows[: 8 * limit]
    out = defaultdict(list)
    for items in batches(rows, 8):
        b = bundle(d, items, stats, None, cross=False)
        feat = enc(b)[0][2]
        for i, (a, es) in enumerate(items):
            src = d.get(a)
            site = d.obs[a]["site_id"]
            for y, g in es:
                v = d.get(y)
                if v.unit == "gamma0":
                    assert [b.rx_pol for b in v.bands] == ["V", "H"]
                    v = replace(v, q=v.q.all(0).expand_as(v.q))
                src = replace(src, q=src.q.all(0).expand_as(src.q))
                cells = list(matched(src, v, src.q, g))
                if not cells:
                    continue
                c = cells[0][1]
                z = c.read(feat[i].T.reshape(-1, 14, 14)).cpu()
                raw = physical([v], [d.obs[y]], "cpu")
                # Only metadata: date, time support, geometry and instrument conditions.
                cond = torch.cat(
                    [
                        b.raw[2][i].cpu(),
                        raw[2][0],
                        b.raw[1][i].mean(0).cpu(),
                        raw[1][0].mean(0),
                    ]
                )
                if v.unit == "lst":
                    targets = {"temperature_K": cells[0][-1]}
                else:
                    vv, vh = [r[-1] for r in cells]
                    targets = {
                        "VV": vv,
                        "VH": vh,
                        "VV_VH_dB": 10
                        * torch.log10(vv.clamp_min(1e-10) / vh.clamp_min(1e-10)),
                    }
                for name, target in targets.items():
                    out[name].append(
                        (
                            site,
                            z,
                            cond.expand(len(z), -1),
                            target,
                            c.weight,
                            c.read(src.x, 0, True),
                            abs(days(d.obs[a], d.obs[y])),
                        )
                    )
    return out, len(rows)


RIDGE_ALPHAS = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)


def _fit_ridge(rows, col, alpha):
    x, y, w = [
        torch.cat([r[i] if i != 4 else r[i] / r[i].sum() for r in rows]).double()
        for i in (col, 3, 4)
    ]
    w = w / w.sum()
    mx = w @ x
    my = w @ y
    sx = (w @ (x - mx).square()).sqrt()
    sy = (w @ (y - my).square()).sqrt().clamp_min(1e-8)
    valid = sx > 1e-6

    def standard(v):
        return (v.double() - mx)[:, valid] / sx[valid]

    X = standard(x)
    A = X.T * w
    beta = torch.linalg.solve(
        A @ X + float(alpha) * torch.eye(X.size(1), dtype=X.dtype), A @ ((y - my) / sy)
    )
    return standard, beta, my, sy


def _site_mse(eval_rows, col, standard, beta, my, sy):
    by = defaultdict(list)
    for r in eval_rows:
        w = r[4].double()
        w = w / w.sum()
        pred = standard(r[col]) @ beta * sy + my
        by[r[0]].append(float(w @ (r[3].double() - pred).square()))
    return float(np.mean([np.mean(v) for v in by.values()]))


def linear(rows, test, col):
    # Deterministic site-grouped 4-fold CV strictly inside fit rows; no encoder updates.
    sites = sorted({r[0] for r in rows})
    k_folds = min(4, len(sites))
    if k_folds >= 2:
        folds = [
            {s for idx, s in enumerate(sites) if idx % k_folds == f}
            for f in range(k_folds)
        ]
        best_alpha = RIDGE_ALPHAS[0]
        best_err = float("inf")
        for alpha in RIDGE_ALPHAS:
            errs = []
            for val_sites in folds:
                tr = [r for r in rows if r[0] not in val_sites]
                va = [r for r in rows if r[0] in val_sites]
                if not tr or not va:
                    continue
                standard, beta, my, sy = _fit_ridge(tr, col, alpha)
                errs.append(_site_mse(va, col, standard, beta, my, sy))
            mean_err = float(np.mean(errs))
            if mean_err < best_err:
                best_err = mean_err
                best_alpha = alpha
    else:
        best_alpha = 1.0
    standard, beta, my, sy = _fit_ridge(rows, col, best_alpha)
    out = summarize(
        [
            (r[0], regression(r[3], standard(r[col]) @ beta * sy + my, r[4]))
            for r in test
        ]
    )
    out["alpha"] = float(best_alpha)
    return out


def centered(r, fit):
    w = r[4].double()
    w = w / w.sum()

    def center(x):
        return x.double() - w @ x.double()

    return (
        r[0],
        center(r[1]),
        center(r[2]),
        center(r[3]) if fit else r[3],
        r[4],
        center(r[5]),
        r[6],
    )


def probe(d, enc, stats, limit=None):
    assert not enc.training and not any(p.requires_grad for p in enc.parameters())
    fit, n = features(d, enc, stats, "fit", limit)
    test, m = features(d, enc, stats, "h1", limit)
    result = {}
    for k, v in fit.items():
        assert not {r[0] for r in v} & {r[0] for r in test[k]}
        splits = {"all": test[k]}
        if k == "temperature_K":
            splits.update(
                same_day=[r for r in test[k] if not r[6]],
                other_day=[r for r in test[k] if r[6]],
            )
        result[k] = {}
        for split, rows in splits.items():
            result[k][split] = {}
            if not rows:
                continue
            for col, name in [(1, "C2"), (2, "conditions"), (5, "bands")]:
                local = linear(
                    [centered(r, True) for r in v],
                    [centered(r, False) for r in rows],
                    col,
                )
                result[k][split][name] = {
                    "absolute": linear(v, rows, col),
                    "local": {
                        key: local[key]
                        for key in ("alpha", "within_mae", "zero_mae", "r", "within_r2")
                    },
                }
    return {"fit_sources": n, "test_sources": m, "metrics": result}


@torch.no_grad()
def temporal_delta(d, net, stats, limit=None):
    from itertools import combinations

    out = defaultdict(list)
    bank = {}
    for site in d.m["h1"]:
        groups = defaultdict(list)
        edges = {(a, b): g for a, b, ok, g, _ in d.m["edges"].get(site, []) if ok}
        for i in d.m["by"][site]:
            x = d.obs[i]
            if x["calibration_ok"] and evaluate(x, x):
                groups[x["payload"]].append(i)
        for key, ids in groups.items():
            ids.sort(key=lambda i: d.obs[i]["acq_date"])
            for a, y, z in combinations(ids, 3):
                if (
                    (a, y) not in edges
                    or (a, z) not in edges
                    or days(d.obs[a], d.obs[y]) <= 0
                    or days(d.obs[y], d.obs[z]) <= 0
                ):
                    continue
                try:
                    src, u, v = [d.get(i) for i in (a, y, z)]
                except ValueError:
                    continue
                if u.q.shape != v.q.shape or u.pitch != v.pitch or u.bands != v.bands:
                    continue
                mask = u.q & v.q
                views = {a: src, y: replace(u, q=mask), z: replace(v, q=mask)}
                from types import SimpleNamespace

                g = max(edges[a, y], edges[a, z])
                b = bundle(
                    SimpleNamespace(
                        get=views.get, obs=d.obs, use_ids=getattr(d, "use_ids", False)
                    ),
                    [(a, [(y, g), (z, g)])],
                    stats,
                    None,
                    cross_latent=True,
                )
                t = b.cross
                if t is None:
                    continue
                levels, p = net.encoder(b)
                shuffled = [
                    f[
                        :,
                        torch.randperm(
                            f.size(1), generator=torch.Generator().manual_seed(73)
                        ),
                    ]
                    for f in levels
                ]
                support = (
                    key,
                    src.pitch,
                    src.n,
                    src.band_native_m,
                    g,
                    src.q.any(0).numpy().tobytes(),
                )
                tag_name = "within_scene_shuffle"
                if support in bank and bank[support][0] != site:
                    shuffled = [f.to(levels[0].device) for f in bank[support][1]]
                    tag_name = "cross_site_shuffle"
                bank[support] = (site, [f.cpu() for f in levels])
                if b.latent is not None:
                    for label, h in (("real", levels), (tag_name, shuffled)):
                        out[key + "_latent_" + label].append(
                            (site, dict(cross_f=float(net.latent(b, h, p, None, 1))))
                        )
                predictions = [net.cross(b, f, p)[0] for f in (levels, shuffled)]
                original = t.raw
                swap = original[2].clone()
                for k, (_, target, _, _) in enumerate(t.labels):
                    j0 = next(j for j, row in enumerate(t.labels) if row[1] != target)
                    swap[k, [0, 1, 6, 7]] = original[2][j0, [0, 1, 6, 7]]
                t.raw = (*original[:2], swap, original[3])
                predictions.append(net.cross(b, levels, p)[0])
                t.raw = original
                for j in range(len(u.bands)):
                    ix = [k for k, row in enumerate(t.labels) if row[2] == j]
                    if len(ix) != 2:
                        continue
                    l, r = [t.group == k for k in ix]
                    if l.sum() < 2:
                        continue
                    assert torch.equal(t.weight[l], t.weight[r])
                    assert torch.equal(t.cell_ids[l], t.cell_ids[r])
                    for tag, pred in zip(("real", tag_name, "date_swap"), predictions):
                        out[key + "_" + tag].append(
                            (
                                site,
                                regression(
                                    t.y[r] - t.y[l], pred[r] - pred[l], t.weight[l]
                                ),
                            )
                        )
                if key + "_real" in out and out[key + "_real"][-1][0] == site:
                    break
        if limit and sum(map(len, out.values())) >= limit * 2:
            break
    return {
        k: (
            summarize(v)
            if "_latent_" not in k
            else dict(
                sites=len(v), cross_f=float(np.mean([z["cross_f"] for _, z in v]))
            )
        )
        for k, v in out.items()
    }


def extract_scorecard(
    encode, images, bands, dx, dy, batch_size=32, qa=None, layouts=None
):
    # The official extractor resizes the full field of view to 224 pixels.
    # Pass BOTH the original pitch and the resulting sampling interval.
    from eo_scorecard.readout import extract_pyramid_native

    grid = (float(dx) * images.shape[-1] / 224, float(dy) * images.shape[-2] / 224)

    offset = 0

    def encode_grid(x, layout, sx, sy, mask):
        nonlocal offset
        if layouts is not None:
            group = layouts[offset : offset + len(x)]
            offset += len(x)
            return encode(x, layout, sx, sy, mask, grid=grid, layouts=group)
        return encode(x, layout, sx, sy, mask, grid=grid)

    return extract_pyramid_native(
        encode_grid, images, bands, dx, dy, batch_size=batch_size, qa=qa
    )


def validation_only(ck, probe):
    # Same frozen dataset readers and multi-scale readout as the full Scorecard.
    # Do not extract test features or compute test metrics while selecting an entry.
    import eval_eo_scorecard as card
    from .data import save
    from .runtime import PROBE_SEEDS, REFERENCE_VAL

    adapter = ScoreAdapter(ck, "stage79_v3", None, None)
    adapter.audit = True
    if adapter.meta["step"] < 0 or any(
        p.requires_grad for p in adapter.enc.parameters()
    ):
        raise ValueError("Expected frozen v16 encoder")
    from .descriptors import layout_counts, audit_processing
    from .data import read

    training = read(DEST / "census.json")["processing"]
    report = {
        "entry_mode": adapter.meta["entry_mode"],
        "version": 16,
        "name": ck.parent.name,
        "adapter": "stage79_v3",
        "sha256": sha(ck),
        "seeds": PROBE_SEEDS,
        "split": "val",
        "epochs": 40,
        "tasks": {},
    }
    for task in REFERENCE_VAL:
        adapter.task = task
        adapter.reg.clear()
        requested = ("train", "val")
        if task == "sen1floods11_s1":
            ds = card.load_sen1floods11_s1(splits=requested)
        elif task == "chesapeake_naip":
            ds = card.load_chesapeake_naip(splits=requested)
        else:
            ds = card.load_pangaea_official(task, None, splits=requested)
        if ds["status"] != "READY":
            raise FileNotFoundError(str(ds))
        splits = ds["splits"]
        assert tuple(splits) == requested
        tr, va = splits["train"], splits["val"]
        feats = [
            extract_scorecard(
                adapter.encode,
                part.pop("x"),
                ds["bands"],
                ds["dx"],
                ds["dy"],
                qa=part.pop("qa", None),
                layouts=part["layouts"],
            )
            for part in (tr, va)
        ]
        result = probe(
            feats[0],
            tr["mask"],
            feats[1],
            va["mask"],
            None,
            None,
            va["units"],
            [],
            num_classes=ds["num_classes"],
            ignore_index=ds["ignore_index"],
            metric_kind=ds["metric_kind"],
            seeds=PROBE_SEEDS,
            epochs=40,
        )
        from collections import Counter

        ids = adapter.reg[0][0]
        if not all(i == ids for i, n in adapter.reg):
            # Multiple product families (e.g. mixed L30/S30) have distinct registrations.
            ids = list(dict.fromkeys(t for group, _ in adapter.reg for t in group))
        count = sum(n for i, n in adapter.reg)
        counts = Counter(k for _, k in ids)
        closed = counts["unique"] == len(ids)
        reg = dict(
            channels=dict(counts),
            samples=count,
            rates={
                k: counts[k] / len(ids)
                for k in ("unique", "unknown", "missing", "conflict")
            },
            sample_counts={
                k: count if counts[k] else 0
                for k in ("unique", "unknown", "missing", "conflict")
            },
            merged=len(ids) - len(set(i for i, k in ids)),
            mixed=len(counts) > 1,
            merged_rate=1 - len(set(i for i, k in ids)) / len(ids),
            sample_rates={
                k: float(counts[k] > 0)
                for k in ("unique", "unknown", "conflict", "missing")
            },
        )
        report["tasks"][task] = {
            "status": "OK",
            "registration": reg,
            "processing": {
                name: audit_processing(layout_counts(part["layouts"]), training)
                for name, part in splits.items()
            },
            "platforms": {
                name: dict(Counter(item[0] for item in part["layouts"]))
                for name, part in splits.items()
            },
            "closed_scores": result["val_scores"] if closed else None,
            **result,
        }
        save(validation_path(ck, adapter.meta["step"]), report)
        print(task, result["val_mean"], flush=True)
        del ds, splits, feats, tr, va


def validation_path(ck, step):
    return ck.parent / (
        "scorecard.json" if step == 0 else f"{ck.stem}_val_scorecard.json"
    )


@torch.no_grad()
def train_diag(ck):
    from .health import contrasts, diagnose, panel
    from .data import Inputs, save

    enc, meta = load_encoder(ck)
    d = Inputs()
    d.use_ids = enc.input_mode == "id"
    stats, bad = frozen()
    result = dict(
        step=meta["step"],
        arch=enc.arch,
        health={},
        contrasts=contrasts(enc, d, stats, bad),
    )
    for k in ("S2_MSI", "S1_SAR", "L8_TIRS"):
        b = panel(d, stats, bad, k)
        result["health"][k] = dict(**diagnose(enc, b, True), ids=b.ids)
        if k == "S1_SAR":
            w = enc.entry.kernels(enc.entry.operator(b.raw)).flatten(2)
            result["vv_vh_cos"] = F.cosine_similarity(w[:, 0], w[:, 1]).tolist()
    save(ck.parent / f"{ck.stem}_train_diag.json", result)

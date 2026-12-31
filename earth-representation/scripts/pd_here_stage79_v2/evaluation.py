"""Held-out physical errors, geographic frozen linear probes and Scorecard ABI."""

from collections import defaultdict
from pathlib import Path
import math
import numpy as np
import torch
from torch.nn import functional as F
from pd_here_stage68.data import View
from pd_here_vnext.data import pack
from pd_here_stage72.batch import _is_exact_rgb, _wavelength_um
from .batch import bundle, frozen, physical
from .data import lookup, root_lookup, robust, matched, OUT, sha, transform
from .model import Encoder, means, cross_loss
from .split_rules import protected


def export_encoder(enc, path, stats, step=0):
    tmp = path.with_suffix(".tmp")
    torch.save(
        dict(
            format="pd_here_stage79_v2",
            version=3,
            input_mode=getattr(enc, "input_mode", "dual"),
            backbone=getattr(enc, "backbone", "swin_base"),
            step=step,
            stats=stats,
            manifest=sha(OUT / "manifest.json"),
            stats_sha=sha(OUT / "stats.json"),
            encoder=enc.state_dict(),
        ),
        tmp,
    )
    tmp.replace(path)


def load_encoder(path, device="cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    assert ck["format"] == "pd_here_stage79_v2" and ck["version"] in (2, 3)
    assert (
        ck["manifest"] == sha(OUT / "manifest.json")
        and ck["stats_sha"] == sha(OUT / "stats.json")
        and ck["stats"] == frozen()[0]
    )
    input_mode = ck.get("input_mode", "single")
    backbone = ck.get("backbone", "swin_base")
    with torch.random.fork_rng(devices=[]):
        enc = Encoder(False, input_mode=input_mode, backbone=backbone)
    enc.load_state_dict(ck.pop("encoder"), strict=True)
    return enc.eval().requires_grad_(False).to(device), ck


class ScoreAdapter:
    ADAPTERS = ("stage79_v2",)

    def __init__(self, ckpt, adapter, ref_module, ev_module):
        assert adapter == "stage79_v2"
        self.enc, self.meta = load_encoder(ckpt)
        self.ref = ref_module
        self.ev = ev_module
        self._is_legacy_encode = False
        self.supports_multimodal = True
        self.spec = ev_module.ea.bench.sen12_specs()

    @torch.no_grad()
    def encode(self, x_nchw, bands, dx, dy, qa_nchw=None):
        from types import SimpleNamespace

        bands = self.ref._wrap_optical(
            tuple(
                self.spec[self.ev.ea.bench.BANDS.index(b)] if isinstance(b, str) else b
                for b in bands
            )
        )
        assert not _is_exact_rgb([_wavelength_um(b) for b in bands])
        x = x_nchw.cuda().float()
        q = torch.isfinite(x)
        if qa_nchw is not None:
            q &= qa_nchw.cuda().bool()
        assert len(bands) == x.size(1)
        pad = (0, 224 - x.size(-1), 0, 224 - x.size(-2))
        assert min(pad) >= 0
        x = F.pad(x.masked_fill(~q, 0), pad)
        q = F.pad(q, pad)
        stats = self.meta["stats"]
        scale = []
        lin_scale = []
        for ix in range(len(x)):
            if bands[0].quantity == "dn":
                v = x[ix][q[ix]].cpu().numpy()
                c, s = robust(v) if len(v) else (0.0, 1.0)
                s = max(s, 1.0)
                scale.append([[c, s, 1.0, 1.0]] * len(bands))
                lin_scale.append([[c, s]] * len(bands))
            else:
                scale.append([lookup(stats, b) for b in bands])
                lin_scale.append([root_lookup(stats, b) for b in bands])
        v = View(
            x[0], q[0], bands, (float(dx), float(dy)), max(float(dx), float(dy)), None
        )
        raw = physical([v] * len(x), [{}] * len(x), x.device)
        b = SimpleNamespace(
            x=pack(x),
            qa=pack(q),
            scale=torch.tensor(scale, dtype=torch.float32, device=x.device),
            lin_scale=torch.tensor(lin_scale, dtype=torch.float32, device=x.device),
            raw=raw,
        )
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
    return dict(
        mae=float(w @ (y - p).abs()),
        within_mae=float(w @ (dy - dp).abs()),
        zero_mae=float(w @ dy.abs()),
        r=float((w @ (dy * dp)) / (v * z).sqrt()) if min(v, z) > 1e-15 else None,
        r2=float(1 - w @ (y - p).square() / v) if v > 1e-15 else None,
        within_r2=float(1 - w @ (dy - dp).square() / v) if v > 1e-15 else None,
    )


def summarize(rows):
    by = defaultdict(list)
    for s, x in rows:
        by[s].append(x)
    result = {"sites": len(by), "observations": len(rows)}
    for key in rows[0][1]:
        vals = [[r[key] for r in group if r[key] is not None] for group in by.values()]
        vals = [np.mean(x) for x in vals if x]
        result[key] = float(np.mean(vals)) if vals else None
    return result


@torch.no_grad()
def h1(d, net, stats, include_seen=False):
    m = d.m
    directions = defaultdict(list)
    miss = {}
    for a, b, g in m["B"]:
        assert d.obs[a]["site_id"] in m["h1"] and d.obs[b]["calibration_ok"]
        directions[a].append((b, g))
    if include_seen:
        for s in m["h1"]:
            for a, b, ok, g, _ in m["edges"].get(s, []):
                if ok and not protected(d.obs[a]["payload"], d.obs[b]["payload"]):
                    directions[a].append((b, g))
    valid = []
    for a, targets in directions.items():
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
    metrics = defaultdict(list)
    passed = set()
    n = 0
    for rows in batches(valid, 8):
        b = bundle(d, rows, stats, None)
        t = b.cross
        if t is None:
            continue
        bg, loc = net.cross(b, *net.encoder(b))
        n += 1
        assert torch.isfinite(bg).all() and torch.isfinite(loc).all()
        for k, (a, y, j, u) in enumerate(t.labels):
            s = t.group == k
            name = d.obs[a]["payload"] + "->" + d.obs[y]["payload"]
            metrics[name].append(
                (d.obs[a]["site_id"], regression(t.y[s], bg[k] + loc[s], t.weight[s]))
            )
            passed.add((a, y))
    totals = defaultdict(int)
    for a, y in passed:
        totals[d.obs[a]["payload"] + "->" + d.obs[y]["payload"]] += 1
    return dict(
        batches=n,
        effective=dict(totals),
        missing=miss,
        metrics={k: summarize(v) for k, v in metrics.items()},
    )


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
        if pairs:
            a = pairs[0][0]
            rows.append((a, [(y, g) for x, y, g in pairs if x == a]))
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
                        (site, z, cond.expand(len(z), -1), target, c.weight)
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
            set(s for idx, s in enumerate(sites) if idx % k_folds == f)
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


def probe(d, enc, stats, limit=None):
    assert not enc.training and not any(p.requires_grad for p in enc.parameters())
    fit, n = features(d, enc, stats, "fit", limit)
    test, m = features(d, enc, stats, "h1", limit)
    assert set(fit) == set(test) == {"temperature_K", "VV", "VH", "VV_VH_dB"}
    return dict(
        fit_sources=n,
        test_sources=m,
        metrics={
            k: dict(
                fit_sites=len(set(x[0] for x in v)),
                C2=linear(v, test[k], 1),
                conditions=linear(v, test[k], 2),
            )
            for k, v in fit.items()
        },
    )

"""QA-only valid tokens, equal weighting of scenes for both cosine metrics."""

import torch
from pd_here_stage73.diagnostics import erank
from torch.nn import functional as F

from .batch import bundle


def panel(d, stats, bad, payload):
    sites = set()
    ids = []
    for s in d.m["train"]:
        for i in d.m["by"][s]:
            if i in bad or d.obs[i]["payload"] != payload:
                continue
            if payload == "S2_MSI" and not i.startswith("anc_s2:"):
                continue
            if s not in sites:
                sites.add(s)
                ids.append(i)
        if len(ids) == 16:
            break
    assert len(ids) == 16
    return bundle(d, [(i, []) for i in ids], stats, None, cross=False)


def metrics(x, ok):
    z = x[ok]
    n = ok.sum(1).double()
    assert (n >= 2).all()
    unit = F.normalize(x, dim=-1) * ok[..., None]
    sums = unit.double().sum(1)
    within = (sums.square().sum(1) - unit.double().square().sum((1, 2))) / (n * (n - 1))
    avg = F.normalize((x.double() * ok[..., None]).sum(1), dim=1)
    sim = avg @ avg.T
    return {
        "rank": erank(z),
        "cos": float((sim.sum() - sim.trace()) / (len(x) * (len(x) - 1))),
        "within": float(within.mean()),
    }


@torch.no_grad()
def diagnose(enc, b, full=False):
    was = enc.training
    enc.eval()
    try:
        tok, _ = enc.tokens(b, True)
        levels = enc.backbone_forward(tok)
        ok = b.qa.any((2, 3))
        result = {}
        if full:
            x = tok.flatten(1, 2)
            avg = (x * ok[..., None]).sum(1) / ok.sum(1, True)
            rms = x[ok].square().mean().sqrt()
            result.update(
                r_sp=float((x - avg[:, None])[ok].square().mean().sqrt() / rms),
                r_const=float(x[ok].mean(0).square().mean().sqrt() / rms),
                **{"tok_" + k: v for k, v in metrics(x, ok).items()},
            )
        for lv, f in enumerate(levels):
            if lv < 2 and not full:
                continue
            mask = F.max_pool2d(ok.float().view(-1, 1, 56, 56), 2**lv).flatten(1).bool()
            result.update({f"C{lv}_" + k: v for k, v in metrics(f, mask).items()})
        return result
    finally:
        enc.train(was)


def criteria(p, z):
    if p == "S2_MSI":
        return (
            z["r_sp"] >= 0.15
            and z["r_const"] <= 0.85
            and z["tok_within"] < 0.95
            and z["C2_rank"] >= 25
            and z["C3_rank"] >= 15
            and z["C2_cos"] <= 0.90
            and z["C3_cos"] <= 0.95
        )
    if p == "S1_SAR":
        return z["C2_rank"] >= 20 and z["C3_rank"] >= 15 and z["C2_cos"] <= 0.92
    return z["C2_rank"] >= 10 and z["C3_rank"] >= 8


@torch.no_grad()
def sensitivity(enc, b, lo, hi):
    from copy import copy

    def run(x):
        a = copy(b)
        a.x = x
        h, _ = enc.tokens(a, True)
        f = enc.backbone_forward(h)[2]
        return h.flatten(1, 2), f

    mask = b.qa.any((2, 3))
    masks = (mask, F.max_pool2d(mask.view(-1, 1, 56, 56).float(), 4).flatten(1).bool())

    def compare(a, c):
        out = {}
        for name, x, y, q in zip(("tok", "C2"), a, c, masks):
            out[name + "_rms_diff"] = float((x[q] - y[q]).square().mean().sqrt())
            out[name + "_cos_distance"] = float(
                1 - F.cosine_similarity(x[q], y[q]).mean()
            )
        return out

    out = {
        "uniform": compare(run(torch.full_like(b.x, lo)), run(torch.full_like(b.x, hi)))
    }
    if lo < 1:
        out["zero_raw"] = compare(run(b.x), run(torch.zeros_like(b.x)))
    return out


def linear_contrast(rows):
    """Fit on 16 sites, test on 16 others. Bootstrap held-out SITES, not cells."""
    if len(rows) != 32 or any(len(x) < 2 for x, _ in rows):
        raise ValueError("Insufficient valid contrast cells at some sites")
    x, y = (torch.cat(t).double() for t in zip(*rows[:16]))
    mx, my = x.mean(0), y.mean(0)
    sx = x.std(0).clamp_min(1e-8)
    x = (x - mx) / sx
    gram = x.T @ x
    gram.diagonal().add_(1e-3 * len(x))
    w = torch.linalg.solve(gram, x.T @ (y - my))
    records = []
    for f, label in rows[16:]:
        label = label.double()
        pred = ((f.double() - mx) / sx) @ w + my
        # Site sufficient statistics retain between-site variation in pooled R².
        records.append(
            torch.stack(
                (
                    (label - pred).square().sum(0),
                    label.sum(0),
                    label.square().sum(0),
                    torch.full_like(my, len(label)),
                )
            )
        )
    data = torch.stack(records)

    def score(s):
        err, sy, ss, n = s.unbind(-2)
        den = ss - sy.square() / n
        if (den <= 1e-12).any():
            raise ValueError("No contrast variance in evaluation")
        return 1 - err / den

    r2 = score(data.sum(0))
    idx = torch.randint(16, (2000, 16), generator=torch.Generator().manual_seed(79))
    lower = score(data[idx].sum(1)).quantile(0.025, dim=0)
    if not (torch.isfinite(r2).all() and torch.isfinite(lower).all()):
        raise ValueError("Nonfinite spectral diagnostic")
    return {
        key: {"r2": float(s), "lower95": float(lo)}
        for key, s, lo in zip(("nir_red", "nir_swir2"), r2, lower)
    }


@torch.no_grad()
def contrasts(enc, d, stats, bad, device="cuda"):
    """The wavelength selections are held-out diagnostic labels only, never model inputs."""
    from .physics import UNITS

    sites = {}
    for s in d.m["train"]:
        for i in d.m["by"][s]:
            if (
                i.startswith("anc_s2:")
                and i not in bad
                and d.obs[i]["payload"] == "S2_MSI"
            ):
                sites[s] = i
                break
        if len(sites) == 32:
            break
    if len(sites) != 32:
        raise ValueError("Need 32 separate S2 anchor sites for Gate 0")
    levels = {k: [] for k in ["entry", "C0", "C1", "C2"]}
    cosines = []
    for start in range(0, 32, 4):
        ids = list(sites.values())[start : start + 4]
        b = bundle(d, [(i, []) for i in ids], stats, None, cross=False, device=device)
        tok, desc = enc.tokens(b, True)
        features = [tok.flatten(1, 2), *enc.backbone_forward(tok)[:3]]
        for j, i in enumerate(ids):
            v = d.get(i)
            centers = [band.physics.center for band in v.bands]
            um = torch.tensor([a.summary[0] * UNITS[a.unit] for a in centers])
            dist = (um[None] - torch.tensor([0.842, 0.665, 2.19])[:, None]).abs()
            if (dist.min(1).values > torch.tensor([0.02, 0.02, 0.045])).any():
                raise ValueError(f"Missing registered diagnostic bands on {i}")
            n, r, s = dist.argmin(1).tolist()
            if len({n, r, s}) < 3:
                raise ValueError("Ambiguous contrast target")
            h = F.normalize(desc[j, : len(centers)], dim=-1)
            gram = h @ h.T
            cosines.append(float((gram.sum() - gram.trace()) / (len(h) * (len(h) - 1))))
            valid = b.qa[j, :, [n, r, s]].all(1)
            label = b.x[j, :, n, None, :] - b.x[j, :, [r, s], :]
            signal = (
                label.masked_fill(~valid[:, None], 0).mean(-1).T.reshape(1, 2, 56, 56)
            )
            coverage = valid.float().mean(-1).reshape(1, 1, 56, 56)
            for name, f, k in zip(levels, features, (1, 1, 2, 4)):
                fraction = F.avg_pool2d(coverage, k).flatten()
                keep = fraction >= 0.80
                y = (
                    F.avg_pool2d(signal, k).reshape(2, -1).T[keep]
                    / fraction[keep, None]
                )
                levels[name].append((f[j, keep].float().cpu(), y.cpu()))
    scores = {k: linear_contrast(rows) for k, rows in levels.items()}
    ok = max(cosines) < 0.99 and all(
        z["lower95"] > 0 for row in scores.values() for z in row.values()
    )
    return {
        "sites": sites,
        "max_scene_mean_cos": max(cosines),
        "scores": scores,
        "ok": ok,
    }

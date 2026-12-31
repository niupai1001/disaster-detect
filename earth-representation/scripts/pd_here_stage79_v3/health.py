"""QA-only valid tokens, equal weighting of scenes for both cosine metrics."""

import math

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
    import hashlib

    b = bundle(d, [(i, []) for i in ids], stats, None, cross=False)
    b.panel_hash = hashlib.sha256(repr(ids).encode()).hexdigest()
    b.area = [float(d.get(i).q.any(0).sum()) * d.get(i).pitch ** 2 for i in ids]
    return b


def metrics(x, ok):
    z = x[ok]
    n = ok.sum(1).double()
    assert (n >= 2).all()
    unit = F.normalize(x, dim=-1) * ok[..., None]
    sums = unit.double().sum(1)
    within = (sums.square().sum(1) - unit.double().square().sum((1, 2))) / (n * (n - 1))
    avg = F.normalize((x.double() * ok[..., None]).sum(1), dim=1)
    sim = avg @ avg.T
    center = (x * ok[..., None]).sum(1) / n[:, None]

    def rank(a):
        return erank(a) if (a.double().var(0, unbiased=False).sum() > 1e-15) else 0.0

    return {
        "rank": rank(z),
        "within_rank": rank((x - center[:, None])[ok]),
        "between_rank": rank(center),
        "cos": float((sim.sum() - sim.trace()) / (len(x) * (len(x) - 1))),
        "within": float(within.mean()),
    }


@torch.no_grad()
def diagnose(enc, b, full=False):
    was = enc.training
    enc.eval()
    try:
        tok, desc = enc.tokens(b, True)
        levels = enc.backbone_forward(tok, enc.condition(b, desc, True))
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
        h, desc = enc.tokens(a, True)
        f = enc.backbone_forward(h, enc.condition(a, desc, True))[2]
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

    def predict(train, val, alpha):
        a, b = (torch.cat(t).double() for t in zip(*train))
        mu = a.mean(0)
        sd = a.std(0).clamp_min(1e-8)
        a = (a - mu) / sd
        g = a.T @ a
        g.diagonal().add_(alpha * len(a))
        w = torch.linalg.solve(g, a.T @ (b - b.mean(0)))
        return [((f.double() - mu) / sd) @ w + b.mean(0) for f, _ in val]

    from .evaluation import RIDGE_ALPHAS

    def cv(alpha, data=rows):
        errs = []
        for k in range(4):
            val = data[k:16:4]
            tr = [r for j, r in enumerate(data[:16]) if j % 4 != k]
            errs.extend(
                float((a - y).square().mean())
                for a, (_, y) in zip(predict(tr, val, alpha), val)
            )
        return sum(errs)

    best = min(RIDGE_ALPHAS, key=cv)

    centered = [
        (f.double() - f.double().mean(0), y.double() - y.double().mean(0))
        for f, y in rows
    ]
    within_best = min(RIDGE_ALPHAS, key=lambda a: cv(a, centered))

    def extra(alpha, j, within_alpha):
        local = predict(centered[:16], centered[16:], within_alpha)
        pooled_errors = []
        residual = []
        total = []
        raw = []
        labels = []
        for pred, (_, label) in zip(predict(rows[:16], rows[16:], alpha), rows[16:]):
            y = label[:, j].double()
            p = pred[:, j]
            raw.append((y - p).square().sum())
            labels.append(y)
            pooled_errors.append(
                float(((y - y.mean()) - (p - p.mean())).square().sum())
            )
            residual.append(
                float((y - y.mean() - local[len(residual)][:, j]).square().sum())
            )
            total.append(float((y - y.mean()).square().sum()))
        per = [1 - e / a if a > 1e-12 else None for e, a in zip(residual, total)]
        valid = [v for v in per if v is not None]
        y = torch.cat(labels)
        return dict(
            alpha=alpha,
            within_alpha=within_alpha,
            pooled_within=1 - sum(pooled_errors) / sum(total)
            if sum(total) > 1e-12
            else None,
            pooled=float(1 - sum(raw) / (y - y.mean()).square().sum()),
            within=1 - sum(residual) / sum(total) if sum(total) > 1e-12 else None,
            sites=per,
            site_mean=sum(valid) / len(valid) if valid else None,
            null_reason="zero variance",
        )

    return {
        key: {
            "r2": float(s),
            "lower95": float(lo),
            "fixed": extra(0.001, j, 0.001),
            "cv": extra(best, j, within_best),
        }
        for j, (key, s, lo) in enumerate(zip(("nir_red", "nir_swir2"), r2, lower))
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
        features = [
            tok.flatten(1, 2),
            *enc.backbone_forward(tok, enc.condition(b, desc, True))[:3],
        ]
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


@torch.no_grad()
def audit(enc, b, d, stats, name):
    from copy import copy
    from dataclasses import replace
    from datetime import date, timedelta
    from .batch import scene
    from .data import transform
    from .physics import fields

    v = d.get(b.ids[0])
    meta = d.original[b.ids[0]]

    def build(view, meta=meta):
        return scene([view], [view.q], [meta], stats, "cuda", identity=d.use_ids)

    def run(one):
        h, desc = enc.tokens(one, True)
        return [
            enc.entry.operator.coordinates(one.raw),
            desc,
            enc.entry.kernels(desc),
            h,
            *enc.backbone_forward(h, enc.condition(one, desc, True)),
        ]

    def stats_diff(a, b):
        x = a.float().flatten()
        y = b.float().flatten()
        return dict(
            cos=float(F.cosine_similarity(x, y, dim=0)),
            rms=float((x - y).square().mean().sqrt()),
            ratio=float(y.norm() / x.norm()),
            max=float((x - y).abs().max()),
        )

    names = ["u", "d", "W", "tok", "C0", "C1", "C2", "C3"]

    def compare(a, b):
        return {k: stats_diff(x, y) for k, x, y in zip(names, a, b)}

    one = build(v)
    base = run(one)
    result = dict(
        panel=b.panel_hash,
        area=b.area,
        counts=[
            F.max_pool2d(b.qa.any((2, 3)).view(-1, 1, 56, 56).float(), 2**i)
            .sum((1, 2, 3))
            .tolist()
            for i in range(4)
        ],
    )
    if name == "S2_MSI":
        day = date.fromisoformat(v.date[:10])
        result["dates"] = {}
        for delta in (2, 30, 366, None):
            stamp = (day + timedelta(days=delta)).isoformat() if delta else None
            other = build(
                replace(v, date=stamp), dict(meta, acq_date=stamp, parent_product="")
            )
            out = run(other)
            result["dates"][str(delta)] = dict(
                max=max(float((x - y).abs().max()) for x, y in zip(base, out)),
                condition=float((fields(one.raw)[3] - fields(other.raw)[3]).norm()),
            )
        result["grid"] = {
            str(p): compare(base, run(build(replace(v, pitch=p))))
            for p in [10, 20, 5120 / 224]
        }
        result["support"] = compare(
            base, run(build(v, dict(meta, temporal_samples=((1, 1.0),))))
        )
    q = one.qa
    ok = q.any(-1, True)
    x = transform(
        one.x.masked_fill(~q, 0), *one.scale[:, None, :, :, None].unbind(3)
    ).masked_fill(~q, 0)
    w = base[2]

    def proj(z, k):
        return torch.einsum("npbs,nbks->npk", z.float(), k) / ok.sum(2).clamp_min(1)

    parts = [proj(x, w[..., :16]), proj(~q & ok, w[..., 16:32]), proj(ok, w[..., 32:])]
    energy = sum(parts).square().mean()
    result["components"] = dict(
        rms=[float(a.square().mean().sqrt()) for a in parts],
        gram=[[float((a * c).mean() / energy) for c in parts] for a in parts],
        columns=[
            float(k.square().mean().sqrt())
            for k in (w[..., :16], w[..., 16:32], w[..., 32:])
        ],
        no_bias=stats_diff(sum(parts), sum(parts[:2])),
        min_energy=float(one.raw[0].square().sum(-1).min()),
    )
    if name != "S1_SAR":
        ref = copy(one)
        ref.x = one.scale[:, None, :, 0, None].expand_as(one.x)
        alt = copy(ref)
        alt.qa = ref.qa.clone()
        i, j = (q.sum(-1) > 1)[0].nonzero()[0]
        k = q[0, i, j].nonzero()[0]
        alt.qa[0, i, j, k] = False
        a = run(alt)
        result["missing"] = float((run(ref)[3] - a[3]).abs().max())
        alt.x = ref.x.masked_fill(~alt.qa, float("nan"))
        assert all(torch.equal(x, y) for x, y in zip(a, run(alt)))
        result["same_side"] = {}
        for lo, hi in (
            [(0.15, 0.30), (0.01, 0.03)]
            if name == "S2_MSI"
            else [(285.0, 295.0), (305.0, 315.0)]
        ):

            def uniform(x):
                a = copy(one)
                a.x = torch.full_like(one.x, x)
                return run(a)

            low = uniform(lo)
            result["same_side"][str(lo)] = dict(
                noise=compare(low, uniform(lo)), signal=compare(low, uniform(hi))
            )
    index = int(q[0].sum((1, 2)).argmax())
    mask = q[0, index]
    x0 = one.x[0, index].double()
    d0 = base[1][0].double()
    w0 = w[0].double()

    def fn(delta):
        z = transform(
            x0 + delta[:, None], *one.scale[0].double().T.unsqueeze(-1)
        ).masked_fill(~mask, 0)
        valid = mask.any(-1, True)
        xv = torch.cat([z, ~mask & valid, valid], -1)
        return _patch_entry_fp64(enc.entry, xv, valid, d0, w0)

    delta = torch.zeros(len(mask), dtype=torch.double, device=x0.device)
    jac = torch.autograd.functional.jacobian(fn, delta)
    eps = 1e-6
    fd = torch.stack(
        [
            (fn(dx) - fn(-dx)) / (2 * eps)
            for dx in torch.eye(len(mask), device=x0.device, dtype=torch.double) * eps
        ],
        1,
    )
    sv = torch.linalg.svdvals(jac)
    assert torch.allclose(jac, fd, rtol=2e-5, atol=2e-5)
    prob = sv.square() / sv.square().sum()
    result["jacobian"] = dict(
        verified=True,
        singular=sv.tolist(),
        unit=v.unit,
        active=int(mask.any(-1).sum()),
        rank=float((-torch.special.xlogy(prob, prob)).sum().exp()),
        error=float((jac - fd).abs().max()),
    )
    return result


def _patch_entry_fp64(entry, xv, valid, d0, w0):
    valid_1d = valid.squeeze(-1)
    if entry.entry_mode == "xband":
        mask_f = valid_1d.double().unsqueeze(-1)
        h = torch.einsum("bs,bks->bk", xv, w0) * mask_f
        u = F.normalize(d0, dim=-1)
        dist_sq = (2.0 - 2.0 * (u @ u.mT)).clamp_min(0.0)
        phys_bias = -0.5 * F.softplus(entry.dist_log_scale.double()) * dist_sq

        def soft_rms(t, mod):
            return (
                t
                * torch.rsqrt(t.square().mean(dim=-1, keepdim=True) + mod.floor)
                * mod.weight.double()
            )

        hn = soft_rms(h, entry.attn_norm)
        nb = len(valid_1d)
        dh = entry.d_band // entry.heads
        qq, kk, vv = (
            F.linear(hn, entry.qkv.weight.double())
            .view(nb, 3, entry.heads, dh)
            .permute(1, 2, 0, 3)
            .unbind(0)
        )
        scores = torch.matmul(qq, kk.mT) * (dh ** -0.5) + phys_bias.unsqueeze(0)
        has_any = valid_1d.any()
        safe_valid = valid_1d | ~has_any
        scores = scores.masked_fill(~safe_valid[None, None, :], -1e9)
        z_attn = (
            torch.matmul(scores.softmax(dim=-1), vv)
            .transpose(0, 1)
            .reshape(nb, entry.d_band)
        )
        h = h + F.linear(z_attn, entry.attn_out.weight.double()) * mask_f
        hf = F.gelu(
            F.linear(
                soft_rms(h, entry.ffn_norm),
                entry.ffn1.weight.double(),
                entry.ffn1.bias.double(),
            )
        )
        h = (
            h
            + F.linear(hf, entry.ffn2.weight.double(), entry.ffn2.bias.double())
            * mask_f
        )
        phi_rest = F.linear(d0, entry.route.weight.double()) / math.sqrt(entry.slots - 1)
        phi = F.normalize(
            torch.cat([torch.ones_like(d0[..., :1]), phi_rest], dim=-1), dim=-1
        )
        wt = valid_1d.double() / valid_1d.double().sum().clamp_min(1.0)
        phi_w = phi * wt.unsqueeze(-1)
        gram = phi_w.mT @ phi
        lam = 1e-4 + gram.diagonal().sum() / entry.slots
        mat = gram + lam * torch.eye(entry.slots, device=gram.device, dtype=gram.dtype)
        rhs = phi_w.mT @ h
        slots_feat = torch.linalg.solve(mat, rhs).flatten() * has_any.double()
        h = F.layer_norm(
            slots_feat,
            entry.slot_norm.normalized_shape,
            entry.slot_norm.weight.double(),
            entry.slot_norm.bias.double(),
            entry.slot_norm.eps,
        )
    elif entry.entry_mode == "dual":
        wm0 = entry.kernels(
            d0.to(entry.generate.weight.dtype).unsqueeze(0), True
        )[0].double()
        count = valid_1d.double().sum().clamp_min(1.0)
        mean = xv.sum(0) / count
        support = valid_1d.double().unsqueeze(-1)
        w0_c = entry.w0.double() - entry.w0.double().mean(0, keepdim=True)
        common = torch.einsum("bs,bks->k", support * mean[None], wm0)
        diff = torch.einsum("bs,bks->k", support * (xv - mean[None]), w0)
        h = (common + diff) / count + F.linear(mean[:16], w0_c)
    else:
        h = torch.einsum("bs,bks->k", xv, w0) / valid.sum()
    return F.layer_norm(
        entry.proj.weight.double() @ h,
        entry.norm.normalized_shape,
        entry.norm.weight.double(),
        entry.norm.bias.double(),
        entry.norm.eps,
    )


def audit_ok(r):
    return (
        all(z["max"] == 0 and z["condition"] > 0 for z in r.get("dates", {}).values())
        and all(z["u"]["cos"] >= 2**-0.5 - 1e-5 for z in r.get("grid", {}).values())
        and r.get("support", {"W": {"rms": 1}})["W"]["rms"] > 0
        and r.get("missing", 1) > 0
        and all(
            a["signal"][k]["rms"] > a["noise"][k]["rms"]
            for a in r.get("same_side", {}).values()
            for k in ("tok", "C2")
        )
        and r["jacobian"]["verified"]
    )

"""Area-weighted cells, equal bands, then equal valid sources."""

import torch
import torch.nn.functional as F


def average(x, w, dim):
    mass = w.sum(dim)
    return (x * w).sum(dim) / mass.clamp_min(1e-12), mass > 0


def by_band(err, w):
    band, valid = average(err, w, (1, 3))
    return average(band, valid, 1)


def reduce_sources(values, valid):
    return (values * valid).sum() / valid.sum().clamp_min(1)


def target(x, lst, sar, s):
    return torch.where(
        lst, (x - 300) / 20, torch.where(sar, x.asinh(), (x / s).asinh())
    )


def condition(net, b, dst=None):
    h = net.head
    if dst is None:
        return h.self_encode(b)
    if net.arm == "i":
        src, goal = [
            h.identity(v.ids.to(b.available.device, non_blocking=True))
            for v in (b, dst)
        ]
        # Dense identity deltas carry no physical comparability metadata.
        return h.encode(
            src.float(), goal.float(), b.available, torch.ones_like(b.comp), b.dt
        )
    src = h.describe(b.views, b.layouts)
    goal = h.describe(dst.views, dst.layouts)
    return h.encode(src, goal, b.available, b.comp, b.dt)


def group(q, valid):
    return (q * valid[..., None]).sum(1) / valid.sum(1, True).clamp_min(1)


def single_losses(net, b, latent):
    levels = net.encoder.pyramid(b.x, b.visible, b.layouts)[0]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        fine_map, deep_map = net.readout(levels)
        q = condition(net, b)
        fine = net.head.reconstruct(fine_map, q).float()
        deep = net.head.reconstruct(deep_map, q, True).float()
    meta = b.meta_c.to(b.x.device, non_blocking=True)
    dn, lst, sar = (meta[:, None, :, j, None].bool() for j in (13, 14, 15))
    hidden = b.q & ~b.visible
    legal = hidden & ~dn
    raw = b.x.masked_fill(~legal, 0)
    raw = torch.where(sar, raw.masked_fill(~sar, 0).sinh(), raw)
    radiance = ~meta[..., 12:16].bool().any(-1)[:, None, :, None]
    unit_scale = torch.where(radiance, 1.0, net.s_refl)
    y = target(raw, lst, sar, unit_scale)
    lf, mf = by_band(F.smooth_l1_loss(fine, y, beta=0.1, reduction="none"), legal)

    # Average calibrated values before the nonlinear transform (including linear SAR power).
    def tiles(x):
        return (
            x.view(len(x), 14, 4, 14, 4, -1)
            .permute(0, 1, 3, 5, 2, 4)
            .flatten(1, 2)
            .flatten(-2)
        )

    mass = legal.sum(-1)
    deep_y = target(tiles(raw.sum(-1) / mass.clamp_min(1)), lst, sar, unit_scale)
    weight = tiles(mass.float() / 16)
    ld, md = by_band(
        F.smooth_l1_loss(deep, deep_y, beta=0.1, reduction="none"),
        weight * (weight >= 0.5),
    )
    metrics = {"fine": reduce_sources(lf, mf), "deep": reduce_sources(ld, md)}
    active = mf | md
    if latent:
        with torch.no_grad():
            teacher = net.teacher.pyramid(b.x, b.q, b.layouts)[0]
        terms = []
        for lv in (2, 3):
            support = hidden.any(2).float().mean(-1).reshape(-1, 1, 56, 56)
            coverage = F.avg_pool2d(support, 2**lv).flatten(1)
            metrics[f"C{lv}_coverage"] = (coverage > 0).float().mean()
            geo = q.new_tensor([0, 0, lv + 2, lv + 2])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = net.head.latent(
                    levels[lv], group(q, b.available), lv, geo
                ).float()
            tgt = F.layer_norm(teacher[lv], (pred.size(-1),))
            err = F.smooth_l1_loss(pred, tgt, reduction="none").mean(-1)
            terms.append(average(err, coverage, 1))
        value, mask = average(*(torch.stack(xs, 1) for xs in zip(*terms)), 1)
        metrics["self_f"] = reduce_sources(value, mask)
        active = active | mask
    return levels, deep_map, metrics, active.sum()


def scatter_band(err, weight, i, j, n, b):
    def add(v):
        return v.new_zeros(n * b).index_add_(0, i * b + j, v).reshape(n, b)

    mass = add(weight)
    return average(add(err * weight) / mass.clamp_min(1e-12), mass > 0, 1)


def robust_response(pred, target_values, idx, band, w, conditional, shape):
    # Per observation AND per target band; never center a one-cell prediction.
    mu, raw = pred.unbind(-1)
    scale = raw.clamp(-4, 2)
    error = mu - target_values
    n, b = shape
    flat = idx * b + band

    def aggregate(x):
        return x.new_zeros(n * b).index_add_(0, flat, x)[flat]

    center = aggregate(error * w) / aggregate(w).clamp_min(1e-12)
    count = aggregate((w > 0).float())
    local = F.smooth_l1_loss(
        error - center, torch.zeros_like(error), beta=0.1, reduction="none"
    )
    # Student-t with nu=4 up to the additive normalization constant.
    nll = scale + 2.5 * torch.log1p((error * torch.exp(-scale)).square() / 4)
    absolute = F.smooth_l1_loss(mu, target_values, beta=0.1, reduction="none")
    return torch.where(conditional[idx], nll + local * (count >= 8), absolute)


def pair_losses(net, pair, levels, deep_map, audit=None):
    a, b = pair.src, pair.dst
    with torch.autocast("cuda", dtype=torch.bfloat16):
        q = condition(net, a, b)
    deep_map = deep_map.index_select(0, pair.index)
    metrics = {}
    if -1 in pair.records:
        rec = pair.records[-1]
        item = rec.parts
        row, i, j = item["id"].T
        field = rec.read(deep_map, 2)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = net.head.cross(field[row], q.float()[i, j], item["geo"]).float()
        meta = b.meta_c.to(q.device, non_blocking=True)[i, j]
        y = target(
            item["y"],
            meta[:, 14].bool(),
            meta[:, 15].bool(),
            torch.where(meta[:, 12:16].bool().any(-1), net.s_refl, 1.0),
        )
        if audit is not None:
            audit.response(net, pair, deep_map, q, pred, y)
        err = robust_response(
            pred, y, i, j, item["weight"], pair.uncertain, q.shape[:2]
        )
        metrics["cross_x"] = reduce_sources(
            *scatter_band(err, item["weight"], i, j, *q.shape[:2])
        )
    if 2 in pair.records or 3 in pair.records:
        with torch.no_grad():
            teacher = net.teacher.pyramid(b.x, b.q, b.layouts)[0]
        terms = []
        for lv in (2, 3):
            if lv not in pair.records:
                continue
            rec = pair.records[lv]
            item = rec.parts
            row, i, j = item["id"].T
            src = rec.read(levels[lv].index_select(0, pair.index), lv)[row]
            tgt = rec.read(teacher[lv], lv, 1)[row]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = net.head.latent(
                    src, group(q, b.available)[i], lv, item["geo"]
                ).float()
            err = F.smooth_l1_loss(
                pred, F.layer_norm(tgt, (tgt.size(-1),)), reduction="none"
            ).mean(-1)
            if audit is not None:
                audit.latent(pair, lv, i, err, item["weight"])
            terms.append(scatter_band(err, item["weight"], i, j, len(q), 1))
        metrics["cross_f"] = reduce_sources(
            *average(*(torch.stack(xs, 1) for xs in zip(*terms)), 1)
        )
    return metrics

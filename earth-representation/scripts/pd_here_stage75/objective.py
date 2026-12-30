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
            h.identity(v.ids.to(b.x.device, non_blocking=True)) for v in (b, dst)
        ]
        # Dense identity deltas carry no physical comparability metadata.
        return h.encode(
            src.float(), goal.float(), b.available, torch.ones_like(b.comp), b.dt
        )
    src = h.describe(b.views, b.layouts)
    goal = h.describe(dst.views, dst.layouts)
    return h.encode(src, goal, b.visible.any((1, 3)), b.comp, b.dt)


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
    y = target(raw, lst, sar, net.s_refl)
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
    deep_y = target(tiles(raw.sum(-1) / mass.clamp_min(1)), lst, sar, net.s_refl)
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
    return levels, metrics, active.sum()


def scatter_band(err, weight, i, j, n, b):
    def add(v):
        return v.new_zeros(n * b).index_add_(0, i * b + j, v).reshape(n, b)

    mass = add(weight)
    return average(add(err * weight) / mass.clamp_min(1e-12), mass > 0, 1)


def pair_losses(net, pair, audit=None):
    a, b = pair.src, pair.dst
    levels = net.encoder.pyramid(a.x, a.visible, a.layouts)[0]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        q = condition(net, a, b)
        deep_map = net.readout(levels, True)
    metrics = {}
    if -1 in pair.records:
        rec = pair.records[-1]
        item = rec.parts
        row, i, j = item["id"].T
        field = rec.read(deep_map, 2)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = net.head.cross(field[row], q.float()[i, j], item["geo"]).float()
        meta = b.meta_c.to(q.device, non_blocking=True)[i, j]
        y = target(item["y"], meta[:, 14].bool(), meta[:, 15].bool(), net.s_refl)
        if audit is not None:
            audit.response(net, pair, field[row], q, pred)
        err = F.smooth_l1_loss(pred, y, beta=0.1, reduction="none")
        metrics["cross_x"] = reduce_sources(
            *scatter_band(err, item["weight"], i, j, *q.shape[:2])
        )
    if 2 in pair.records or 3 in pair.records:
        with torch.no_grad():
            if getattr(b, "reverse", False):
                teacher = [
                    x[b.order] if lv >= 2 else None
                    for lv, x in enumerate(net.teacher.pyramid(a.x, a.q, a.layouts)[0])
                ]
            else:
                teacher = net.teacher.pyramid(b.x, b.q, b.layouts)[0]
        terms = []
        for lv in (2, 3):
            if lv not in pair.records:
                continue
            rec = pair.records[lv]
            item = rec.parts
            row, i, j = item["id"].T
            src = rec.read(levels[lv], lv)[row]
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

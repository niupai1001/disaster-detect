import datetime as dt
import math

import torch
import torch.nn.functional as F

from .batch import prepare
from .entry import metadata, normalize
from .geometry import grid, integrate, project, relation


def robust(x, y, m):
    return (
        F.smooth_l1_loss(x, y, reduction="none", beta=0.1) * m
    ).sum() / m.sum().clamp_min(1)


def time_features(a, b, ref):
    def day(v):
        return dt.date.fromisoformat(v.date[:10]) if v.date else None

    x, y = day(a), day(b)
    phase = 2 * math.pi * y.timetuple().tm_yday / 365.25 if y else 0.0
    return ref.new_tensor(
        [
            (y - x).days / 365.25 if x and y else 0.0,
            math.sin(phase),
            math.cos(phase) if y else 0.0,
            b.window / 30.0,
            not x,
            not y,
            not b.window,
        ]
    )


def read(field, weights):
    return field @ weights[..., :128].T + weights[..., 128]


def target(y, v, s):
    if v.unit == "gamma0":
        return y.asinh()
    if v.unit == "lst":
        return (y - 300) / 20
    if v.unit == "dn":
        raise ValueError("DN absolute supervision")
    return (y / s).asinh()


def response(net, r, a, b, hidden=None):
    m, s = grid(a, b, True)
    y, q = integrate(b, m, s, device=r.device)
    z = (
        project(r, a, m, s)
        if r.ndim == 2
        else torch.stack([project(t, a, m, s) for t in r])
    )
    c = metadata([b.bands], r.device)[0]
    w = net.y(c) + net.time(time_features(a, b, r))
    pred = read(z, w).float()
    ok = q >= 0.8
    if hidden is not None:
        _, coverage = integrate(b, m, s, device=r.device, quality=hidden)
        ok = ok & (coverage >= 0.5 * q)
    else:
        _, source = integrate(a, m, s, device=r.device)
        ok = ok & (source.amax(0) >= 0.8)
    goal = target(y, b, net.s_refl)
    if r.ndim == 3:
        return tuple(robust(t.movedim(-1, 0), goal, ok) for t in pred)
    return robust(pred.movedim(-1, 0), goal, ok)


def local(net, r, a, b, visible):
    m, s = grid(a, b)
    if m < 10:
        return None
    ia = visible.nonzero().flatten().tolist()[:2]
    if not ia:
        return None
    pairs = [(i, j) for i in ia for j in range(min(4, len(b.bands)))]
    u, v = map(list, zip(*pairs))
    rho, ok, *_ = relation(
        integrate(a, m, s, channels=u, device=r.device),
        integrate(b, m, s, channels=v, device=r.device),
    )
    c = torch.cat(
        (
            metadata([a.bands], r.device)[0, u],
            metadata([b.bands], r.device)[0, v],
            time_features(a, b, r).expand(len(u), -1),
            r.new_full((len(u), 1), math.log(7 * s)),
        ),
        -1,
    )
    z = F.avg_pool2d(project(r, a, m, s).permute(2, 0, 1), 7, 1).permute(1, 2, 0)
    return robust(read(z, net.rho(c)).tanh().movedim(-1, 0), rho, ok)


def unpack(x):
    return x.view(56, 56, -1, 4, 4).permute(2, 0, 3, 1, 4).reshape(-1, 224, 224)


def _batched_response_groups(net, r_src, groups, top_src=None):
    """Fully vectorized response loss grouped by grid size m (zero per-scene Python loops!)."""
    if not groups:
        return None
    total_n = sum(len(grp[0]) for grp in groups.values())
    if total_n == 0:
        return None
    acc = r_src.new_zeros(())
    for idxs, proj_a, goal, ok, c_meta, tf in groups.values():
        # c_meta: [G, B_max, 20], tf: [G, 7] -> w: [G, B_max, 129]
        w = net.y(c_meta) + net.time(tf)[:, None, :]
        w_mat = w[..., :128]  # [G, B_max, 128]
        w_bias = w[..., 128]  # [G, B_max]
        r_g = r_src[idxs].reshape(len(idxs), 14, 14, 128)
        # Two-step separable contraction (2.5 MB instead of 5 GB 3-operand einsum!)
        tmp = torch.einsum("gip,gpqd->giqd", proj_a, r_g)
        z = torch.einsum("gjq,giqd->gijd", proj_a, tmp)
        pred = torch.einsum("gijd,gbd->gbij", z, w_mat) + w_bias[:, :, None, None]
        err = F.smooth_l1_loss(pred, goal, reduction="none", beta=0.1) * ok
        per_scene = err.sum((1, 2, 3)) / ok.sum((1, 2, 3)).clamp_min(1)
        if top_src is not None:
            t_g = top_src[idxs].reshape(len(idxs), 14, 14, 128)
            tmpt = torch.einsum("gip,gpqd->giqd", proj_a, t_g)
            zt = torch.einsum("gjq,giqd->gijd", proj_a, tmpt)
            pt = torch.einsum("gijd,gbd->gbij", zt, w_mat) + w_bias[:, :, None, None]
            et = F.smooth_l1_loss(pt, goal, reduction="none", beta=0.1) * ok
            per_top = et.sum((1, 2, 3)) / ok.sum((1, 2, 3)).clamp_min(1)
            acc = acc + (per_scene + 0.05 * per_top).sum()
        else:
            acc = acc + per_scene.sum()
    return acc / total_n


def deep_spatial_losses(net, b, levels, y, q, c):
    """Independent centered spatial residual loss on native C2 (14x14) and C3 (7x7) grids.

    Bypasses C1 side-branch, avoids label duplication on C3, excludes uncalibrated DN,
    separates masked spatial blocks and dropped spectral bands, and skips low-variance / <8-cell slices.
    """
    dn = c[:, None, :, 13, None].bool()
    n, _, nb, _ = y.shape
    masks = (q & b.hole & ~b.drop & ~dn, q & b.drop & ~b.hole & ~dn)
    out = {}
    for key, feat, head, grid_n, stride in (
        ("deep_sp_c2", levels[2], net.deep_sp_c2, 14, 4),
        ("deep_sp_c3", levels[3], net.deep_sp_c3, 7, 8),
    ):
        if head is None:
            continue
        # Native 1x1 band-conditioned readout: feat [N, M*M, D], head(c) [N, B, D] -> [N, B, M*M]
        w_read = head(c).float()
        pred = torch.einsum("nld,nbd->nbl", feat.float(), w_read)
        area_denom = float(stride * stride * 16)
        mode_losses = []
        for m in masks:
            # Reshape [N, 56, 56, B, 16] -> [N, M, stride, M, stride, B, 16]
            mf = m.view(n, grid_n, stride, grid_n, stride, nb, 16).float()
            yf = y.view(n, grid_n, stride, grid_n, stride, nb, 16).float()
            cnt = mf.sum((2, 4, 6))  # [N, M, M, B]
            y_cell = (yf * mf).sum((2, 4, 6)) / cnt.clamp_min(1.0)
            cov = cnt / area_denom
            # Rearrange to [N, B, M*M]
            y_cell = y_cell.permute(0, 3, 1, 2).flatten(2)
            cov = cov.permute(0, 3, 1, 2).flatten(2)
            wt = cov * (cov >= 0.5).float()
            n_cells = (wt > 0).sum(-1)  # [N, B]
            wt_sum = wt.sum(-1, keepdim=True).clamp_min(1e-6)
            y_mean = (y_cell * wt).sum(-1, keepdim=True) / wt_sum
            p_mean = (pred * wt).sum(-1, keepdim=True) / wt_sum
            dy = y_cell - y_mean
            dp = pred - p_mean
            y_var = (dy.square() * wt).sum(-1) / wt_sum.squeeze(-1)
            elig = (n_cells >= 8) & (y_var > 1e-4)
            err = (
                F.smooth_l1_loss(dp, dy, reduction="none", beta=0.1) * wt
            ).sum(-1) / wt_sum.squeeze(-1)
            el_f = elig.float()
            mode_losses.append((err * el_f).sum() / el_f.sum().clamp_min(1.0))
        out[key] = sum(mode_losses)
    return out


def deep_distill_losses(net, b, levels):
    """Frozen Ep5 same-sensor full-view centered spatial direction distillation on C2 & C3.

    Runs on 1/4 masked scenes, masked valid cells only, invariant to DC bias and scale,
    preventing teacher co-collapse while preserving Swin-B spatial semantic contrast.
    """
    anchor_t = getattr(net, "_anchor_teacher", None)
    if anchor_t is None:
        return {}
    hid_any = (b.q & ~b.visible).any(2)  # [N, 3136, 16]
    has_mask = hid_any.flatten(1).any(1).nonzero(as_tuple=False).flatten()
    if has_mask.numel() == 0:
        return {}
    k = min(max(1, len(b.views) // 4), int(has_mask.numel()))
    sub_idx = has_mask[:k]
    sub_list = sub_idx.tolist()
    with (
        torch.no_grad(),
        torch.autocast("cuda", dtype=torch.bfloat16, enabled=net.encoder.amp),
    ):
        t_levels = anchor_t.pyramid(
            b.x[sub_idx],
            b.q[sub_idx],
            [b.layouts[j] for j in sub_list],
            depth=4,
            prepared=None,
        )[0]
    hid_sub = hid_any[sub_idx].float()  # [K, 3136, 16]
    out = {}
    for key, lv_idx, grid_n, stride in (
        ("deep_dist_c2", 2, 14, 4),
        ("deep_dist_c3", 3, 7, 8),
    ):
        cov = (
            hid_sub.view(k, grid_n, stride, grid_n, stride, 16)
            .mean((2, 4, 5))
            .flatten(1)
        )  # [K, L]
        wt = cov * (cov >= 0.5).float()
        s_feat = levels[lv_idx][sub_idx].float()  # [K, L, D]
        t_feat = t_levels[lv_idx].float()  # [K, L, D]
        wt_u = wt.unsqueeze(-1)
        wt_sum = wt_u.sum(1, keepdim=True).clamp_min(1e-6)
        ds = s_feat - (s_feat * wt_u).sum(1, keepdim=True) / wt_sum
        dt_f = t_feat - (t_feat * wt_u).sum(1, keepdim=True) / wt_sum
        t_ok = dt_f.norm(dim=-1) > 1e-4
        wt_ok = wt * t_ok.float()
        n_cells = (wt_ok > 0).sum(1)
        elig = (n_cells >= 8).float()
        cos_sim = F.cosine_similarity(ds, dt_f, dim=-1, eps=1e-6)
        per_scene = ((1.0 - cos_sim) * wt_ok).sum(1) / wt_ok.sum(1).clamp_min(1e-6)
        out[key] = (per_scene * elig).sum() / elig.sum().clamp_min(1.0)
    return out


def self_loss(net, b, levels, r, return_sp=False):
    c = getattr(b, "meta_c", None)
    if c is None:
        c = metadata(b.layouts, b.x.device)
    y, q = normalize(
        b.x,
        b.q,
        c,
        net.s_refl,
        has_dn=getattr(b, "has_dn", None),
        dn_stats=getattr(b, "full_dn_stats", None),
    )
    sar = c[:, None, :, 15, None].bool()
    power = b.x.masked_fill(~sar, 0).sinh().masked_fill(~q, 0)
    y = torch.where(
        sar, (power.sum(-1, True) / q.sum(-1, True).clamp_min(1)).asinh(), y
    )
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=net.encoder.amp):
        pred = net.decode(levels, c).float()
        deep = net.deep(levels[3]).float()
    dn = c[:, None, :, 13, None].bool()
    losses = []
    for hidden in (q & b.hole & ~b.drop, q & b.drop):
        losses.append(robust(pred, y, hidden & ~dn))
        for dim in (-1, -2):
            m = hidden.unflatten(-1, (4, 4))
            edge = m.narrow(dim, 0, 3) & m.narrow(dim, 1, 3)

            def diff(t, dim=dim):
                return t.unflatten(-1, (4, 4)).diff(dim=dim)

            losses.append(0.05 * robust(diff(pred), diff(y), edge))
    top = (
        deep.view(len(r), 7, 7, 128)
        .repeat_interleave(2, 1)
        .repeat_interleave(2, 2)
        .flatten(1, 2)
    )
    resp_targets = getattr(b, "resp_targets", None)
    if resp_targets is not None:
        r_term = _batched_response_groups(net, r, resp_targets, top_src=top)
        if r_term is not None:
            losses.append(r_term)
    else:
        hidden = b.q & ~b.visible
        active = hidden.flatten(1).any(1).tolist()
        calibrated = [i for i, v in enumerate(b.views) if v.unit != "dn" and active[i]]
        for i in calibrated:
            v = b.views[i]
            start = (224 - v.n) // 2
            h = unpack(hidden[i])[
                : len(v.bands), start : start + v.n, start : start + v.n
            ]
            mid, last = response(net, torch.stack((r[i], top[i])), v, v, h)
            losses.append((mid + 0.05 * last) / len(calibrated))
    total = sum(losses)
    if return_sp:
        extra = {}
        if net.deep_sp_c2 is not None or net.deep_sp_c3 is not None:
            extra.update(deep_spatial_losses(net, b, levels, y, q, c))
        if getattr(net, "_anchor_teacher", None) is not None:
            extra.update(deep_distill_losses(net, b, levels))
        return total, extra
    return total


def contrast(levels, q, ids):
    from .model import pool

    u, v = pool(levels[2], q).chunk(2)
    sim = u @ v.T / 0.1
    pos = torch.tensor([[i[0] == j[0] for j in ids] for i in ids], device=q.device)

    allowed = torch.tensor(
        [[i[0] == j[0] or not (i[1] & j[1]) for j in ids] for i in ids], device=q.device
    )
    sim = sim.masked_fill(~allowed, -torch.inf)

    def direction(z, m):
        return (z.logsumexp(1) - z.masked_fill(~m, -torch.inf).logsumexp(1)).mean()

    return 0.5 * (direction(sim, pos) + direction(sim.T, pos.T))


def losses(net, views, seed, paired=None, no_anchor=False, prefetched=None):
    if prefetched is not None:
        b = prefetched.single
        levels, r = net(b)
        self_val, sp_terms = self_loss(net, b, levels, r, return_sp=True)
        result = {"self": self_val, **sp_terms}
        if prefetched.pair is None:
            return result
        pp = prefetched.pair
        pb = pp.batch
        levels, r = net.encoder.pyramid(
            pb.x, pb.visible, pb.layouts, depth=3, prepared=pb.entry_prep, aux=True
        )[:2]
        result["y"] = _batched_response_groups(net, r, pb.resp_targets)
        if pp.anchor:
            result["anchor"] = contrast(levels, pb.visible, pp.ids)
        if net.rho is not None:
            terms = [
                local(net, r[i], a, bb, pb.visible[i].any((0, 2)))
                for i, (a, bb) in enumerate(zip(pp.left, pp.right))
            ]
            valid = [x for x in terms if x is not None]
            if valid:
                result["rho"] = torch.stack(valid).mean()
        return result

    b = prepare(views, seed)
    levels, r = net(b)
    self_val, sp_terms = self_loss(net, b, levels, r, return_sp=True)
    result = {"self": self_val, **sp_terms}
    if paired is None:
        return result
    key, rows, ids = paired
    left, right = map(list, zip(*rows))
    near = key != "s2_hls" and all(
        a.date
        and b.date
        and abs(
            (
                dt.date.fromisoformat(a.date[:10]) - dt.date.fromisoformat(b.date[:10])
            ).days
        )
        <= 7
        for a, b in rows
    )
    anchor = near and not no_anchor
    # Reverse DN pairs to avoid absolute radiometry in uncalibrated units.
    if right[0].unit == "dn":
        left, right = right, left
    # Keep y supervision identical under --no-anchor.
    both = left[0].unit != "dn"
    pair = prepare(left + right if both or anchor else left, seed + 1, full=True)
    levels, r = net.encoder.pyramid(
        pair.x, pair.visible, pair.layouts, depth=3, prepared=pair.entry_prep, aux=True
    )[:2]
    ys = [response(net, r[i], a, b) for i, (a, b) in enumerate(zip(left, right))]
    if both:
        ys.extend(
            response(net, r[len(left) + i], b, a)
            for i, (a, b) in enumerate(zip(left, right))
        )
    result["y"] = torch.stack(ys).mean()
    if anchor:
        result["anchor"] = contrast(levels, pair.visible, ids)
    if net.rho is not None:
        terms = [
            local(net, r[i], a, b, pair.visible[i].any((0, 2)))
            for i, (a, b) in enumerate(zip(left, right))
        ]
        valid = [x for x in terms if x is not None]
        if valid:
            result["rho"] = torch.stack(valid).mean()
    return result


def backward(net, terms, sync_stats=True):
    blocks = net.encoder.layers[2].blocks
    shared = list(blocks[-1].parameters())
    shared_b3 = list(net.encoder.layers[3].blocks[-1].parameters())
    allowed = [
        *blocks[-3:],
        net.encoder.G,
        net.encoder.side,
        net.y,
        net.time,
        net.rho,
    ]
    params = [
        p for m in allowed if m is not None for p in m.parameters() if p.requires_grad
    ]

    def norm_of(param_list, gs, id_set):
        if not any(g is not None and id(p) in id_set for p, g in zip(param_list, gs)):
            return net.ref_norm.new_zeros(())
        return (
            torch.stack(
                [
                    g.detach().square().sum()
                    for p, g in zip(param_list, gs)
                    if g is not None and id(p) in id_set
                ]
            )
            .sum()
            .sqrt()
        )

    shared_ids = {id(p) for p in shared}
    shared_b3_ids = {id(p) for p in shared_b3}
    deep_keys = [
        k
        for k in ("deep_sp_c2", "deep_sp_c3", "deep_dist_c2", "deep_dist_c3")
        if k in terms
    ]
    terms["self"].backward(retain_graph=bool(deep_keys))
    stats = {k: float(v.detach()) for k, v in terms.items()} if sync_stats else {}
    if not shared[0].requires_grad:
        # During frozen warmup only deep heads could have grads, keep warmup clean.
        return stats
    now = norm_of(params, [p.grad for p in params], shared_ids)
    now_b3 = norm_of(shared_b3, [p.grad for p in shared_b3], shared_b3_ids)
    with torch.no_grad():
        net.ref_norm.copy_(
            torch.where(net.ref_norm > 0, 0.95 * net.ref_norm + 0.05 * now, now)
        )
        net.ref_norm_b3.copy_(
            torch.where(
                net.ref_norm_b3 > 0, 0.95 * net.ref_norm_b3 + 0.05 * now_b3, now_b3
            )
        )
    ref = net.ref_norm
    ref_b3 = net.ref_norm_b3
    if sync_stats:
        stats.update(reference=float(ref), self_last=float(now), ref_b3=float(ref_b3))

    # Deep preservation terms on C2/C3 (each capped at 20% of B2/B3 self ref; restricted to B2/B3 + heads).
    deep_weights = {
        "deep_sp_c2": 0.10,
        "deep_sp_c3": 0.05,
        "deep_dist_c2": 0.05,
        "deep_dist_c3": 0.05,
    }
    for idx_d, k in enumerate(deep_keys):
        is_c2 = k.endswith("_c2")
        weight = deep_weights[k]
        if k == "deep_sp_c2":
            sp_mods = [net.encoder.layers[2], net.encoder.exits[2], net.deep_sp_c2]
        elif k == "deep_sp_c3":
            sp_mods = [net.encoder.layers[3], net.encoder.exits[3], net.deep_sp_c3]
        elif k == "deep_dist_c2":
            sp_mods = [net.encoder.layers[2], net.encoder.exits[2]]
        else:
            sp_mods = [net.encoder.layers[3], net.encoder.exits[3]]
        sp_params = [
            p for m in sp_mods if m is not None for p in m.parameters() if p.requires_grad
        ]
        gs = torch.autograd.grad(
            weight * terms[k],
            sp_params,
            allow_unused=True,
            retain_graph=idx_d + 1 < len(deep_keys),
        )
        id_set = shared_ids if is_c2 else shared_b3_ids
        ref_k = ref if is_c2 else ref_b3
        raw = norm_of(sp_params, gs, id_set)
        scale = (ref_k * 0.20 / raw.clamp_min(1e-12)).clamp_max(1.0)
        if sync_stats:
            stats[k + "_raw"] = float(raw)
            stats[k + "_ratio"] = float(raw * scale / ref_k.clamp_min(1e-12))
        for p, g in zip(sp_params, gs):
            if g is None:
                continue
            delta = g * scale
            if p.grad is None:
                p.grad = delta
            else:
                p.grad.add_(delta)

    extra = [
        k
        for k in terms
        if k not in ("self", "deep_sp_c2", "deep_sp_c3", "deep_dist_c2", "deep_dist_c3")
    ]
    added = {}
    for j, k in enumerate(extra):
        gs = torch.autograd.grad(
            terms[k], params, allow_unused=True, retain_graph=j + 1 < len(extra)
        )
        raw = norm_of(params, gs, shared_ids)
        scale = (
            ref * {"y": 0.10, "anchor": 0.05, "rho": 0.03}[k] / raw.clamp_min(1e-12)
        ).clamp_max(1)
        if sync_stats:
            stats[k + "_raw"] = float(raw)
            stats[k + "_ratio"] = float(raw * scale / ref.clamp_min(1e-12))
        for p, g in zip(params, gs):
            if g is None:
                continue
            delta = g * scale
            if id(p) in shared_ids:
                added[p] = added.get(p, 0) + delta
            if p.grad is None:
                p.grad = delta
            else:
                p.grad.add_(delta)
    if sync_stats:
        stats["total_ratio"] = (
            float(
                norm_of(params, [added.get(p) for p in params], shared_ids)
                / ref.clamp_min(1e-12)
            )
            if added
            else 0.0
        )
        assert stats["total_ratio"] <= 0.20001
    return stats

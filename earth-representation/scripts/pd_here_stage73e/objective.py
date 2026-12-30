"""Physical reconstruction and native-width EMA prediction on aligned support."""

from __future__ import annotations

import datetime as dt
import math

import torch
import torch.nn.functional as F
from pd_here_stage73.entry import metadata as meta73
from pd_here_stage73.entry import normalize as norm73
from pd_here_stage73.geometry import grid, overlap
from pd_here_stage73.objective import robust

from .descriptor import query_band_vectors, query_batch


def _dt_vec(a, b) -> torch.Tensor:
    def day(v):
        return dt.date.fromisoformat(v.date[:10]) if v.date else None

    x, y = day(a), day(b)
    if x is None or y is None:
        return torch.tensor([0.0, 0.0], dtype=torch.float32)
    return torch.tensor([(y - x).days / 365.2425, 1.0], dtype=torch.float32)


def _scale_vec(step_m: float, a, b) -> torch.Tensor:
    ratio = max(step_m / max(a.pitch, 1e-6), 1e-3)
    v = math.log2(ratio)
    offset = ((224 - b.n) % 2 * b.pitch - (224 - a.n) % 2 * a.pitch) / (2 * a.pitch)
    return torch.tensor(
        [v, math.log2(b.pitch / a.pitch), offset, offset], dtype=torch.float32
    )


def single_losses(net, b, levels, p_maps, compute_self_f: bool = True):
    """Same-source fine + deep physical reconstruction and optional self EMA latent prediction."""
    c73 = getattr(b, "meta_c", None)
    if c73 is None:
        c73 = meta73(b.layouts, b.x.device)
    y, q = norm73(
        b.x,
        b.q,
        c73,
        net.s_refl,
        has_dn=getattr(b, "has_dn", None),
        dn_stats=getattr(b, "full_dn_stats", None),
    )
    sar = c73[:, None, :, 15, None].bool()
    power = b.x.masked_fill(~sar, 0).sinh().masked_fill(~q, 0)
    y = torch.where(
        sar, (power.sum(-1, True) / q.sum(-1, True).clamp_min(1)).asinh(), y
    )
    dn = c73[:, None, :, 13, None].bool()

    p0 = p_maps
    p2 = F.avg_pool2d(p0, 4)
    dev = b.x.device
    # Build static-cached query descriptors [N, B, 148]
    pitches = [v.pitch for v in b.views]
    dates = [v.date for v in b.views]
    windows = [v.window for v in b.views]
    q_desc = query_batch(b.layouts, pitches, dates, windows, device=dev)
    src_valid = b.visible.any(dim=(1, 3))  # [N, B] bool

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=net.encoder.amp):
        q_desc = net.head.rho(net.head.query(q_desc))
        q_fine = net.head.encode_query_batch(
            q_desc, src_valid, q_desc, per_band=True, role_idx=0
        )
        pred_fine = net.head.predict_fine(p0, q_fine).float()

        q_deep = net.head.encode_query_batch(
            q_desc, src_valid, q_desc, per_band=True, role_idx=1
        )
        pred_deep = net.head.predict_deep(p2, q_deep).float()

    fine_terms = []
    for hidden in (q & b.hole & ~b.drop, q & b.drop):
        fine_terms.append(robust(pred_fine, y, hidden & ~dn))
        for dim in (-1, -2):
            m = hidden.unflatten(-1, (4, 4))
            edge = m.narrow(dim, 0, 3) & m.narrow(dim, 1, 3)
            df = pred_fine.unflatten(-1, (4, 4)).diff(dim=dim)
            dy = y.unflatten(-1, (4, 4)).diff(dim=dim)
            fine_terms.append(0.05 * robust(df, dy, edge))
    loss_fine = sum(fine_terms)

    n, _, nb, _ = y.shape
    deep_terms = []
    for hidden in (q & b.hole & ~b.drop, q & b.drop):
        hf = hidden.float()
        cnt = hf.sum(-1)
        y_patch = (y * hf).sum(-1) / cnt.clamp_min(1.0)
        cov = cnt / 16.0
        y_sub = (
            y_patch.view(n, 14, 4, 14, 4, nb)
            .permute(0, 1, 3, 5, 2, 4)
            .reshape(n, 196, nb, 16)
        )
        m_sub = (
            (cov >= 0.5)
            .view(n, 14, 4, 14, 4, nb)
            .permute(0, 1, 3, 5, 2, 4)
            .reshape(n, 196, nb, 16)
        )
        deep_terms.append(robust(pred_deep, y_sub, m_sub & ~dn))
        for dim in (-1, -2):
            ms = m_sub.unflatten(-1, (4, 4))
            edge = ms.narrow(dim, 0, 3) & ms.narrow(dim, 1, 3)
            df = pred_deep.unflatten(-1, (4, 4)).diff(dim=dim)
            dy = y_sub.unflatten(-1, (4, 4)).diff(dim=dim)
            deep_terms.append(0.05 * robust(df, dy, edge))
    loss_deep = sum(deep_terms)

    if not compute_self_f:
        return loss_fine, loss_deep, None

    # Same-source EMA latent prediction: C2 -> LN(teacher C2), C3 -> LN(teacher C3) using Smooth-L1
    with torch.no_grad():
        teacher = net.teacher.pyramid(b.x, b.q, b.layouts, depth=4, prepared=None)[0]

    has_drop = (b.q & b.drop).flatten(1).any(1)  # [N]
    full_56 = b.q.any(2).float().mean(-1).view(n, 1, 56, 56)
    vis_56 = b.visible.any(2).float().mean(-1).view(n, 1, 56, 56)

    valid = b.q.any((1, 3))
    f_terms = []
    for lv_idx, role_idx, pool_k in ((2, 3, 4), (3, 4, 8)):
        full_sup = F.avg_pool2d(full_56, pool_k, pool_k).flatten(1)  # [N, L]
        vis_sup = F.avg_pool2d(vis_56, pool_k, pool_k).flatten(1)
        w = full_sup * ((vis_sup == 0) | has_drop[:, None]).float()
        has_w = w.sum(1) > 0
        f_tok = levels[lv_idx]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=net.encoder.amp):
            q_grp = net.head.encode_query_batch(
                q_desc,
                src_valid,
                q_desc,
                per_band=False,
                role_idx=role_idx,
                dst_valid=valid,
            )
            pred = net.head.predict_latent(f_tok, q_grp, level=lv_idx).float()
        tgt = F.layer_norm(teacher[lv_idx].float(), (teacher[lv_idx].size(-1),))
        err = F.smooth_l1_loss(pred, tgt, reduction="none").mean(-1)  # [N, L]
        per_scene = (err * w).sum(1) / w.sum(1).clamp_min(1e-6)
        f_terms.append(
            (per_scene * has_w.float()).sum() / has_w.float().sum().clamp_min(1.0)
        )

    loss_self_f = sum(f_terms) / len(f_terms) if f_terms else loss_fine.new_zeros(())
    return loss_fine, loss_deep, loss_self_f


def pair_losses(net, pair_pkg, compute_cross_f: bool = True):
    """Cross-source / cross-time unified physical (cross_x) and latent (cross_f) losses.

    Runs ONE student encode per source and ONE teacher encode per unique target view.
    """
    pb = pair_pkg.batch
    dev = pb.x.device
    levels = net.encoder.pyramid(
        pb.x, pb.visible, pb.layouts, depth=4, prepared=pb.entry_prep
    )[0]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=net.encoder.amp):
        physical = net.readout(levels)

    # Build directional (src_idx, src_view, tgt_view) list matching Stage 73 pair_pkg layout
    left, right = pair_pkg.left, pair_pkg.right
    dirs = [(i, a, b) for i, (a, b) in enumerate(zip(left, right))]
    if pair_pkg.both:
        n_l = len(left)
        dirs.extend((n_l + i, b, a) for i, (a, b) in enumerate(zip(left, right)))

    # Pre-encode all unique target views once with EMA teacher if cross_f is enabled
    t_cache = {}
    if compute_cross_f:
        unique_tgt = []
        tgt_id_map = {}
        for _, _, b_v in dirs:
            if id(b_v) not in tgt_id_map:
                tgt_id_map[id(b_v)] = len(unique_tgt)
                unique_tgt.append(b_v)
        # Pack unique targets into one teacher batch (reusing pb when pair_pkg.both is True!)
        if pair_pkg.both and len(unique_tgt) == len(pb.views):
            with torch.no_grad():
                t_lvs = net.teacher.pyramid(
                    pb.x, pb.q, pb.layouts, depth=4, prepared=None
                )[0]
            for idx_v, v in enumerate(pb.views):
                t_cache[id(v)] = (
                    F.layer_norm(t_lvs[2][idx_v].float(), (512,)),
                    F.layer_norm(t_lvs[3][idx_v].float(), (1024,)),
                )
        else:
            from pd_here_stage73.batch import prepare

            tb = prepare(unique_tgt, seed=0, device=dev, full=True)
            with torch.no_grad():
                t_lvs = net.teacher.pyramid(
                    tb.x, tb.q, tb.layouts, depth=4, prepared=None
                )[0]
            for idx_v, v in enumerate(unique_tgt):
                t_cache[id(v)] = (
                    F.layer_norm(t_lvs[2][idx_v].float(), (512,)),
                    F.layer_norm(t_lvs[3][idx_v].float(), (1024,)),
                )

    # Group compatible directions. Preserve the panel's per-direction reduction.
    groups = {}
    for idx, a, b in dirs:
        groups.setdefault(
            (len(a.bands), len(b.bands), a.n, b.n, a.pitch, b.pitch, grid(a, b, True)),
            [],
        ).append((idx, a, b))

    x_terms = []
    f_terms = []
    for (_, _, _, _, _, _, (m, s)), rows in groups.items():
        ids, src, dst = zip(*rows)
        index = torch.tensor(ids, device=dev)

        def descriptors(views):
            return torch.stack(
                [query_band_vectors(v.bands, v.pitch, v.date, v.window) for v in views]
            ).to(dev, non_blocking=True)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=net.encoder.amp):
            src_desc = net.head.rho(net.head.query(descriptors(src)))
            dst_desc = net.head.rho(net.head.query(descriptors(dst)))
        vis = pb.visible.index_select(0, index)[:, :, : len(src[0].bands)].any((1, 3))
        dt_v = torch.stack([_dt_vec(a, b) for _, a, b in rows]).to(
            dev, non_blocking=True
        )
        a, b = src[0], dst[0]

        def project(field, v, side, size, step):
            origin = ((224 - v.n) % 2) * v.pitch / 2
            mat = overlap(side, v.pitch * (224 // side), size, step, dev, origin=origin)
            return (mat @ field.float() @ mat.T).permute(0, 2, 3, 1)

        def query(
            role,
            step,
            a=a,
            b=b,
            rows=rows,
            src_desc=src_desc,
            vis=vis,
            dst_desc=dst_desc,
            dt_v=dt_v,
        ):
            scale = (
                _scale_vec(step, a, b)
                .to(dev, non_blocking=True)[None]
                .expand(len(rows), -1)
            )
            return net.head.encode_query_batch(
                src_desc, vis, dst_desc, role == 2, role, dt_v, scale
            )

        if b.unit != "dn":
            # Stage 73 prefetch has already integrated the target and both QA masks.
            group_ids, _, goal, ok, _, _ = pb.resp_targets[m]
            sel = torch.tensor([group_ids.index(i) for i in ids], device=dev)
            goal = goal.index_select(0, sel)[:, : len(b.bands)]
            ok = ok.index_select(0, sel)[:, : len(b.bands)]
            field = project(physical.index_select(0, index), a, 56, m, s)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=net.encoder.amp):
                pred = net.head.predict_cross_x(field, query(2, s)).float()
            err = F.smooth_l1_loss(pred, goal, beta=0.1, reduction="none")
            x_terms.append(masked_rows(err, ok))
        if not compute_cross_f:
            continue
        for lv, side in ((2, 14), (3, 7)):
            step = max(a.pitch, b.pitch) * (224 // side)
            size = int(min(a.n * a.pitch, b.n * b.pitch) / step + 1e-6)
            if size < 1:
                continue

            def coverage(views, size=size, step=step):
                v = views[0]
                mat = overlap(v.n, v.pitch, size, step, dev)
                qa = (
                    torch.stack([u.q for u in views]).to(dev, non_blocking=True).float()
                )
                return (mat @ qa @ mat.T).amax(1) >= 0.8

            ok = (coverage(src) & coverage(dst)).flatten(1)

            def align(tokens, v, side=side, size=size, step=step):
                field = tokens.transpose(1, 2).reshape(len(tokens), -1, side, side)
                return project(field, v, side, size, step).flatten(1, 2)

            x = align(levels[lv].index_select(0, index), a)
            tgt = align(torch.stack([t_cache[id(v)][lv - 2] for v in dst]), b)
            tgt = F.layer_norm(tgt, (tgt.size(-1),))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=net.encoder.amp):
                pred = net.head.predict_latent(x, query(lv + 1, step), lv).float()
            err = F.smooth_l1_loss(pred, tgt, reduction="none").mean(-1)
            f_terms.append(masked_rows(err, ok))
    return reduce_rows(x_terms), reduce_rows(f_terms)


def masked_rows(err, ok):
    count = ok.flatten(1).sum(1)
    return (err * ok).flatten(1).sum(1) / count.clamp_min(1), count > 0


def reduce_rows(terms):
    if not terms:
        return None
    values, valid = map(torch.cat, zip(*terms))
    return values.sum() / valid.sum().clamp_min(1)

"""Stage 73D unified vectorized objectives (single source encode, BF16-fast, strict anti-collapse).

Unifies:
- Single-view: fine (P0 224x224) + 0.5 * deep (P2 56x56) Smooth-L1(beta=0.1) + edge diff + self EMA latent (P2->C2, P3->C3 Smooth-L1).
- Cross-source / cross-time: single encode per source & unique target -> dual-QA area-integrated cross_x (Smooth-L1) + cross_f (P2->C2, P3->C3 Smooth-L1).
"""

from __future__ import annotations

import datetime as dt
import math

import torch
import torch.nn.functional as F
from pd_here_stage73.entry import metadata as meta73
from pd_here_stage73.entry import normalize as norm73
from pd_here_stage73.geometry import grid, integrate, overlap
from pd_here_stage73.objective import robust, target

from .descriptor import query_band_vectors, query_batch, query_comparability


def _dt_vec(a, b) -> torch.Tensor:
    def day(v):
        return dt.date.fromisoformat(v.date[:10]) if v.date else None

    x, y = day(a), day(b)
    if x is None or y is None:
        return torch.tensor([0.0, 0.0], dtype=torch.float32)
    return torch.tensor([(y - x).days / 365.2425, 1.0], dtype=torch.float32)


def _scale_vec(step_m: float, pitch_a: float) -> torch.Tensor:
    ratio = max(step_m / max(pitch_a, 1e-6), 1e-3)
    v = math.log2(ratio)
    return torch.tensor([v, v], dtype=torch.float32)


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
    y = torch.where(sar, (power.sum(-1, True) / q.sum(-1, True).clamp_min(1)).asinh(), y)
    dn = c73[:, None, :, 13, None].bool()

    p0, _, p2, p3 = p_maps
    dev = b.x.device
    # Build static-cached query descriptors [N, B, 148]
    pitches = [v.pitch for v in b.views]
    dates = [v.date for v in b.views]
    windows = [v.window for v in b.views]
    q_desc = query_batch(b.layouts, pitches, dates, windows, device=dev)
    src_valid = b.visible.any(dim=(1, 3))  # [N, B] bool

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=net.encoder.amp):
        q_fine = net.head.encode_query_batch(q_desc, src_valid, q_desc, per_band=True, role_idx=0)
        pred_fine = net.head.predict_fine(p0, q_fine).float()

        q_deep = net.head.encode_query_batch(q_desc, src_valid, q_desc, per_band=True, role_idx=1)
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
        y_sub = y_patch.view(n, 14, 4, 14, 4, nb).permute(0, 1, 3, 5, 2, 4).reshape(n, 196, nb, 16)
        m_sub = (cov >= 0.5).view(n, 14, 4, 14, 4, nb).permute(0, 1, 3, 5, 2, 4).reshape(n, 196, nb, 16)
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

    # Same-source EMA latent prediction: P2 -> LN(teacher C2), P3 -> LN(teacher C3) using Smooth-L1
    with torch.no_grad():
        teacher = net.teacher.pyramid(b.x, b.q, b.layouts, depth=4, prepared=None)[0]

    has_drop = (b.q & b.drop).flatten(1).any(1)  # [N]
    full_56 = b.q.any(2).float().mean(-1).view(n, 1, 56, 56)
    vis_56 = b.visible.any(2).float().mean(-1).view(n, 1, 56, 56)

    f_terms = []
    for lv_idx, p_map, role_idx, pool_k in ((2, p2, 3, 4), (3, p3, 4, 8)):
        full_sup = F.avg_pool2d(full_56, pool_k, pool_k).flatten(1)  # [N, L]
        vis_sup = F.avg_pool2d(vis_56, pool_k, pool_k).flatten(1)
        w = full_sup * ((vis_sup == 0) | has_drop[:, None]).float()
        has_w = w.sum(1) > 0
        if not has_w.any():
            continue
        f_tok = p_map.flatten(2).transpose(1, 2)  # [N, L, 128]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=net.encoder.amp):
            q_grp = net.head.encode_query_batch(q_desc, src_valid, q_desc, per_band=False, role_idx=role_idx)
            pred = net.head.predict_latent(f_tok, q_grp, level=lv_idx).float()
        tgt = F.layer_norm(teacher[lv_idx].float(), (teacher[lv_idx].size(-1),))
        err = F.smooth_l1_loss(pred, tgt, reduction="none").mean(-1)  # [N, L]
        per_scene = (err * w).sum(1) / w.sum(1).clamp_min(1e-6)
        f_terms.append((per_scene * has_w.float()).sum() / has_w.float().sum().clamp_min(1.0))

    loss_self_f = sum(f_terms) / len(f_terms) if f_terms else loss_fine.new_zeros(())
    return loss_fine, loss_deep, loss_self_f


def pair_losses(net, pair_pkg, compute_cross_f: bool = True):
    """Cross-source / cross-time unified physical (cross_x) and latent (cross_f) losses.

    Runs ONE student encode per source and ONE teacher encode per unique target view.
    """
    pb = pair_pkg.batch
    dev = pb.x.device
    levels = net.encoder.pyramid(pb.x, pb.visible, pb.layouts, depth=4, prepared=pb.entry_prep)[0]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=net.encoder.amp):
        _, p1, p2, p3 = net.fpn(levels)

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
                t_lvs = net.teacher.pyramid(pb.x, pb.q, pb.layouts, depth=4, prepared=None)[0]
            for idx_v, v in enumerate(pb.views):
                t_cache[id(v)] = (
                    F.layer_norm(t_lvs[2][idx_v].float(), (512,)),
                    F.layer_norm(t_lvs[3][idx_v].float(), (1024,)),
                )
        else:
            from pd_here_stage73.batch import prepare

            tb = prepare(unique_tgt, seed=0, device=dev, full=True)
            with torch.no_grad():
                t_lvs = net.teacher.pyramid(tb.x, tb.q, tb.layouts, depth=4, prepared=None)[0]
            for idx_v, v in enumerate(unique_tgt):
                t_cache[id(v)] = (
                    F.layer_norm(t_lvs[2][idx_v].float(), (512,)),
                    F.layer_norm(t_lvs[3][idx_v].float(), (1024,)),
                )

    # Group cross_x items by (m, side_src) for batched separable contraction
    x_losses = []
    f_losses = []
    for src_idx, a, b_v in dirs:
        src_desc = query_band_vectors(a.bands, a.pitch, a.date, a.window).to(dev)
        dst_desc = query_band_vectors(b_v.bands, b_v.pitch, b_v.date, b_v.window).to(dev)
        src_vis = pb.visible[src_idx, :, : len(a.bands)].any(dim=(0, 2))  # [Bs]
        if not src_vis.any():
            continue
        dt_v = _dt_vec(a, b_v).to(dev)
        dt_ok = bool(dt_v[1].item() > 0.5)
        comp = query_comparability(a.bands, b_v.bands, dt_ok, dev)  # [3, Bt, Bs]

        # 1) Cross-source physical prediction (skip uncalibrated DN targets)
        if b_v.unit != "dn":
            m, s = grid(a, b_v, rs=True)
            y_int, q_b = integrate(b_v, m, s, device=dev)
            _, q_a = integrate(a, m, s, device=dev)
            ok = (q_b >= 0.8) & (q_a.amax(0) >= 0.8)
            if ok.any():
                # Choose matching FPN level (P1 if m > 14 else P2)
                use_p1 = m > 14
                f_src = p1[src_idx] if use_p1 else p2[src_idx]  # [128, S, S]
                s_side = 28 if use_p1 else 14
                tok_step = a.pitch * (224 // s_side)
                origin = ((224 - a.n) / 2 - (224 - a.n) // 2) * a.pitch
                proj = overlap(s_side, tok_step, m, s, dev, origin=origin)  # [m, s_side]
                # Separable area contraction: [128, s_side, s_side] -> [m, m, 128]
                f_grid = (proj @ f_src.float() @ proj.T).permute(1, 2, 0).unsqueeze(0)  # [1, m, m, 128]
                sc_v = _scale_vec(s, a.pitch).to(dev)[None]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=net.encoder.amp):
                    q_x = net.head.encode_query_batch(
                        src_desc[None],
                        src_vis[None],
                        dst_desc[None],
                        per_band=True,
                        role_idx=2,
                        dt=dt_v[None],
                        scale_feat=sc_v,
                        comp_override=comp[None],
                    )
                    pred = net.head.predict_cross_x(f_grid, q_x)[0].float()  # [Bt, m, m]
                goal = target(y_int, b_v, net.s_refl)
                x_losses.append(robust(pred, goal, ok))

        # 2) Cross-source / cross-time EMA latent prediction (P2->C2, P3->C3)
        if compute_cross_f and id(b_v) in t_cache:
            t_c2, t_c3 = t_cache[id(b_v)]
            for lv_idx, f_src, t_map, side, role_idx in (
                (2, p2[src_idx], t_c2, 14, 3),
                (3, p3[src_idx], t_c3, 7, 4),
            ):
                tok_step_a = a.pitch * (224 // side)
                tok_step_b = b_v.pitch * (224 // side)
                step_m = max(tok_step_a, tok_step_b)
                span_m = min(a.n * a.pitch, b_v.n * b_v.pitch)
                m_l = int(span_m / step_m + 1e-6)
                if m_l < 1:
                    continue
                _, qa_l = integrate(a, m_l, step_m, device=dev)
                _, qb_l = integrate(b_v, m_l, step_m, device=dev)
                ok_l = (qa_l.amax(0) >= 0.8) & (qb_l.amax(0) >= 0.8)  # [m_l, m_l]
                if not ok_l.any():
                    continue
                orig_a = ((224 - a.n) / 2 - (224 - a.n) // 2) * a.pitch
                orig_b = ((224 - b_v.n) / 2 - (224 - b_v.n) // 2) * b_v.pitch
                pa = overlap(side, tok_step_a, m_l, step_m, dev, origin=orig_a)
                pb_mat = overlap(side, tok_step_b, m_l, step_m, dev, origin=orig_b)
                f_g = (pa @ f_src.float() @ pa.T).permute(1, 2, 0).reshape(1, m_l * m_l, 128)
                t_2d = t_map.reshape(side, side, -1).permute(2, 0, 1)
                t_g = (pb_mat @ t_2d @ pb_mat.T).permute(1, 2, 0).reshape(m_l * m_l, -1)
                t_g = F.layer_norm(t_g, (t_g.size(-1),))
                sc_v = _scale_vec(step_m, a.pitch).to(dev)[None]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=net.encoder.amp):
                    q_f = net.head.encode_query_batch(
                        src_desc[None],
                        src_vis[None],
                        dst_desc[None],
                        per_band=False,
                        role_idx=role_idx,
                        dt=dt_v[None],
                        scale_feat=sc_v,
                        comp_override=comp[None],
                    )
                    pred_f = net.head.predict_latent(f_g, q_f, level=lv_idx)[0].float()
                err = F.smooth_l1_loss(pred_f, t_g, reduction="none").mean(-1)
                w_l = ok_l.flatten().float()
                f_losses.append((err * w_l).sum() / w_l.sum().clamp_min(1.0))

    loss_x = torch.stack(x_losses).mean() if x_losses else None
    loss_f = torch.stack(f_losses).mean() if f_losses else None
    return loss_x, loss_f

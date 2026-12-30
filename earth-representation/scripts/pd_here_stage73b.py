"""Stage 73B: Faithful, clean Stage 73 realization (zero patchwork).

Combines:
1. Proven new_73 dual-path physical-condition + local-content entry + FiLM + Swin-B-22K;
2. Base-9 style 4-level shared multi-scale reconstruction (fine 224x224 from C0-C3 +
   0.5 * deep 56x56 from C2+C3 via 4x4 sub-grid readout; direct physical targets, no vis_offset);
3. Same-sensor live dynamic EMA feature prediction (C2 & C3, 16x16 masking unchanged);
4. Optional Stage 73 Section 3-4 local response R_s + bidirectional footprint response y_b
   (target as supervision only, full end-to-end backprop, zero detach cage / anchor).
"""

from __future__ import annotations

import math
from copy import deepcopy

import torch
import torch.nn.functional as F
from pd_here_stage73.entry import metadata, normalize
from pd_here_stage73.geometry import grid, integrate, project, relation
from pd_here_stage73.model import Encoder, zero
from pd_here_stage73.objective import (
    _batched_response_groups,
    read,
    robust,
    time_features,
)
from torch import nn

SIDES = (56, 28, 14, 7)
# Gate 0A verified qualified pools & window sizes for local signed correlation rho_ab.
QUALIFIED_RHO_K = {
    "gold": 7,
    "s2_naip": 7,
    "sync_th": 7,
    "s2_landsat": 9,
}


class Predictor73B(nn.Module):
    def __init__(
        self,
        pretrained=True,
        amp="bf16",
        enable_y=False,
        enable_rho=False,
        enable_reinject=False,
        s=0.15,
        drop=0.1,
    ):
        super().__init__()
        self.use_encoder_r = bool(enable_rho or enable_reinject)
        self.encoder = Encoder(
            pretrained=pretrained,
            entry_mode="new_73",
            rs_mode="c2_c1" if self.use_encoder_r else "c2_only",
            enable_reinject=bool(enable_reinject),
            s=s,
            drop=drop,
        )
        if not self.use_encoder_r:
            # Unused legacy 73A R head inside Encoder: freeze so optimizer does not touch it.
            self.encoder.G.requires_grad_(False)
        self.teacher = deepcopy(self.encoder).eval().requires_grad_(False)
        self.encoder.amp = amp == "bf16"
        self.enable_y = bool(enable_y)
        self.enable_rho = bool(enable_rho)

        # Base-9 style 4-level shared multi-scale decoder (fine 224x224 + deep 56x56 4x4 sub-grid).
        self.projs = nn.ModuleList(nn.Linear(d, 128) for d in (128, 256, 512, 1024))
        self.fuse_fine = nn.Sequential(nn.Conv2d(512, 256, 1), nn.GELU())
        self.refine = nn.Conv2d(256, 256, 3, padding=1)
        self.refine_scale = nn.Parameter(torch.full((1, 256, 1, 1), 1e-4))
        self.fuse_coarse = nn.Sequential(nn.Conv2d(256, 256, 1), nn.GELU())
        self.patch_w = nn.Linear(20, 16 * 256)
        self.patch_b = nn.Linear(20, 16)

        # Same-sensor live dynamic EMA feature predictors on C2 (512) & C3 (1024).
        self.jepa_c2 = nn.Sequential(
            nn.Linear(512 + 20, 512), nn.GELU(), nn.Linear(512, 512)
        )
        self.jepa_c3 = nn.Sequential(
            nn.Linear(1024 + 20, 1024), nn.GELU(), nn.Linear(1024, 1024)
        )

        # Stage 73 Section 3-4 local response representation R_s + target response y_b + local relation rho_ab.
        if self.enable_y:
            self.rs_head = (
                None
                if self.use_encoder_r
                else nn.Sequential(nn.Linear(256 + 128, 128), nn.GELU(), nn.LayerNorm(128))
            )
            self.y = nn.Linear(20, 129)
            self.time = zero(nn.Linear(7, 129))
        else:
            self.rs_head = None
            self.y = None
            self.time = None

        self.rho = nn.Linear(48, 129) if self.enable_rho else None

        for root in (
            self.projs,
            self.fuse_fine,
            self.refine,
            self.fuse_coarse,
            self.patch_w,
            self.patch_b,
            self.jepa_c2,
            self.jepa_c3,
            self.rs_head,
            self.y,
            self.rho,
        ):
            if root is None:
                continue
            for layer in root.modules():
                if isinstance(layer, (nn.Linear, nn.Conv2d)):
                    nn.init.trunc_normal_(layer.weight, std=0.02)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)

        self.register_buffer("s_refl", torch.tensor(float(s)))

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    @torch.no_grad()
    def ema(self, progress):
        m = 0.996 + 0.002 * (1 - math.cos(math.pi * min(1.0, max(0.0, progress))))
        torch._foreach_lerp_(
            list(self.teacher.parameters()), list(self.encoder.parameters()), 1 - m
        )
        return m

    def fields(self, levels):
        n = len(levels[0])
        p_maps = [
            proj(lv).transpose(1, 2).reshape(n, 128, s, s)
            for proj, lv, s in zip(self.projs, levels, SIDES, strict=True)
        ]
        ups = [p_maps[0]] + [
            F.interpolate(m, size=56, mode="bilinear", align_corners=False)
            for m in p_maps[1:]
        ]
        fine = self.fuse_fine(torch.cat(ups, dim=1))
        fine = fine + self.refine(fine) * self.refine_scale.to(fine.dtype)
        fine_tok = fine.flatten(2).transpose(1, 2)  # [N, 3136, 256]

        m3_14 = F.interpolate(p_maps[3], size=14, mode="bilinear", align_corners=False)
        deep = self.fuse_coarse(torch.cat((p_maps[2], m3_14), dim=1))
        deep_tok = deep.flatten(2).transpose(1, 2)  # [N, 196, 256]
        return fine_tok, deep_tok, p_maps[1]

    def decode_grid(self, field_tok, c):
        # field_tok: [N, L, 256], c: [N, B, 20] -> [N, L, B, 16]
        w = self.patch_w(c).unflatten(-1, (16, 256))
        b = self.patch_b(c)
        return torch.einsum("nld,nbpd->nlbp", field_tok, w) + b[:, None, :, :]

    def response_field(self, levels):
        n = len(levels[0])
        m1 = self.projs[1](levels[1]).transpose(1, 2).reshape(n, 128, 28, 28)
        m2 = self.projs[2](levels[2]).transpose(1, 2).reshape(n, 128, 14, 14)
        m3 = F.interpolate(
            self.projs[3](levels[3]).transpose(1, 2).reshape(n, 128, 7, 7),
            size=14,
            mode="bilinear",
            align_corners=False,
        )
        deep = self.fuse_coarse(torch.cat((m2, m3), dim=1)).flatten(2).transpose(1, 2)
        c1_align = F.avg_pool2d(m1, 2, 2).flatten(2).transpose(1, 2)
        return self.rs_head(torch.cat((deep, 0.1 * c1_align), dim=-1))


def reconstruction_losses(net: Predictor73B, b, levels):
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
    dn = c[:, None, :, 13, None].bool()

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=net.encoder.amp):
        fine_tok, deep_tok, _ = net.fields(levels)
        pred_fine = net.decode_grid(fine_tok, c).float()  # [N, 3136, B, 16]
        pred_deep = net.decode_grid(deep_tok, c).float()  # [N, 196, B, 16]

    # Fine (224x224) reconstruction loss (direct physical values, no vis_offset).
    fine_terms = []
    for hidden in (q & b.hole & ~b.drop, q & b.drop):
        fine_terms.append(robust(pred_fine, y, hidden & ~dn))
        for dim in (-1, -2):
            m = hidden.unflatten(-1, (4, 4))
            edge = m.narrow(dim, 0, 3) & m.narrow(dim, 1, 3)

            def diff(t, dim=dim):
                return t.unflatten(-1, (4, 4)).diff(dim=dim)

            fine_terms.append(0.05 * robust(diff(pred_fine), diff(y), edge))
    loss_fine = sum(fine_terms)

    # Deep (56x56 = 14x14 tokens x 4x4 sub-grid) spatial reconstruction loss from C2+C3 ONLY!
    n, _, nb, _ = y.shape
    deep_terms = []
    for hidden in (q & b.hole & ~b.drop, q & b.drop):
        hf = hidden.float()  # [N, 3136, B, 16]
        cnt = hf.sum(-1)  # [N, 3136, B]
        y_patch = (y * hf).sum(-1) / cnt.clamp_min(1.0)  # [N, 3136, B]
        cov = cnt / 16.0  # fraction of valid hidden pixels in each 4x4 patch
        # Reorder 56x56 patches into (14x14) tokens x (4x4) sub-cells -> [N, 196, B, 16]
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

            def diff_sub(t, dim=dim):
                return t.unflatten(-1, (4, 4)).diff(dim=dim)

            deep_terms.append(0.05 * robust(diff_sub(pred_deep), diff_sub(y_sub), edge))
    loss_deep = sum(deep_terms)
    return loss_fine, loss_deep


def jepa_loss(net: Predictor73B, b, levels):
    """Same-sensor live dynamic EMA feature prediction on C2 (14x14) and C3 (7x7)."""
    c = getattr(b, "meta_c", None)
    if c is None:
        c = metadata(b.layouts, b.x.device)
    with (
        torch.no_grad(),
        torch.autocast("cuda", dtype=torch.bfloat16, enabled=net.encoder.amp),
    ):
        teacher = net.teacher.pyramid(b.x, b.q, b.layouts, depth=4, prepared=None)[0]

    # Band-drop conditioning delta: average target band metadata minus visible band metadata.
    valid_b = b.q.any((1, 3)).float()  # [N, B]
    seen_b = b.visible.any((1, 3)).float()  # [N, B]
    c_full = (c * valid_b[..., None]).sum(1) / valid_b.sum(1, True).clamp_min(1.0)
    c_seen = (c * seen_b[..., None]).sum(1) / seen_b.sum(1, True).clamp_min(1.0)
    delta = (c_full - c_seen).float()  # [N, 20]
    has_drop = (b.q & b.drop).flatten(1).any(1)  # [N]

    # Full valid & visible spatial support at 56x56 patch resolution -> pool to 14x14 and 7x7.
    full_56 = b.q.any(2).float().mean(-1).view(len(b.x), 1, 56, 56)
    vis_56 = b.visible.any(2).float().mean(-1).view(len(b.x), 1, 56, 56)

    terms = []
    counts = []
    for lv_idx, pred_head, pool_k in ((2, net.jepa_c2, 4), (3, net.jepa_c3, 8)):
        full_sup = F.avg_pool2d(full_56, pool_k, pool_k).flatten(1)  # [N, L]
        vis_sup = F.avg_pool2d(vis_56, pool_k, pool_k).flatten(1)  # [N, L]
        # Valid fully-hidden spatial cells OR valid cells in spectral-drop views
        w = full_sup * ((vis_sup == 0) | has_drop[:, None]).float()
        has_w = w.sum(1) > 0
        if not has_w.any():
            continue
        stu = levels[lv_idx]
        d_exp = delta[:, None, :].expand(-1, stu.size(1), -1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=net.encoder.amp):
            forecast = pred_head(torch.cat((stu, d_exp), dim=-1)).float()
        tgt = F.layer_norm(teacher[lv_idx].float(), (teacher[lv_idx].size(-1),))
        err = F.smooth_l1_loss(forecast, tgt, reduction="none").mean(-1)  # [N, L]
        per_scene = (err * w).sum(1) / w.sum(1).clamp_min(1e-6)
        terms.append((per_scene * has_w.float()).sum() / has_w.float().sum().clamp_min(1.0))
        counts.append(1.0)
    if not terms:
        return levels[2].new_zeros(())
    return sum(terms) / len(terms)


def _local_rho_pair(net: Predictor73B, r_i, a, b, vis_bands, k: int):
    m, s = grid(a, b)
    if m < max(10, k):
        return None
    ia = vis_bands.nonzero().flatten().tolist()[:2]
    if not ia:
        return None
    pairs = [(i, j) for i in ia for j in range(min(4, len(b.bands)))]
    u, v = map(list, zip(*pairs))
    rho, ok, *_ = relation(
        integrate(a, m, s, channels=u, device=r_i.device),
        integrate(b, m, s, channels=v, device=r_i.device),
        k=k,
    )
    if not ok.any():
        return None
    c = torch.cat(
        (
            metadata([a.bands], r_i.device)[0, u],
            metadata([b.bands], r_i.device)[0, v],
            time_features(a, b, r_i).expand(len(u), -1),
            r_i.new_full((len(u), 1), math.log(k * s)),
        ),
        -1,
    )
    z = F.avg_pool2d(project(r_i, a, m, s).permute(2, 0, 1), k, 1).permute(1, 2, 0)
    return robust(read(z, net.rho(c)).tanh().movedim(-1, 0), rho, ok)


def response_and_rho_full(net: Predictor73B, pair_pkg, pool_key: str | None = None):
    """Stage 73 Section 3-4 target response y_b + optional qualified-pool local relation rho_ab."""
    pb = pair_pkg.batch
    levels, enc_r, _ = net.encoder.pyramid(
        pb.x, pb.visible, pb.layouts, depth=4, prepared=pb.entry_prep, aux=False
    )
    if net.use_encoder_r:
        rs = enc_r.float()
    else:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=net.encoder.amp):
            rs = net.response_field(levels).float()
    loss_y = _batched_response_groups(net, rs, pb.resp_targets)

    loss_rho = None
    if net.rho is not None and pool_key in QUALIFIED_RHO_K:
        k = QUALIFIED_RHO_K[pool_key]
        terms = []
        n_left = len(pair_pkg.left)
        for i, (a, b) in enumerate(zip(pair_pkg.left, pair_pkg.right)):
            t_ab = _local_rho_pair(net, rs[i], a, b, pb.visible[i].any((0, 2)), k)
            if t_ab is not None:
                terms.append(t_ab)
            if pair_pkg.both:
                t_ba = _local_rho_pair(
                    net, rs[n_left + i], b, a, pb.visible[n_left + i].any((0, 2)), k
                )
                if t_ba is not None:
                    terms.append(t_ba)
        if terms:
            loss_rho = torch.stack(terms).mean()
    return loss_y, loss_rho


def response_loss_full(net: Predictor73B, pair_pkg):
    return response_and_rho_full(net, pair_pkg, pool_key=None)[0]

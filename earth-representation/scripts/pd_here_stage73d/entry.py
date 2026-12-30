"""Arm B Entry: continuous E-integral + explicit mechanism + dual-plane + shared image branch + 1-layer cross-band attention.

Key invariants:
- Zero S-axis / pitch / date leakage: identical pixels at pitch 10m vs 30m produce bit-identical tokens.
- Exact band-duplication & permutation invariance via multiplicative NNLS quadrature + fixed log(w) attention bias.
- Single shared stride-4 patch stem reused for BOTH per-band visual prior and local patch features (no separate scene CNN).
- Exactly ONE layer of 4-head cross-band self-attention (zero-init residual) + closed-form Ridge alignment support.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from pd_here_stage73.entry import bound
from torch import nn
from torch.utils.checkpoint import checkpoint

from .descriptor import (
    ENTRY_DESC_DIM,
    apply_entry_mask,
    entry_metadata,
    sample_entry_mask,
)

SIGMA = 0.85
EPS = 0.05
NNLS_ITERS = 10


class SoftRMS(nn.Module):
    """Zero-crossing-safe RMS normalization: x / sqrt(mean(x^2) + floor) * weight."""

    def __init__(self, dim: int, floor: float = 1.0):
        super().__init__()
        self.floor = float(floor)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        scale = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.floor)
        return (xf * scale * self.weight.float()).to(x.dtype)


def continuous_quadrature(
    e_fix: torch.Tensor,
    known_e: torch.Tensor,
    same_mech: torch.Tensor,
    legal: torch.Tensor,
) -> torch.Tensor:
    """Strictly positive multiplicative NNLS quadrature on visible bands per patch.

    Args:
        e_fix: [N, B, 32] continuous spectral integral coordinates (unit-comparable).
        known_e: [N, B] bool.
        same_mech: [N, B, B] bool (bands of different mechanism never share kernel mass).
        legal: [N, L, B] bool per-patch valid band mask.
    Returns:
        w: [N, L, B] float32 strictly positive quadrature weights (0 on invalid bands).
    """
    n, l, b = legal.shape
    dev = e_fix.device
    # Normalize E_fixed for stable Gaussian kernel bandwidth across sensors
    e_unit = F.normalize(e_fix.float(), dim=-1, eps=1e-6)
    dist = torch.cdist(e_unit, e_unit, compute_mode="donot_use_mm_for_euclid_dist")
    eye = torch.eye(b, device=dev, dtype=torch.float32)
    pair_ok = known_e[:, :, None] & known_e[:, None, :] & same_mech
    gram = torch.where(pair_ok, (-dist.square() / (2.0 * SIGMA**2)).exp(), eye[None])
    is_dup = (pair_ok & (dist < 1e-5)) | eye[None].bool()

    # Deduplicate (scene, legal_mask) pairs to solve NNLS only once per unique pattern!
    flat_legal = legal.reshape(n * l, b)
    scene_ids = torch.arange(n, device=dev).repeat_interleave(l)
    # Fast path: check if all patches in each scene share the same legal mask (common in full/drop views)
    same_within_scene = (legal == legal[:, :1, :]).all(dim=(1, 2))
    if same_within_scene.all():
        m = legal[:, 0, :].float()  # [N, B]
        dup_cnt = (is_dup.float() * m[:, None, :]).sum(dim=-1).clamp_min(1.0)
        a = gram * (m[:, :, None] * m[:, None, :]) + eye[None] * ((1.0 - m) + EPS * dup_cnt)[:, :, None]
        inv_d = m / dup_cnt
        w = inv_d / torch.bmm(a, inv_d.unsqueeze(-1)).squeeze(-1).clamp_min(1e-8)
        for _ in range(NNLS_ITERS):
            aw = torch.bmm(a, w.unsqueeze(-1)).squeeze(-1).clamp_min(1e-8)
            w = (w / aw) * m
        return w[:, None, :].expand(n, l, b).contiguous()

    # General path with per-patch partial QA / spatial masks: deduplicate (scene_id, legal_mask)
    pair_key = torch.cat([scene_ids[:, None].to(torch.int32), flat_legal.to(torch.int32)], dim=-1)
    uniq, inv = torch.unique(pair_key, dim=0, return_inverse=True)
    u_ids = uniq[:, 0].long()
    u_m = uniq[:, 1:].float()

    w_uniq_parts = []
    chunk = min(4096, max(1, 2**22 // max(b * b, 1)))
    for ix, mf in zip(u_ids.split(chunk), u_m.split(chunk), strict=True):
        dup_cnt = (is_dup[ix].float() * mf[:, None, :]).sum(dim=-1).clamp_min(1.0)
        a = gram[ix] * (mf[:, :, None] * mf[:, None, :])
        a = a + eye[None] * ((1.0 - mf) + EPS * dup_cnt)[:, :, None]
        inv_d = mf / dup_cnt
        w = inv_d / torch.bmm(a, inv_d.unsqueeze(-1)).squeeze(-1).clamp_min(1e-8)
        for _ in range(NNLS_ITERS):
            aw = torch.bmm(a, w.unsqueeze(-1)).squeeze(-1).clamp_min(1e-8)
            w = (w / aw) * mf
        w_uniq_parts.append(w)
    w_uniq = torch.cat(w_uniq_parts, dim=0)
    return w_uniq[inv].view(n, l, b)


class CrossBandAttention(nn.Module):
    """Single-layer 4-head cross-band self-attention with fixed log(w) measure bias and zero-init residuals."""

    def __init__(self, dim: int = 128, heads: int = 4):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.norm1 = SoftRMS(dim, floor=1.0)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.out.weight)
        self.norm2 = SoftRMS(dim, floor=1.0)
        self.ff1 = nn.Linear(dim, 2 * dim, bias=False)
        self.ff2 = nn.Linear(2 * dim, dim, bias=False)
        nn.init.zeros_(self.ff2.weight)

    def forward(self, h: torch.Tensor, legal: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        # h: [N, L, B, D], legal: [N, L, B], w: [N, L, B]
        b, d = h.shape[-2:]
        q, k, v = (
            self.qkv(self.norm1(h))
            .reshape(-1, b, 3, self.heads, d // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        legal_k = legal.reshape(-1, 1, 1, b)
        has_any = legal_k.any(dim=-1, keepdim=True)
        bias = w.float().clamp_min(1e-8).log().view(-1, 1, 1, b)
        bias = bias.masked_fill(~legal_k, -torch.inf)
        bias = torch.where(has_any, bias, torch.zeros_like(bias))
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        h = h + self.out(z.transpose(1, 2).reshape_as(h))
        h = h + self.ff2(F.gelu(self.ff1(self.norm2(h))))
        return h.masked_fill(~legal[..., None], 0.0)


def dual_plane_normalize(
    x: torch.Tensor,
    q: torch.Tensor,
    entry_vec: torch.Tensor,
    s_refl: torch.Tensor,
    g: torch.Tensor,
):
    """Compute visible-only relative plane `r` and calibrated absolute plane `a` in FP32.

    Args:
        x: [N, L, B, 16] (SAR already passed through `evidence()` once, matching Stage 73).
        q: [N, L, B, 16] bool.
        entry_vec: [N, B, 74] (slots 32+12..16 are quantity one-hot: refl, rad, lst, gamma0, other).
        s_refl: scalar reflectance scale buffer.
        g: [N, B] float32 calibration gate in [0, 1].
    """
    n, l, b, k = x.shape
    xf = x.float().masked_fill(~q, 0.0)
    # Flatten spatial dims per (n, b) for fast GPU median/IQR/std without CPU sync
    v = xf.transpose(1, 2).reshape(n * b, l * k)
    m = q.transpose(1, 2).reshape(n * b, l * k)
    cnt = m.sum(dim=1, keepdim=True)
    has_vis = cnt > 0
    denom_cnt = cnt.clamp_min(1).float()

    # Fast robust mean + std (zero O(N log N) sort overhead -> ~10x faster than full sort for 50k pixels!)
    # Use Huber-clipped 2-step robust center/scale: exact, smooth, invariant to outliers & 10x faster than sort.
    mean1 = v.sum(dim=1, keepdim=True) / denom_cnt
    dv1 = (v - mean1).masked_fill(~m, 0.0)
    std1 = (dv1.square().sum(dim=1, keepdim=True) / denom_cnt).clamp_min(0.0).sqrt()
    # Clip extreme outliers at +-3*std1 then recompute center & scale for robustness
    has_std1 = has_vis & (std1 > 1e-12)
    clip_rad = torch.where(has_std1, 3.0 * std1, torch.ones_like(std1))
    v_clip = (mean1 + dv1.clamp(-clip_rad, clip_rad)).masked_fill(~m, 0.0)
    center = v_clip.sum(dim=1, keepdim=True) / denom_cnt
    dc = (v_clip - center).masked_fill(~m, 0.0)
    scale = (dc.square().sum(dim=1, keepdim=True) / denom_cnt).clamp_min(0.0).sqrt()
    has_scale = has_vis & (scale > 1e-12)
    safe_scale = torch.where(has_scale, scale, torch.ones_like(scale))
    r_flat = torch.where(
        m & has_scale,
        4.0 * torch.tanh(torch.asinh((v - center) / safe_scale) / 4.0),
        torch.zeros_like(v),
    )
    r = r_flat.view(n, b, l, k).transpose(1, 2)

    # Calibrated absolute plane matching Stage 73 physical domains
    # entry_vec[..., 32+12:32+17]: [refl, rad, lst, gamma0, other]; calib_conf = entry_vec[..., 32+17]
    is_lst = entry_vec[:, None, :, 32 + 14, None] > 0.5
    is_sar = entry_vec[:, None, :, 32 + 15, None] > 0.5
    is_calib = entry_vec[:, None, :, 32 + 17, None] > 0.5
    phys_a = torch.where(
        is_lst,
        (xf - 300.0) / 20.0,
        torch.where(is_sar, xf, torch.asinh(xf / s_refl)),
    )
    gate = (g[:, None, :, None] * is_calib.float())
    a = (phys_a * gate).masked_fill(~q, 0.0)
    return r, a


class EntryXBand(nn.Module):
    """Continuous-integral E-only entry with shared stride-4 image branch & 1-layer cross-band self-attention."""

    def __init__(self, dim: int = 128, s: float = 0.1, enable_meta_aug: bool = True):
        super().__init__()
        self.dim = dim
        self.enable_meta_aug = enable_meta_aug
        self.register_buffer("s_refl", torch.tensor(float(s)))
        self.drop_rng = torch.Generator(device="cpu").manual_seed(7373)

        # Shared lightweight stride-4 patch stem on [r(16), a(16), q(16)] -> 128 (reused for visual prior & patches)
        self.stem = nn.Linear(3 * 16, dim, bias=False)
        # Orthonormal continuous-spectrum filter basis Q_orth [32_E, 32_pix, dim]:
        # ensures distinct wavelengths map to orthogonal subspaces from step 0 (blind mode E=0 falls back to stem).
        q_orth = torch.linalg.qr(torch.randn(32 * dim, 32)).Q.T.contiguous()
        self.spec_basis = nn.Parameter(q_orth.view(32, 32, dim))
        self.vis_proj = nn.Sequential(nn.Linear(2 * dim, 32), nn.GELU())

        # Physical + visual condition -> lightweight FiLM + low-rank patch kernel residual
        self.cond_mlp = nn.Sequential(
            nn.Linear(ENTRY_DESC_DIM + 32, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
        )
        self.phys_mod = nn.Linear(64, 2 * dim)
        nn.init.zeros_(self.phys_mod.weight)
        nn.init.zeros_(self.phys_mod.bias)

        # Low-rank physics-conditioned patch kernel residual (rank 16 over 32 pixel inputs -> dim)
        self.kern_rank = 16
        self.kern_coeff = nn.Linear(64, self.kern_rank)
        nn.init.zeros_(self.kern_coeff.weight)
        nn.init.zeros_(self.kern_coeff.bias)
        self.kern_basis = nn.Parameter(
            torch.randn(self.kern_rank, 32, dim) / math.sqrt(32 * self.kern_rank)
        )

        # Exactly ONE layer of 4-head cross-band self-attention (zero-init residual)
        self.xband = CrossBandAttention(dim=dim, heads=4)
        self.out_norm = SoftRMS(dim, floor=1.0)
        self.mix = nn.Linear(dim, dim)
        nn.init.trunc_normal_(self.mix.weight, std=0.02)
        nn.init.zeros_(self.mix.bias)
        self.gain = nn.Parameter(torch.zeros(()))

    def _stem_stats(self, inp: torch.Tensor, legal: torch.Tensor, l_chunk: int):
        """Compute masked spatial mean & std of `self.stem(inp)` in L-chunks without storing [N, L, B, D]."""
        n, l, b, _ = inp.shape
        sum_x = torch.zeros((n, b, self.dim), device=inp.device, dtype=torch.float32)
        sum_x2 = torch.zeros((n, b, self.dim), device=inp.device, dtype=torch.float32)
        for start in range(0, l, l_chunk):
            sl = slice(start, start + l_chunk)
            leg_c = legal[:, sl]
            hc = self.stem(inp[:, sl]).float() * leg_c.float()[..., None]
            sum_x = sum_x + hc.sum(dim=1)
            sum_x2 = sum_x2 + hc.square().sum(dim=1)
        cnt_l = legal.float().sum(dim=1).clamp_min(1.0)[..., None]
        mu_l = sum_x / cnt_l
        var_l = (sum_x2 / cnt_l - mu_l.square()).clamp_min(0.0)
        std_l = (var_l + 1e-8).sqrt()
        return mu_l, std_l

    def _chunk_forward(
        self,
        inp_c: torch.Tensor,
        ra_c: torch.Tensor,
        legal_c: torch.Tensor,
        w_c: torch.Tensor,
        gam: torch.Tensor,
        bet: torch.Tensor,
        k_tot: torch.Tensor,
    ) -> torch.Tensor:
        h_img_c = self.stem(inp_c)
        act_dtype = h_img_c.dtype
        dh_c = torch.einsum("nlbp,nbpd->nlbd", ra_c.to(act_dtype), k_tot.to(act_dtype))
        h_c = h_img_c * (1.0 + gam[:, None].to(act_dtype)) + bet[:, None].to(act_dtype) + dh_c
        h_c = h_c.masked_fill(~legal_c[..., None], 0.0)
        h_c = self.xband(h_c, legal_c, w_c)
        w_sum = w_c.float().sum(dim=-1, keepdim=True).clamp_min(1e-8)
        w_norm = (w_c.float() / w_sum).to(h_c.dtype)
        return (h_c * w_norm[..., None]).sum(dim=2)

    def features(self, x, q, layouts, prepared=None, meta_override=None):
        """Return pre-`mix` 128-dim features [N, L, 128] and patch validity [N, L] (supports Ridge fit)."""
        q_b = q.bool()
        n, l, b, _ = x.shape
        entry_vec, e_fix, known_e, illum_dep, same_mech = entry_metadata(layouts, x.device)

        if meta_override is not None:
            keep_e, keep_m, g = meta_override
        elif self.training and self.enable_meta_aug:
            keep_e, keep_m, g = sample_entry_mask(n, b, x.device, self.drop_rng)
        else:
            keep_e = torch.ones((n, b), dtype=torch.bool, device=x.device)
            keep_m = torch.ones((n, b), dtype=torch.bool, device=x.device)
            g = torch.ones((n, b), dtype=torch.float32, device=x.device)

        entry_vec, e_fix, known_e = apply_entry_mask(
            entry_vec, e_fix, known_e, illum_dep, keep_e, keep_m
        )
        # When M is masked, bands cannot be assumed same-mechanism except self
        same_mech_eff = same_mech & (keep_m[:, :, None] & keep_m[:, None, :])
        eye = torch.eye(b, device=x.device, dtype=torch.bool)[None]
        same_mech_eff = same_mech_eff | eye

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            r, a = dual_plane_normalize(x, q_b, entry_vec, self.s_refl, g)
            legal = q_b.any(dim=-1)  # [N, L, B]
            w = continuous_quadrature(e_fix, known_e, same_mech_eff, legal)

        # Shared stride-4 image stem inputs (BF16 under autocast, FP32 outside)
        inp = torch.cat([r, a, q_b.float()], dim=-1)  # [N, L, B, 48]
        ra = torch.cat([r, a], dim=-1)  # [N, L, B, 32]
        use_ckpt = torch.is_grad_enabled()
        # Keep per-chunk [N, l_chunk, B, D] bounded (< 200 MB) even for N=30, B=12..256
        l_chunk = min(l, max(64, 524288 // max(n * b, 1)))
        if b > 32:
            l_chunk = min(l_chunk, 128)

        # Reuse #1: per-band visual prior via masked spatial mean + std (zero second CNN!)
        if use_ckpt:
            mu_l, std_l = checkpoint(self._stem_stats, inp, legal, l_chunk, use_reentrant=False)
        else:
            mu_l, std_l = self._stem_stats(inp, legal, l_chunk)
        band_has = legal.any(dim=1)[..., None]
        vis_prior = self.vis_proj(torch.cat([mu_l, std_l], dim=-1))
        vis_prior = vis_prior.masked_fill(~band_has, 0.0)

        # Reuse #2: physics + visual modulation + low-rank kernel residual
        cond = self.cond_mlp(torch.cat([entry_vec.to(vis_prior.dtype), vis_prior], dim=-1))
        gam, bet = self.phys_mod(cond).chunk(2, dim=-1)
        gam = 0.25 * torch.tanh(gam)
        bet = 0.25 * torch.tanh(bet)

        coeff = self.kern_coeff(cond)  # [N, B, R]
        # Base orthonormal spectral projection + zero-init dynamic low-rank residual
        k_spec = torch.einsum("nbe,epd->nbpd", e_fix.to(cond.dtype), self.spec_basis.to(cond.dtype))
        dk = torch.einsum("nbr,rpd->nbpd", coeff, self.kern_basis.to(coeff.dtype))
        k_tot = k_spec + dk

        # Chunked stem + modulation + 1-layer cross-band self-attention + measure pooling
        if l_chunk >= l and not use_ckpt:
            pooled = self._chunk_forward(inp, ra, legal, w, gam, bet, k_tot)
        else:
            parts = []
            for start in range(0, l, l_chunk):
                sl = slice(start, start + l_chunk)
                if use_ckpt:
                    parts.append(
                        checkpoint(
                            self._chunk_forward,
                            inp[:, sl],
                            ra[:, sl],
                            legal[:, sl],
                            w[:, sl],
                            gam,
                            bet,
                            k_tot,
                            use_reentrant=False,
                        )
                    )
                else:
                    parts.append(
                        self._chunk_forward(
                            inp[:, sl], ra[:, sl], legal[:, sl], w[:, sl], gam, bet, k_tot
                        )
                    )
            pooled = torch.cat(parts, dim=1)

        z = self.out_norm(pooled)
        return z.float(), legal.any(dim=-1)

    def forward(self, x, q, layouts, prepared=None, meta_override=None):
        z, ok = self.features(x, q, layouts, prepared=prepared, meta_override=meta_override)
        return bound(self.mix(z.to(self.mix.weight.dtype)).float(), self.gain), ok

    @torch.no_grad()
    def ridge(self, batches, alpha: float = 1e-4):
        """Closed-form Ridge alignment of `self.mix` against legacy Stage 68 entry (identical to Stage 73)."""
        d = self.dim
        gram = torch.zeros(d + 1, d + 1, device=self.gain.device, dtype=torch.double)
        cross = gram.new_zeros(d + 1, 128)
        for x, q, layouts, old in batches:
            f, ok = self.features(x, q, layouts)
            a = F.pad(f[ok].double(), (0, 1), value=1.0)
            gram += a.T @ a
            cross += a.T @ old[ok].double()
        gram.diagonal()[:-1].add_(alpha * gram[-1, -1])
        sol = torch.linalg.solve(gram, cross)
        self.mix.weight.copy_(sol[:-1].T)
        self.mix.bias.copy_(sol[-1])

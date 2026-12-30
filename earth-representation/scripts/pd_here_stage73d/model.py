"""Stage 73D Encoder, Lightweight 128-dim Top-Down FPN, and Unified Conditional Predictor."""

from __future__ import annotations

import math
from copy import deepcopy

import torch
import torch.nn.functional as F
from pd_here_stage68.data import evidence
from pd_here_stage68.model import State
from pd_here_stage73.entry import Entry as Stage73Entry
from pd_here_stage73.entry import bound
from pd_here_vnext.backbone import Encoder as Swin
from torch import nn

from . import ARMS
from .descriptor import QUERY_BAND_DIM
from .entry import EntryXBand

LEVEL_DIMS = (128, 256, 512, 1024)
SIDES = (56, 28, 14, 7)


class Encoder(Swin):
    """Clean Swin-Base-22K single-source encoder (no G/side/reinject/FiLM).

    `entry_mode`:
      - "s73_entry": Arm A (original Stage 73 Entry)
      - "xband_entry": Arm B (new continuous-integral + shared stem + 1-layer cross-band attention Entry)
    """

    def __init__(self, pretrained=False, entry_mode="xband_entry", s=0.1, drop=0.1):
        if entry_mode not in ARMS:
            raise ValueError(f"Unknown entry_mode: {entry_mode}")
        super().__init__(pretrained)
        del self.fusion
        self.amp = False
        self.shallow = False
        self.config = {"entry_mode": entry_mode, "s": float(s), "drop": float(drop)}
        with torch.random.fork_rng(devices=[]):
            if entry_mode == "s73_entry":
                self.entry = Stage73Entry(s=s, drop=drop)
            else:
                self.entry = EntryXBand(dim=128, s=s, enable_meta_aug=True)
        nn.init.normal_(self.mask, std=0.02)

    def tokens(self, x, q, layouts, prepared=None):
        if self.config["entry_mode"] == "s73_entry":
            z, ok, _ = self.entry(x, q, layouts, prepared=prepared)
        else:
            z, ok = self.entry(x, q, layouts, prepared=prepared)
        mask = bound(self.mask, self.entry.gain)
        return torch.where(ok[..., None], z, mask).view(len(x), 56, 56, 128)

    def pyramid(self, x, q, layouts, depth=4, prepared=None, pitch=None):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp and self.config["entry_mode"] == "xband_entry"):
            h = self.tokens(x, q, layouts, prepared=prepared)
        h = h.float()
        levels = []
        for i in range(depth):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                h = self.layers[i](h)
            h = h.float()
            levels.append(self.exits[i](h.flatten(1, 2)))
        if self.shallow:
            levels[2:] = [torch.zeros_like(y) for y in levels[2:]]
        return levels, None, None

    def forward(self, v):
        v = evidence(v)
        x, q = [z.to(self.mask.device) for z in v.packed()]
        levels = self.pyramid(x, q, (v.bands,))[0]
        w = q.any(2).float().mean(-1).view(1, 1, 56, 56)
        return State(v, levels, [F.avg_pool2d(w, 2**i).flatten() for i in range(4)])


class _DSConv(nn.Module):
    """Lightweight depthwise-separable 3x3 refinement block."""

    def __init__(self, dim: int):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.pw = nn.Conv2d(dim, dim, kernel_size=1)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pw(self.act(self.dw(x)))


class LightFPN(nn.Module):
    """Training-only 128-dim top-down FPN.

    Strict anti-shortcut property:
      P3 <- C3 only
      P2 <- C2 + up(P3)  (zero C0/C1)
      P1 <- C1 + up(P2)  (zero C0)
      P0 <- C0 + up(P1)
    """

    def __init__(self, level_dims=LEVEL_DIMS, dim: int = 128):
        super().__init__()
        self.dim = dim
        self.norms = nn.ModuleList(
            nn.LayerNorm(d, elementwise_affine=False) for d in level_dims
        )
        self.laterals = nn.ModuleList(nn.Conv2d(d, dim, kernel_size=1) for d in level_dims)
        self.refines = nn.ModuleList(_DSConv(dim) for _ in range(3))

    def forward(self, levels):
        n = levels[0].shape[0]
        lats = []
        for lv, norm, lat, side in zip(levels, self.norms, self.laterals, SIDES, strict=True):
            x = norm(lv).transpose(1, 2).reshape(n, -1, side, side)
            lats.append(lat(x))
        p3 = lats[3]
        p2 = self.refines[2](lats[2] + F.interpolate(p3, size=14, mode="bilinear", align_corners=False))
        p1 = self.refines[1](lats[1] + F.interpolate(p2, size=28, mode="bilinear", align_corners=False))
        p0 = self.refines[0](lats[0] + F.interpolate(p1, size=56, mode="bilinear", align_corners=False))
        return p0, p1, p2, p3


class UnifiedHead(nn.Module):
    """Shared conditional predictor (width=256) operating on 128-dim LightFPN features."""

    def __init__(self, fpn_dim: int = 128, width: int = 256):
        super().__init__()
        self.fpn_dim = fpn_dim
        self.width = width

        # Shared band endpoint encoder rho(p[148]) -> 128
        self.rho = nn.Sequential(
            nn.Linear(QUERY_BAND_DIM, 128),
            nn.GELU(),
            nn.Linear(128, 128),
        )
        # Relation vector: src_ep(128) + dst_ep(128) + delta_EST(96) + comp(3) + dt(2) = 357
        self.relation = nn.Sequential(
            nn.Linear(357, width),
            nn.GELU(),
            nn.Linear(width, width),
        )
        # Roles: [fine_x, deep_x, cross_x, latent_c2, latent_c3] = 5
        self.role = nn.Linear(5, width, bias=False)
        self.scale_enc = nn.Sequential(nn.Linear(2, 32), nn.GELU(), nn.Linear(32, width))

        # Feature lift 128 -> 256 & shared multiplicative residual interaction
        self.feat_in = nn.Linear(fpn_dim, width)
        self.ln_f = nn.LayerNorm(width)
        self.ln_q = nn.LayerNorm(width)
        self.inter_mlp = nn.Sequential(
            nn.Linear(3 * width, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, width),
        )

        # Readout heads sharing the exact same query encoder & interaction backbone
        # Fast fine & deep 4x4 subpixel/subcell readouts conditioned on shared query q
        self.fine_out = nn.Linear(width, 16 * (fpn_dim + 1))
        self.deep_out = nn.Linear(width, 16 * (fpn_dim + 1))
        # Cross-source / cross-time physical scalar readout (full multiplicative interaction)
        self.cross_x_out = nn.Linear(width, 1)
        # Latent EMA teacher feature readouts (C2=512, C3=1024)
        self.latent_c2 = nn.Linear(width, 512)
        self.latent_c3 = nn.Linear(width, 1024)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def encode_query_batch(
        self,
        src_desc: torch.Tensor,  # [N, Bs, 148]
        src_valid: torch.Tensor,  # [N, Bs] bool
        dst_desc: torch.Tensor,  # [N, Bt, 148] (per-band physical query or group query)
        per_band: bool,
        role_idx: int,
        dt: torch.Tensor | None = None,  # [N, 2]
        scale_feat: torch.Tensor | None = None,  # [N, 2]
        comp_override: torch.Tensor | None = None,  # [N, 3, Bt, Bs] bool
    ) -> torch.Tensor:
        """Vectorized query encoding returning [N, Bt, 256] if per_band else [N, 256]."""
        n, bs, _ = src_desc.shape
        bt = dst_desc.shape[1]
        dev, dtype = src_desc.device, src_desc.dtype

        src_sv = src_valid.to(dtype)
        src_ep = (self.rho(src_desc) * src_sv[..., None]).sum(1) / src_sv.sum(1, keepdim=True).clamp_min(1.0)
        dst_rho = self.rho(dst_desc)  # [N, Bt, 128]

        if dt is None:
            dt = torch.zeros((n, 2), device=dev, dtype=dtype)
        if scale_feat is None:
            scale_feat = torch.zeros((n, 2), device=dev, dtype=dtype)

        role_vec = torch.zeros((5,), device=dev, dtype=dtype)
        role_vec[role_idx] = 1.0
        role_emb = self.role(role_vec)  # [256]
        sc_emb = self.scale_enc(scale_feat)  # [N, 256]

        src_est = src_desc[:, :, :96].view(n, bs, 3, 32)
        dst_est = dst_desc[:, :, :96].view(n, bt, 3, 32)

        if comp_override is None:
            # Same-source: E/S comparable where known & valid; T comparable if dt[:,1] > 0
            src_kn = src_desc[:, :, 136:139] > 0.5  # [N, Bs, 3]
            dst_kn = dst_desc[:, :, 136:139] > 0.5  # [N, Bt, 3]
            src_m = src_valid[:, :, None] & src_kn  # [N, Bs, 3]
            src_cnt = src_m.to(dtype).sum(1)  # [N, 3]
            src_mean = (src_est * src_m.to(dtype)[..., None]).sum(1) / src_cnt.clamp_min(1.0)[..., None]  # [N, 3, 32]
            if per_band:
                comp = dst_kn & (src_cnt[:, None, :] > 0)  # [N, Bt, 3]
                delta = ((dst_est - src_mean[:, None]) * comp.to(dtype)[..., None]).reshape(n, bt, 96)
                comp_bits = comp.to(dtype)
                rel_in = torch.cat(
                    [
                        src_ep[:, None].expand(n, bt, 128),
                        dst_rho,
                        delta,
                        comp_bits,
                        dt[:, None].expand(n, bt, 2),
                    ],
                    dim=-1,
                )
                return self.relation(rel_in) + role_emb[None, None] + sc_emb[:, None]
            # Group query (mean over valid dst bands; caller passes valid dst bands or masked)
            dst_ep = dst_rho.mean(dim=1)
            dst_cnt = dst_kn.to(dtype).sum(1)  # [N, 3]
            dst_mean = (dst_est * dst_kn.to(dtype)[..., None]).sum(1) / dst_cnt.clamp_min(1.0)[..., None]
            comp = (dst_cnt > 0) & (src_cnt > 0)  # [N, 3]
            delta = ((dst_mean - src_mean) * comp.to(dtype)[..., None]).reshape(n, 96)
            rel_in = torch.cat([src_ep, dst_ep, delta, comp.to(dtype), dt], dim=-1)
            return self.relation(rel_in) + role_emb[None] + sc_emb

        # Explicit cross-source comparability [N, 3, Bt, Bs]
        cf = comp_override.to(dtype) * src_sv[:, None, None, :]  # [N, 3, Bt, Bs]
        src_cnt = cf.sum(dim=-1)  # [N, 3, Bt]
        has_c = src_cnt > 0
        src_mean = torch.einsum("ngtb,nbgd->ngtd", cf, src_est) / src_cnt.clamp_min(1.0)[..., None]
        diff = (dst_est.transpose(1, 2) - src_mean) * has_c.to(dtype)[..., None]  # [N, 3, Bt, 32]
        if per_band:
            delta = diff.transpose(1, 2).reshape(n, bt, 96)
            comp_bits = has_c.transpose(1, 2).to(dtype)  # [N, Bt, 3]
            rel_in = torch.cat(
                [
                    src_ep[:, None].expand(n, bt, 128),
                    dst_rho,
                    delta,
                    comp_bits,
                    dt[:, None].expand(n, bt, 2),
                ],
                dim=-1,
            )
            return self.relation(rel_in) + role_emb[None, None] + sc_emb[:, None]

        dst_ep = dst_rho.mean(dim=1)
        t_cnt = has_c.to(dtype).sum(dim=2)  # [N, 3]
        delta = (diff.sum(dim=2) / t_cnt.clamp_min(1.0)[..., None]).reshape(n, 96)
        comp_bits = (t_cnt > 0).to(dtype)
        rel_in = torch.cat([src_ep, dst_ep, delta, comp_bits, dt], dim=-1)
        return self.relation(rel_in) + role_emb[None] + sc_emb

    def interact(self, f_128: torch.Tensor, q_256: torch.Tensor) -> torch.Tensor:
        """Shared multiplicative residual interaction on aligned shapes [..., 128] and [..., 256]."""
        u = self.ln_f(self.feat_in(f_128))
        v = self.ln_q(q_256)
        return u + self.inter_mlp(torch.cat([u, v, u * v], dim=-1))

    def predict_fine(self, p0: torch.Tensor, q_band: torch.Tensor) -> torch.Tensor:
        """p0: [N, 128, 56, 56], q_band: [N, B, 256] -> [N, 3136, B, 16]."""
        tok = p0.flatten(2).transpose(1, 2)  # [N, 3136, 128]
        wb = self.fine_out(self.ln_q(q_band)).unflatten(-1, (16, self.fpn_dim + 1))
        w = wb[..., : self.fpn_dim]  # [N, B, 16, 128]
        b = wb[..., self.fpn_dim]  # [N, B, 16]
        return torch.einsum("nld,nbpd->nlbp", tok, w) + b[:, None, :, :]

    def predict_deep(self, p2: torch.Tensor, q_band: torch.Tensor) -> torch.Tensor:
        """p2: [N, 128, 14, 14], q_band: [N, B, 256] -> [N, 196, B, 16]."""
        tok = p2.flatten(2).transpose(1, 2)  # [N, 196, 128]
        wb = self.deep_out(self.ln_q(q_band)).unflatten(-1, (16, self.fpn_dim + 1))
        w = wb[..., : self.fpn_dim]
        b = wb[..., self.fpn_dim]
        return torch.einsum("nld,nbpd->nlbp", tok, w) + b[:, None, :, :]

    def predict_cross_x(self, f_grid: torch.Tensor, q_band: torch.Tensor) -> torch.Tensor:
        """f_grid: [G, M, M, 128], q_band: [G, B, 256] -> [G, B, M, M]."""
        g, m, _, _ = f_grid.shape
        b = q_band.shape[1]
        h = self.interact(
            f_grid[:, None, :, :, :].expand(g, b, m, m, self.fpn_dim),
            q_band[:, :, None, None, :].expand(g, b, m, m, self.width),
        )
        return self.cross_x_out(h).squeeze(-1)

    def predict_latent(self, f_128: torch.Tensor, q_grp: torch.Tensor, level: int) -> torch.Tensor:
        """f_128: [N, L, 128], q_grp: [N, 256], level in (2, 3) -> [N, L, D_l]."""
        h = self.interact(f_128, q_grp[:, None, :].expand(-1, f_128.shape[1], -1))
        return self.latent_c2(h) if level == 2 else self.latent_c3(h)


class Predictor73D(nn.Module):
    """Complete Stage 73D training wrapper (only `teacher` / `encoder` exported for deployment)."""

    def __init__(self, pretrained=True, entry_mode="xband_entry", amp="bf16", s=0.1, drop=0.1):
        super().__init__()
        self.encoder = Encoder(pretrained=pretrained, entry_mode=entry_mode, s=s, drop=drop)
        self.teacher = deepcopy(self.encoder).eval().requires_grad_(False)
        self.encoder.amp = amp == "bf16"
        self.teacher.amp = amp == "bf16"
        self.fpn = LightFPN(LEVEL_DIMS, dim=128)
        self.head = UnifiedHead(fpn_dim=128, width=256)
        self.register_buffer("s_refl", torch.tensor(float(s)))
        self.recipe = (entry_mode, float(s), float(drop))

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    @torch.no_grad()
    def ema(self, progress: float) -> float:
        m = 0.996 + 0.002 * (1.0 - math.cos(math.pi * min(1.0, max(0.0, progress))))
        torch._foreach_lerp_(
            list(self.teacher.parameters()), list(self.encoder.parameters()), 1.0 - m
        )
        return m

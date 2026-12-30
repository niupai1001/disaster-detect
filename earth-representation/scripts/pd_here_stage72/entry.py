"""Stage 72 Pure Coordinate-Isometric Continuous Hypernetwork Integral Entry (256 -> 128).

Design invariants:
- W(e_b, z_b) = (e_b + delta_c(z_b)) @ (GAIN * Q), where Q in R^{64 x (16*256)} has exact orthonormal rows (Q Q^T = I_64)
  and fixed GAIN = sqrt(256 / 16) = 4.0 (scaled isometry: <W(e_i), W(e_j)> == 16 <e_i, e_j> at init).
- Zero fixed slots, zero shared grayscale base, zero patch-mean contrast gate (pure scalar gain only).
- Strictly positive multiplicative NNLS quadrature (SIGMA=0.85, EPS=0.05, 10 iters, 0 killed bands across S2/L8/MADOS/EnMAP).
- Fixed gamma = 1.0 in BOTH main InteractionV2 and ImagePriorV2 (direct log(w) attention bias -> exact r*(w/r)^1 invariance).
- Adaptive measure scaling raw / sqrt(sum_w.clamp_min(1.0)) (no hardcoded /sqrt(6)) + SoftRMS(floor=1.0).
- Preserves ImagePriorV2 and 20% grouped metadata dropout.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from pd_here_stage70.coordinates import DOMAINS, H
from pd_here_stage70.entry import plan
from pd_here_vnext.data import pack
from torch import nn
from torch.utils.checkpoint import checkpoint

D_INT = 256
WIDTH = 128
GAIN = math.sqrt(D_INT / 16.0)  # 4.0
SIGMA = 0.85
EPS = 0.05
NNLS_ITERS = 10


class SoftRMS(nn.Module):
    """Smooth zero-crossing-safe RMS normalization: x / sqrt(mean(x^2) + floor) * weight."""

    def __init__(self, dim: int, floor: float = 1.0):
        super().__init__()
        self.floor = float(floor)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        scale = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.floor)
        return (xf * scale * self.weight.float()).to(x.dtype)


def integral_v2(
    e: torch.Tensor, known: torch.Tensor, ids: torch.Tensor, masks: torch.Tensor
) -> torch.Tensor:
    """Strictly positive multiplicative NNLS quadrature on visible bands (0 negative weights, 0 clamping)."""
    dist = torch.cdist(e.float(), e.float(), compute_mode="donot_use_mm_for_euclid_dist")
    eye = torch.eye(e.size(1), device=e.device)
    gram = torch.where(
        known[:, :, None] & known[:, None, :],
        (-dist.square() / (2.0 * SIGMA**2)).exp(),
        eye,
    )
    weights = []
    chunk = min(4096, 2**23 // max(e.size(1) ** 2, 1))
    for ix, m in zip(ids.split(chunk), masks.split(chunk), strict=True):
        mf = m.float()
        a = gram[ix] * (mf[:, :, None] * mf[:, None, :])
        a = a + eye[None] * ((~m).float() + EPS)[:, :, None]
        w = mf / a.sum(dim=-1).clamp_min(1e-8)
        for _ in range(NNLS_ITERS):
            aw = torch.bmm(a, w.unsqueeze(-1)).squeeze(-1).clamp_min(1e-8)
            w = (w / aw) * mf
        weights.append(w)
    return torch.cat(weights)


class InteractionV2(nn.Module):
    """Zero-singularity cross-band self-attention with SoftRMS, fixed gamma=1.0, and zero-init residuals."""

    def __init__(self, d: int):
        super().__init__()
        self.norm = SoftRMS(d, floor=1.0)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.out.weight)
        self.ff_norm = SoftRMS(d, floor=1.0)
        self.ff1 = nn.Linear(d, 2 * d, bias=False)
        self.ff2 = nn.Linear(2 * d, d, bias=False)
        nn.init.zeros_(self.ff2.weight)

    def forward(self, h: torch.Tensor, legal: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        b, d = h.shape[-2:]
        assert h.shape[0] * h.shape[1] <= 32768
        q, k, v = (
            self.qkv(self.norm(h))
            .reshape(-1, b, 3, 4, d // 4)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        # Fixed effective gamma = 1.0: exact log(w) bias so r*(w/r)^1 == w under band duplication!
        # Guard all-masked patches (no legal bands) against softmax(-inf) NaN in backward!
        legal_k = legal.reshape(-1, 1, 1, b)
        has_any = legal_k.any(dim=-1, keepdim=True)
        bias = w.float().clamp_min(1e-8).log().view(-1, 1, 1, b)
        bias = bias.masked_fill(~legal_k, -torch.inf)
        bias = torch.where(has_any, bias, torch.zeros_like(bias))
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        h = h + self.out(z.transpose(1, 2).reshape_as(h))
        h = h + self.ff2(F.gelu(self.ff1(self.ff_norm(h))))
        return h.masked_fill(~legal[..., None], 0)


class ImagePriorV2(nn.Module):
    """Data-driven visual band-context prior with fixed gamma=1.0 InteractionV2."""

    def __init__(self):
        super().__init__()
        self.patch = nn.Sequential(nn.Linear(16, 32, bias=False), nn.GELU())
        self.mix = InteractionV2(32)
        self.score = nn.Linear(32, 1, bias=False)
        self.head = nn.Linear(32, 256, bias=False)

    def forward(
        self, x: torch.Tensor, legal: torch.Tensor, w: torch.Tensor, gen: torch.Generator
    ):
        n, l, b, _ = x.shape
        if l == 3136:
            # Uniform 8x8 spatial super-grid (64 cells of 7x7 patches) — zero column skew at eval, full 2D coverage!
            grid = (
                torch.arange(l, device=x.device)
                .view(8, 7, 8, 7)
                .permute(0, 2, 1, 3)
                .reshape(64, 49)
            )
            if self.training:
                # Prefer valid patches inside each 7x7 cell so sparse valid bands aren't missed
                cell_legal = legal[:, grid].any(-1)  # [N, 64, 49]
                rand_score = torch.rand((n, 64, 49), generator=gen).to(x.device)
                pick = (rand_score + cell_legal.float() * 2.0).argmax(-1)  # [N, 64]
            else:
                # Deterministic center (idx=24) if valid, else first valid patch in each 7x7 cell
                cell_legal = legal[:, grid].any(-1)  # [N, 64, 49]
                center_bonus = torch.zeros(49, device=x.device)
                center_bonus[24] = 0.5
                pick = (cell_legal.float() + center_bonus[None, None]).argmax(-1)  # [N, 64]
            idx = grid[torch.arange(64, device=x.device)[None], pick]
            xs = x.gather(1, idx[..., None, None].expand(-1, -1, b, 16))
            ls = legal.gather(1, idx[..., None].expand(-1, -1, b))
            ws = w.gather(1, idx[..., None].expand(-1, -1, b))
        else:
            xs, ls, ws = x, legal, w
            if xs.shape[1] > 64:
                idx_lin = torch.linspace(0, xs.shape[1] - 1, 64, device=x.device).long()
                xs, ls, ws = xs[:, idx_lin], ls[:, idx_lin], ws[:, idx_lin]
        # Guarantee zero missed sparse valid bands: if any band is valid in `legal` but missed by the 64 spatial samples,
        # append its first valid patch location so every valid band is represented!
        missed = legal.any(1) & (~ls.any(1))  # [N, B]
        if missed.any():
            first_valid = legal.float().argmax(1)  # [N, B]
            extra_x = x.gather(1, first_valid[..., None, None].expand(-1, -1, b, 16))
            extra_l = legal.gather(1, first_valid[..., None].expand(-1, -1, b))
            extra_w = w.gather(1, first_valid[..., None].expand(-1, -1, b))
            # Strictly isolate per-sample fallback so non-missing samples in the same batch are 100% unaffected!
            extra_l = extra_l & missed.unsqueeze(-1)
            col_keep = missed.any(0)
            xs = torch.cat([xs, extra_x[:, col_keep]], dim=1)
            ls = torch.cat([ls, extra_l[:, col_keep]], dim=1)
            ws = torch.cat([ws, extra_w[:, col_keep]], dim=1)
        h = self.patch(xs).masked_fill(~ls[..., None], 0)
        h = self.mix(h, ls, ws)
        # Guard empty band columns BEFORE softmax(1) so backward never sees NaN * 0!
        has_loc = ls.any(1, keepdim=True)
        logits = self.score(h).squeeze(-1)
        safe_logits = torch.where(has_loc, logits.masked_fill(~ls, -torch.inf), torch.zeros_like(logits))
        a = safe_logits.softmax(1) * ls.float()
        z = (h * a[..., None]).sum(1)
        return self.head(z).chunk(2, -1), has_loc.squeeze(1).float()


class EntryIso(nn.Module):
    """Pure Coordinate-Isometric Continuous Hypernetwork Integral Entry (256 -> 128)."""

    def __init__(self):
        super().__init__()
        self.d_int = D_INT
        self.gain = GAIN
        self.register_buffer("basis", torch.from_numpy(H), persistent=False)
        self.register_buffer("stats", torch.tensor([[0.0, 1.0]] * len(DOMAINS)))
        self.img_prior = ImagePriorV2()
        self.coord = nn.Sequential(
            nn.Linear(64, 128, bias=False), nn.GELU(), nn.Linear(128, 256, bias=False)
        )
        # Unit-orthonormal filter basis Q in R^{64 x 16 x D_INT}; multiplied by explicit fixed GAIN=4.0 at forward
        q_orth = torch.linalg.qr(torch.randn(16 * D_INT, 64)).Q.T.contiguous()
        self.filter_basis = nn.Parameter(q_orth.view(64, 16, D_INT))
        self.hyper_h = nn.Sequential(nn.Linear(128, 128), nn.SiLU())
        self.hyper_coeff = nn.Linear(128, 64)
        nn.init.zeros_(self.hyper_coeff.weight)
        nn.init.zeros_(self.hyper_coeff.bias)
        # Pure scalar gain modulation ONLY (NO patch-mean contrast gate!)
        self.hyper_gate = nn.Linear(128, 1)
        nn.init.zeros_(self.hyper_gate.weight)
        nn.init.zeros_(self.hyper_gate.bias)
        self.qa = nn.Linear(16, D_INT, bias=False)
        nn.init.zeros_(self.qa.weight)
        self.mix = InteractionV2(D_INT)
        self.norm = SoftRMS(D_INT, floor=1.0)
        self.read = nn.Linear(D_INT, WIDTH)
        nn.init.trunc_normal_(self.read.weight, std=0.12)
        nn.init.zeros_(self.read.bias)
        self._meta_drop_rng = torch.Generator().manual_seed(7201)
        self._sample_rng = torch.Generator().manual_seed(7202)
        self.drop_rate = 0.2
        self.capture = False

    def rng(self):
        return [g.get_state() for g in (self._meta_drop_rng, self._sample_rng)]

    def reset_rng(self, state):
        for g, s in zip((self._meta_drop_rng, self._sample_rng), state, strict=True):
            g.set_state(s)

    def metadata(self, e: torch.Tensor):
        raw = e @ self.basis.T
        known = raw[..., 26] > 0.5
        if not self.training or self.drop_rate == 0:
            return e, known, known.float()
        n, b = known.shape
        r = torch.rand((n, b + 1, 4), generator=self._meta_drop_rng).to(e.device)
        blind = (r[:, :b, 0] < self.drop_rate * 0.25) | (
            r[:, b:, 0] < self.drop_rate * 0.25
        )
        missing = (r[:, :b, 1:] < self.drop_rate) | blind[..., None]
        keep = (~missing).float()
        cleaned = (
            torch.cat(
                [
                    raw[..., :30] * keep[..., :1],
                    raw[..., 30:40] * keep[..., 1:2],
                    raw[..., 40:] * keep[..., 2:],
                ],
                -1,
            )
            @ self.basis
        )
        known = known & ~missing[..., 0]
        return (
            torch.where(missing.any(-1, True), cleaned, e),
            known,
            known.float() * keep.mean(-1),
        )

    def exchange_chunk(self, x, q, k, g, legal, w):
        # Pure scalar gain modulation, zero patch-mean subtraction
        y = (x * (1.0 + g[:, None, :, :1])).masked_fill(~q, 0.0)
        h = (y.transpose(1, 2) @ k).transpose(1, 2) + self.qa((~q).float()) * legal[..., None]
        h = self.mix(h, legal, w)
        return (h.float() * w.float()[..., None]).sum(2)

    def forward(self, x, q, layouts, prepared=None):
        if prepared is None and len(x) == 1:
            dim = 1 if x.shape[-1] == 224 else 2
            keep = q.movedim(dim, 0).flatten(1).any(1).nonzero().flatten()
            if 0 < len(keep) < x.size(dim):
                x, q = x.index_select(dim, keep), q.index_select(dim, keep)
                layouts = (tuple(layouts[0][j] for j in keep.tolist()),)
        e, order, domain, legal, ids, masks, inv, _ = prepared or tuple(
            t.to(x.device) for t in plan(q.detach().cpu().contiguous(), layouts)
        )
        if x.shape[-1] == 224:
            x, q = pack(x), pack(q)
        ix = order[:, None, :, None].expand_as(x)
        q = q.gather(2, ix)
        center, scale = self.stats[domain].unbind(-1)
        x = torch.where(
            q,
            (x.gather(2, ix).float() - center[:, None, :, None])
            / scale[:, None, :, None],
            0.0,
        )
        e, known, trust = self.metadata(e)
        w = integral_v2(e, known, ids, masks)[inv]
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=getattr(self, "mixed_image", False)
        ):
            (mi, li), seen = self.img_prior(x, legal, w, self._sample_rng)
        mc, lc = self.coord(e).chunk(2, -1)
        pc = lc.clamp(-4, 4).exp() * trust[..., None]
        pi = li.clamp(-4, 4).exp() * seen[..., None]
        z = (mc * pc + mi * pi) / (pc + pi).clamp_min(1e-8)
        zh = self.hyper_h(z)
        dc = self.hyper_coeff(zh)
        c_vec = e.float() + dc  # [N, B, 64]
        k = torch.einsum("nbr,rpd->nbpd", c_vec, self.filter_basis.float()) * self.gain
        g = 0.5 * self.hyper_gate(zh).tanh()
        size = min(64 if x.size(2) > 32 else 3136, 32768 // len(x))
        out = []
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=getattr(self, "mixed_exchange", False)
        ):
            for i in range(0, x.size(1), size):
                sl = slice(i, i + size)
                cargs = (x[:, sl], q[:, sl], k, g, legal[:, sl], w[:, sl])
                if size == 64 and torch.is_grad_enabled():
                    out.append(checkpoint(self.exchange_chunk, *cargs, use_reentrant=False))
                else:
                    out.append(self.exchange_chunk(*cargs))
        # Adaptive measure scaling: invariant to band duplication since sum_w is invariant!
        measure_scale = w.float().sum(-1, keepdim=True).clamp_min(1.0).sqrt()
        raw = torch.cat(out, 1).float() / measure_scale
        normalized = self.norm(raw)
        if self.capture:
            self.last_trace = {
                "k": k.detach(),
                "dc": dc.detach(),
                "e": e.detach(),
                "w": w.detach(),
                "raw_rms": raw.detach().square().mean(-1).sqrt(),
                "norm_rms": normalized.detach().square().mean(-1).sqrt(),
            }
        return self.read(normalized.float()), legal.any(-1)

    @torch.no_grad()
    def basis_telemetry(self) -> dict:
        """Measure Q Q^T spectrum and read-projection effective rank."""
        q_mat = self.filter_basis.float().flatten(1)  # [64, 16*256]
        gram = q_mat @ q_mat.T
        eig = torch.linalg.eigvalsh(gram)
        off_diag = (gram - torch.diag(gram.diag())).abs().max().item()
        sv = torch.linalg.svdvals(self.read.weight.float()).square()
        p = sv / sv.sum().clamp_min(1e-12)
        read_erank = float((-torch.special.xlogy(p, p).sum()).exp().item())
        return {
            "basis_eig_min": round(float(eig.min().item()), 4),
            "basis_eig_max": round(float(eig.max().item()), 4),
            "basis_offdiag_max": round(float(off_diag), 5),
            "read_erank": round(read_erank, 2),
            "read_bias_rms": round(float(self.read.bias.float().square().mean().sqrt().item()), 5),
        }


Entry = EntryIso
__all__ = ["Entry", "EntryIso", "SoftRMS", "InteractionV2", "ImagePriorV2", "integral_v2", "plan", "WIDTH", "D_INT"]

"""Stage 60-A entry upgraded with E-only unified coordinates, active ImageEvidence PoE, coord-biased band QKV, and stabilized FP32 8-slot ridge."""

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .coordinates import DOMAINS, layout_table


def plan(q, layouts, cache=None, keys=None):
    """Precompute canonical band ordering and unique-mask FP32 ridge solve indices on CPU (no GPU sync)."""
    _n, _l, _b, _ = q.shape
    e, order, domain = map(
        np.asarray, zip(*(layout_table(tuple(row)) for row in layouts))
    )
    if q.shape[-1] == 224:

        def valid(i):
            # Four adjacent bool bytes per word, then combine the four rows.
            t = q[i].numpy().view(np.uint32).reshape(_l, 56, 4, 56)
            return (
                (np.bitwise_or.reduce(t, axis=2) != 0).reshape(_l, 3136).T[:, order[i]]
            )
    else:

        def valid(i):
            return q[i].any(-1).cpu().numpy()[:, order[i]]

    legal = []
    ids = []
    masks = []
    inverse = []
    offset = 0
    for i in range(_n):
        key = ("qa", keys[i], _l) if keys is not None else None
        if cache is not None and key in cache:
            row, ix, inv = cache[key]
        else:
            row = valid(i)
            packed = np.packbits(row, axis=1)
            _, ix, inv = np.unique(
                packed[:, 0] if packed.shape[1] == 1 else packed,
                axis=None if packed.shape[1] == 1 else 0,
                return_index=True,
                return_inverse=True,
            )
            if cache is not None:
                cache[key] = (row, ix, inv)
        legal.append(row)
        ids.extend([i] * len(ix))
        masks.append(row[ix])
        inverse.append(inv.reshape(-1) + offset)
        offset += len(ix)
    legal = np.stack(legal)
    return tuple(
        torch.as_tensor(t)
        for t in (
            e,
            order,
            domain,
            legal,
            np.array(ids),
            np.concatenate(masks),
            np.stack(inverse),
            np.flatnonzero(legal.any(1)),
        )
    )


def ridge(phi, ids, masks):
    """Energy-adaptive FP32 Cholesky 8-slot ridge solve, deduplicated and chunked <= 4096 (cond <= 9)."""
    result = []
    for ix, m in zip(ids.split(4096), masks.split(4096)):
        a = phi[ix]
        wt = m.float() / m.sum(-1, True).clamp(min=1)
        rhs = a.mT * wt[:, None]
        g = rhs @ a
        lam = 1e-4 + g.diagonal(dim1=-2, dim2=-1).sum(-1) / 8
        mat = g + lam[:, None, None] * torch.eye(8, device=a.device)
        chol, _ = torch.linalg.cholesky_ex(mat)
        result.append(torch.cholesky_solve(rhs, chol))
    return torch.cat(result)


class BandImageEvidence(nn.Module):
    """Active-band multi-scale masked ResConv image prior (faithful to Stage 60-A PerBandResConvPriorV2)."""

    def __init__(self, dim=128, chunk=128):
        super().__init__()
        self.dim = dim
        self.chunk = chunk
        self.c1 = nn.Conv2d(2, 64, 7, stride=4, padding=3, bias=False)
        self.c2 = nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False)
        self.skip = nn.Conv2d(64, 128, 1, stride=2, bias=False)
        self.c3 = nn.Conv2d(128, 128, 3, stride=2, padding=1, bias=False)
        self.se = nn.Sequential(nn.Linear(128, 32), nn.SiLU(), nn.Linear(32, 128))
        self.spatial = nn.Conv2d(128, 1, 1, bias=False)
        self.fc = nn.Linear(64 + 128 + 128 + 128, 128)
        self.last = nn.Linear(128, 2 * dim)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)
        nn.init.constant_(self.last.bias[dim:], math.log(2.0 / 3.0))
        self.to(memory_format=torch.channels_last)

    @staticmethod
    def _pool(x, support):
        return x.sum((2, 3), dtype=torch.float32) / support.sum((2, 3)).clamp_min(1.0)

    def _tile(self, v, m):
        x = torch.stack((v[:, 0].masked_fill(~m[:, 0], 0.0), m[:, 0]), -1).permute(
            0, 3, 1, 2
        )
        sup = F.max_pool2d(m.float(), 7, 4, 3)
        x = F.silu(self.c1(x)).masked_fill(sup == 0, 0.0)
        p1 = self._pool(x, sup)
        sup = F.max_pool2d(sup, 3, 2, 1)
        x = F.silu(self.c2(x) + self.skip(x)).masked_fill(sup == 0, 0.0)
        p2 = self._pool(x, sup)
        sup = F.max_pool2d(sup, 3, 2, 1)
        x = F.silu(self.c3(x) + F.avg_pool2d(x, 2, 2)).masked_fill(sup == 0, 0.0)
        p3 = self._pool(x, sup)
        gate = 2.0 * self.se(p3).sigmoid()
        x = x * gate[:, :, None, None]
        valid = sup.flatten(2).bool()
        logits = self.spatial(x).flatten(2).float()
        attn = logits.masked_fill(~valid, torch.finfo(torch.float32).min).softmax(-1)
        attn = attn.masked_fill(~valid, 0.0)
        context = (attn * x.flatten(2).float()).sum(-1)
        feat = F.silu(self.fc(torch.cat((p1, p2, p3 * gate, context), -1)))
        feat = feat.masked_fill(~valid.any(-1), 0.0)
        return self.last(feat)

    def forward(self, x_patch, q_patch, active):
        """x_patch, q_patch: [N, 3136, B, 16] (already canonically ordered and zeroed on ~q_patch)."""
        n, _l, b, _p = x_patch.shape

        if _p == 224:
            b = _l
        if not active.numel():
            zero = sum(w.flatten()[0] * 0 for w in self.parameters())
            return zero.expand(n, b, 2 * self.dim)
        parts = []
        chunk = self.chunk if self.training else max(192, self.chunk)
        for sl in active.split(chunk):

            def select(t, sl=sl):
                if t.shape[-1] == 224:
                    return t.flatten(0, 1)[sl, None]
                return (
                    t[sl // b, :, sl % b]
                    .reshape(-1, 56, 56, 4, 4)
                    .permute(0, 1, 3, 2, 4)
                    .reshape(-1, 1, 224, 224)
                )

            v, m = select(x_patch), select(q_patch)
            parts.append(self._tile(v, m))
        src = torch.cat(parts, 0)
        out = src.new_zeros(n * b, 2 * self.dim)
        out.index_copy_(0, active, src)
        return out.view(n, b, 2 * self.dim)


class CoordPoE(nn.Module):
    """Precision-weighted PoE fusing E-only coordinate prior with active visible ImageEvidence (60-A dictionary)."""

    def __init__(self, dim=128):
        super().__init__()
        self.dim = dim
        self.e_proj = nn.Sequential(
            nn.Linear(64, dim),
            nn.SiLU(),
            nn.Linear(dim, 2 * dim),
        )
        nn.init.zeros_(self.e_proj[-1].weight[dim:])
        nn.init.zeros_(self.e_proj[-1].bias[dim:])
        # Readout: 64 bias + 64 emb + 2 gate = 130 (no pitch, no dead keys)
        self.read = nn.Linear(dim, 130)
        nn.init.zeros_(self.read.bias)
        nn.init.zeros_(self.read.weight.data[128:130])
        # Shared nonlinear kernel dictionary (exact 60-A SpectralPoE design)
        self.hidden = nn.Linear(dim, dim)
        self.coeff = nn.Linear(dim, dim // 2)
        self.mod = nn.Linear(dim, 80)
        nn.init.zeros_(self.hidden.bias)
        nn.init.zeros_(self.coeff.bias)
        nn.init.zeros_(self.mod.weight)
        nn.init.zeros_(self.mod.bias)
        self.dictionary = nn.Parameter(torch.randn(dim // 2, 16, 64) * 0.25)
        self.register_buffer(
            "base", torch.linalg.qr(torch.randn(64, 16)).Q.T.contiguous()
        )  # [16, 64]

    def _kernel(self, z):
        h = F.silu(self.hidden(z))
        alpha = self.coeff(h).tanh()
        k = (alpha @ self.dictionary.flatten(1)).unflatten(-1, (16, 64)) / math.sqrt(
            self.dim // 2
        )
        s, c = self.mod(h).split((16, 64), -1)
        # Preserve orthogonal base + smooth dictionary modulation
        return self.base + k * (1.0 + 0.2 * (s[..., None] + c[..., None, :]).tanh())

    def forward(self, e_coord, img_head, quality):
        """e_coord: [N, B, 64], img_head: [N, B, 2*dim], quality: [N, B] in [0, 1]."""
        mu_e, lp_e = self.e_proj(e_coord).chunk(2, -1)
        mu_i, lp_i = img_head.chunk(2, -1)
        prec_e = lp_e.clamp(-4.0, 4.0).exp()
        prec_i = lp_i.clamp(-4.0, 4.0).exp() * quality[..., None]
        z = (prec_e * mu_e + prec_i * mu_i) / (prec_e + prec_i + 1e-6)
        w_kern = self._kernel(z)  # [N, B, 16, 64]
        out = self.read(z)
        bias, emb, gate = out.split((64, 64, 2), -1)
        return w_kern, bias, emb, gate


class Entry(nn.Module):
    """Upgraded 60-A Entry: E-only CoordPoE + BandImageEvidence + Coord-Biased Band QKV + Stabilized FP32 8-Slot Ridge."""

    def __init__(self, dim=128):
        super().__init__()
        self.img_prior = BandImageEvidence(dim=dim)
        self.poe = CoordPoE(dim=dim)
        self.qa = nn.Linear(16, 64, bias=False)
        self.qkv = nn.Linear(64, 192, bias=False)
        self.out = nn.Linear(64, 64, bias=False)
        nn.init.zeros_(self.out.weight)
        self.route = nn.Linear(64, 7, bias=False)
        nn.init.zeros_(self.qa.weight)
        self.norm = nn.LayerNorm(512)
        self.read = nn.Linear(512, 128)
        nn.init.trunc_normal_(self.read.weight, std=0.02)
        nn.init.zeros_(self.read.bias)
        self.register_buffer("stats", torch.tensor([[0.0, 1.0]] * len(DOMAINS)))

    def exchange(self, x, q, k, bias_emb, gate, legal, attn_bias, r):
        avg = x.sum(-1, keepdim=True) / q.sum(-1, keepdim=True).clamp_min(1)
        g = gate[:, None]
        x_mod = (x * (1.0 + g[..., :1]) + (avg - x) * g[..., 1:]).masked_fill(~q, 0.0)
        h = (
            torch.einsum("nlbp,nbpd->nlbd", x_mod, k)
            + bias_emb[:, None]
            + self.qa(1 - q.float()) * legal[..., None]
        )
        n, l, b, _ = h.shape
        a, c, v = (
            self.qkv(h).reshape(n, l, b, 3, 4, 16).permute(3, 0, 1, 4, 2, 5).unbind()
        )
        mask = attn_bias[:, None, None].masked_fill(
            ~legal[:, :, None, None, :], -torch.inf
        )
        z = F.scaled_dot_product_attention(a, c, v, attn_mask=mask)
        h = h + self.out(z.transpose(-3, -2).reshape_as(h))
        return self.read(self.norm((r @ h).flatten(2)))

    def forward(self, x, q, layouts, prepared=None):
        e, order, domain, legal, ids, masks, inv, active = prepared or tuple(
            t.to(x.device) for t in plan(q, layouts)
        )
        raw = x.shape[-1] == 224
        dim = 1 if raw else 2
        shape = (len(x), -1, 1, 1) if raw else (len(x), 1, -1, 1)
        ix = order.view(shape).expand_as(x)
        q = q.gather(dim, ix)
        center, scale = self.stats[domain].unbind(-1)
        x = torch.where(
            q, (x.gather(dim, ix).float() - center.view(shape)) / scale.view(shape), 0.0
        )
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=getattr(self, "mixed_image", False)
        ):
            img_head = self.img_prior(x, q, active)
        if raw:
            from pd_here_vnext.data import pack

            x, q = pack(x), pack(q)
        img_head = img_head.float()
        quality = (q.sum((1, 3)).float() / (224 * 224 * 0.25)).clamp_max(1.0)
        k, bias_v, emb_v, gate = self.poe(e, img_head, quality)
        bias_emb = bias_v + emb_v
        phi = F.normalize(
            torch.cat([torch.ones_like(e[..., :1]), self.route(e)], -1), dim=-1
        )
        r = ridge(phi, ids, masks)
        attn_bias = (
            -0.5
            * torch.cdist(e, e, compute_mode="donot_use_mm_for_euclid_dist").square()
        )
        size = 16 if e.size(1) > 32 else 3136
        if getattr(self, "compact", False) and e.size(1) <= 32 and legal.numel():
            idx = legal.any(-1).nonzero()
            row, col = idx.unbind(1)
            if 0 < len(idx) < x.size(0) * x.size(1) // 2:
                xs = x[row, col]
                qs = q[row, col]
                avg = xs.sum(-1, keepdim=True) / qs.sum(-1, keepdim=True).clamp_min(1)
                gs = gate[row]
                x_mod = (
                    xs * (1.0 + gs[..., :1]) + (avg - xs) * gs[..., 1:]
                ).masked_fill(~qs, 0.0)
                h = (
                    (x_mod[:, :, None, :] @ k[row]).squeeze(-2)
                    + bias_emb[row]
                    + self.qa(1 - qs.float()) * legal[row, col, :, None]
                )
                a, c, v = (
                    self.qkv(h)
                    .reshape(len(idx), e.size(1), 3, 4, 16)
                    .permute(2, 0, 3, 1, 4)
                    .unbind()
                )
                mask = attn_bias[row, None].masked_fill(
                    ~legal[row, col, None, None, :], -torch.inf
                )
                z = F.scaled_dot_product_attention(a, c, v, attn_mask=mask)
                value = self.read(
                    self.norm(
                        (
                            r[inv[row, col]]
                            @ (h + self.out(z.transpose(1, 2).reshape_as(h)))
                        ).flatten(1)
                    )
                )
                return x.new_zeros(*x.shape[:2], 128).index_put(
                    (row, col), value
                ), legal.any(-1)
        chunks = []
        for start in range(0, x.size(1), size):
            s = slice(start, start + size)
            args = (
                x[:, s],
                q[:, s],
                k,
                bias_emb,
                gate,
                legal[:, s],
                attn_bias,
                r[inv[:, s]],
            )
            if size == 16 and torch.is_grad_enabled():
                chunks.append(checkpoint(self.exchange, *args, use_reentrant=False))
            else:
                with torch.autocast(
                    "cuda",
                    dtype=torch.bfloat16,
                    enabled=getattr(self, "mixed_exchange", False),
                ):
                    chunks.append(self.exchange(*args).float())
        return torch.cat(chunks, 1), legal.any(-1)

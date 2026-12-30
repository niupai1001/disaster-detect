"""Stage 70 visible-support kernel integration."""

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .coordinates import DOMAINS, layout_table


def plan(q, layouts, cache=None, keys=None):
    """Precompute canonical band ordering and unique-mask FP32 kernel solve indices on CPU (no GPU sync)."""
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


EPS = 1e-3
SIGMA = 2.0
WIDTH = 96


def integral(e, known, ids, masks):
    """Local visible principal systems padded by identity. No gradients through metadata."""
    dist = torch.cdist(
        e.float(), e.float(), compute_mode="donot_use_mm_for_euclid_dist"
    )
    eye = torch.eye(e.size(1), device=e.device)
    gram = torch.where(
        known[:, :, None] & known[:, None, :],
        (-dist.square() / (2 * SIGMA**2)).exp(),
        eye,
    )
    weights = []
    chunk = min(4096, 2**23 // e.size(1) ** 2)
    for ix, m in zip(ids.split(chunk), masks.split(chunk), strict=True):
        a = gram[ix].masked_fill(~(m[:, :, None] & m[:, None, :]), 0)
        a.diagonal(dim1=1, dim2=2).add_((~m).float() + EPS)
        chol = torch.linalg.cholesky_ex(a, check_errors=False).L
        weights.append(
            torch.cholesky_solve(m.float().unsqueeze(-1), chol)
            .squeeze(-1)
            .clamp_min_(0)
            * m
        )
    return torch.cat(weights)


class Interaction(nn.Module):
    """Key mass w**gamma implements a density denominator with rho=1/w."""

    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d, bias=False)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.gamma = nn.Parameter(torch.full((4,), math.log(math.expm1(1.0))))
        self.ff = nn.Sequential(
            nn.LayerNorm(d, bias=False),
            nn.Linear(d, 2 * d, bias=False),
            nn.GELU(),
            nn.Linear(2 * d, d, bias=False),
        )
        self.capture = False

    def forward(self, h, legal, w):
        b, d = h.shape[-2:]
        assert h.shape[0] * h.shape[1] <= 32768
        q, k, v = (
            self.qkv(self.norm(h))
            .reshape(-1, b, 3, 4, d // 4)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        bias = (
            w.float().clamp_min(1e-8).log().view(-1, 1, 1, b)
            * F.softplus(self.gamma)[None, :, None, None]
        )
        bias = bias.masked_fill(~legal.reshape(-1, 1, 1, b), -torch.inf)
        if self.capture:
            scores = q.float() @ k.float().mT / math.sqrt(d // 4) + bias
            self.diag = (
                scores.softmax(-1)
                .diagonal(dim1=-2, dim2=-1)[legal.reshape(-1, b).all(-1)]
                .mean()
                .item()
            )
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        h = h + self.out(z.transpose(1, 2).reshape_as(h))
        return (h + self.ff(h)).masked_fill(~legal[..., None], 0)


class ImagePrior(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Sequential(nn.Linear(16, 32, bias=False), nn.GELU())
        self.mix = Interaction(32)
        self.score = nn.Linear(32, 1, bias=False)
        self.head = nn.Linear(32, 256, bias=False)

    def forward(self, x, legal, w, gen):
        n, l, b, _ = x.shape
        if self.training and l == 3136:
            # One uniform visible site per 7x7 stratum. Inverse inclusion
            # correction for both numerator and denominator of attention pooling.
            grid = (
                torch.arange(l, device=x.device)
                .view(8, 7, 8, 7)
                .transpose(1, 2)
                .reshape(64, 49)
            )
            live = legal.any(-1)[:, grid]
            noise = torch.rand(live.shape, generator=gen).to(x.device)
            idx = (
                grid[None]
                .expand(n, -1, -1)
                .gather(2, noise.masked_fill(~live, -1).argmax(-1, keepdim=True))
                .squeeze(-1)
            )
            row = torch.arange(n, device=x.device)[:, None]
            x, legal, w = x[row, idx], legal[row, idx], w[row, idx]
            mass = live.sum(-1).clamp_min(1).log()[..., None]
        else:
            mass = 0
        size = min(128 if b > 32 else l, 32768 // n)
        h = torch.cat(
            [
                self.mix(self.patch(a), v, wt)
                for a, v, wt in zip(
                    x.split(size, 1),
                    legal.split(size, 1),
                    w.split(size, 1),
                    strict=True,
                )
            ],
            1,
        )
        logits = self.score(h).squeeze(-1).float() + mass
        prob = logits.masked_fill(~legal, -1e30).softmax(1) * legal
        return self.head((h * prob[..., None]).sum(1)).float().chunk(2, -1), legal.any(
            1
        )


class Entry(nn.Module):
    def __init__(self):
        super().__init__()
        from .coordinates import H

        self.register_buffer("basis", torch.from_numpy(H), persistent=False)
        self.register_buffer("stats", torch.tensor([[0.0, 1.0]] * len(DOMAINS)))
        self.img_prior = ImagePrior()
        self.coord = nn.Sequential(
            nn.Linear(64, 128, bias=False), nn.GELU(), nn.Linear(128, 256, bias=False)
        )
        self.base = nn.Parameter(nn.init.orthogonal_(torch.empty(16, WIDTH)))
        self.hyper = nn.Sequential(
            nn.Linear(128, 64, bias=False),
            nn.GELU(),
            nn.Linear(64, 16 * WIDTH + 2, bias=False),
        )
        self.qa = nn.Linear(16, WIDTH, bias=False)
        nn.init.zeros_(self.qa.weight)
        self.mix = Interaction(WIDTH)
        self.norm = nn.LayerNorm(WIDTH)
        self.read = nn.Linear(WIDTH, WIDTH)
        nn.init.trunc_normal_(self.read.weight, std=0.02)
        nn.init.zeros_(self.read.bias)
        self._meta_drop_rng = torch.Generator().manual_seed(7001)
        self._sample_rng = torch.Generator().manual_seed(7002)
        self.drop_rate = 0.2
        self.capture = False

    def rng(self):
        return [g.get_state() for g in (self._meta_drop_rng, self._sample_rng)]

    def reset_rng(self, state):
        for g, s in zip((self._meta_drop_rng, self._sample_rng), state, strict=True):
            g.set_state(s)

    def metadata(self, e):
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

    def exchange(self, x, q, k, g, legal, w):
        mean = x.sum(-1, True) / q.sum(-1, True).clamp_min(1)
        y = (x * (1 + g[:, None, :, :1]) + (mean - x) * g[:, None, :, 1:]).masked_fill(
            ~q, 0
        )
        h = (y.transpose(1, 2) @ k).transpose(1, 2) + self.qa((~q).float()) * legal[
            ..., None
        ]
        h = self.mix(h, legal, w)
        return (h.float() * w[..., None]).sum(2)

    def forward(self, x, q, layouts, prepared=None):
        if prepared is None and len(x) == 1:
            # Strip fully blank columns for bit-identical single-view padding.
            dim = 1 if x.shape[-1] == 224 else 2
            keep = q.movedim(dim, 0).flatten(1).any(1).nonzero().flatten()
            if 0 < len(keep) < x.size(dim):
                x, q = x.index_select(dim, keep), q.index_select(dim, keep)
                layouts = (tuple(layouts[0][j] for j in keep.tolist()),)
        e, order, domain, legal, ids, masks, inv, _ = prepared or tuple(
            t.to(x.device) for t in plan(q, layouts)
        )
        if x.shape[-1] == 224:
            from pd_here_vnext.data import pack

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
        w = integral(e, known, ids, masks)[inv]
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=getattr(self, "mixed_image", False)
        ):
            (mi, li), seen = self.img_prior(x, legal, w, self._sample_rng)
        mc, lc = self.coord(e).chunk(2, -1)
        pc = lc.clamp(-6, 6).exp() * trust[..., None]
        pi = li.clamp(-6, 6).exp() * seen[..., None]
        z = (mc * pc + mi * pi) / (pc + pi).clamp_min(1e-8)
        params = self.hyper(z)
        k = self.base + params[..., :-2].unflatten(-1, (16, WIDTH))
        g = 0.5 * params[..., -2:].tanh()
        size = min(64 if x.size(2) > 32 else 3136, 32768 // len(x))
        out = []
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=getattr(self, "mixed_exchange", False)
        ):
            for i in range(0, x.size(1), size):
                sl = slice(i, i + size)
                args = (x[:, sl], q[:, sl], k, g, legal[:, sl], w[:, sl])
                if size == 64 and torch.is_grad_enabled():
                    out.append(checkpoint(self.exchange, *args, use_reentrant=False))
                else:
                    out.append(self.exchange(*args))
        raw = torch.cat(out, 1)
        normalized = self.norm(raw)
        if self.capture:
            self.trace = (raw, normalized, w, pc, pi)
        return self.read(normalized), legal.any(-1)

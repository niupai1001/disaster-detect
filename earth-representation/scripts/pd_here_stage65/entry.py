import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .coordinates import DOMAINS, layout_table


def plan(q, layouts):
    _n, _l, _b, _ = q.shape
    e, order, domain = map(
        np.asarray, zip(*(layout_table(tuple(row)) for row in layouts))
    )
    legal = q.any(-1).cpu().numpy()
    legal = np.take_along_axis(legal, order[:, None, :], axis=2)
    # Pack arbitrary B; unique within a scene only. No GPU synchronization on prefetched path.
    ids = []
    masks = []
    inverse = []
    offset = 0
    for i, row in enumerate(legal):
        _, ix, inv = np.unique(
            np.packbits(row, axis=1), axis=0, return_index=True, return_inverse=True
        )
        ids.extend([i] * len(ix))
        masks.append(row[ix])
        inverse.append(inv.reshape(-1) + offset)
        offset += len(ix)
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
        )
    )


def ridge(phi, ids, masks):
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


class Entry(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("base", torch.linalg.qr(torch.randn(64, 16)).Q)
        self.delta = nn.Linear(64, 1024, bias=False)
        self.qa = nn.Linear(16, 64, bias=False)
        self.qkv = nn.Linear(64, 192, bias=False)
        self.out = nn.Linear(64, 64, bias=False)
        for m in (self.delta, self.out):
            nn.init.zeros_(m.weight)
        self.route = nn.Linear(64, 7, bias=False)
        self.read = nn.Linear(512, 128)
        self.register_buffer("stats", torch.tensor([[0.0, 1.0]] * len(DOMAINS)))

    def exchange(self, x, q, k, legal, bias, r):
        n, l, b, _ = x.shape
        h = torch.einsum("nlbp,nbdp->nlbd", x, k) + self.qa(q.float())
        a, c, v = (
            self.qkv(h).reshape(n, l, b, 3, 4, 16).permute(3, 0, 1, 4, 2, 5).unbind()
        )
        mask = bias[:, None, None].masked_fill(~legal[:, :, None, None, :], -torch.inf)
        z = F.scaled_dot_product_attention(a, c, v, attn_mask=mask)
        h = h + self.out(z.transpose(-3, -2).reshape_as(h))
        return self.read((r @ h).flatten(2))

    def forward(self, x, q, layouts, prepared=None):
        e, order, domain, legal, ids, masks, inv = prepared or tuple(
            t.to(x.device) for t in plan(q, layouts)
        )
        ix = order[:, None, :, None].expand_as(x)
        q = q.gather(2, ix)
        center, scale = self.stats[domain].unbind(-1)
        x = torch.where(
            q,
            (x.gather(2, ix).float() - center[:, None, :, None])
            / scale[:, None, :, None],
            0.0,
        )
        k = self.base + self.delta(e).unflatten(-1, (64, 16))
        phi = F.normalize(
            torch.cat([torch.ones_like(e[..., :1]), self.route(e)], -1), dim=-1
        )
        r = ridge(phi, ids, masks)
        bias = (
            -0.5
            * torch.cdist(e, e, compute_mode="donot_use_mm_for_euclid_dist").square()
        )
        size = 16 if e.size(1) > 32 else 3136
        if getattr(self, "compact", False) and e.size(1) <= 32:
            # Inactive positions are replaced by the learned mask. Omit only those exact zeros.
            idx = legal.any(-1).nonzero()
            row, col = idx.unbind(1)
            # Keep batched exchange for teacher and dense inputs.
            if len(idx) < x.size(0) * x.size(1) // 2:
                h = (x[row, col, :, None, :] @ k[row].mT).squeeze(-2) + self.qa(
                    q[row, col].float()
                )
                a, c, v = (
                    self.qkv(h)
                    .reshape(len(idx), e.size(1), 3, 4, 16)
                    .permute(2, 0, 3, 1, 4)
                    .unbind()
                )
                mask = bias[row, None].masked_fill(
                    ~legal[row, col, None, None, :], -torch.inf
                )
                z = F.scaled_dot_product_attention(a, c, v, attn_mask=mask)
                value = self.read(
                    (
                        r[inv[row, col]]
                        @ (h + self.out(z.transpose(1, 2).reshape_as(h)))
                    ).flatten(1)
                )
                return x.new_zeros(*x.shape[:2], 128).index_put(
                    (row, col), value
                ), legal.any(-1)
        chunks = []
        for start in range(0, x.size(1), size):
            s = slice(start, start + size)
            args = x[:, s], q[:, s], k, legal[:, s], bias, r[inv[:, s]]
            if size == 16 and torch.is_grad_enabled():
                chunks.append(checkpoint(self.exchange, *args, use_reentrant=False))
            else:
                chunks.append(self.exchange(*args))
        return torch.cat(chunks, 1), legal.any(-1)

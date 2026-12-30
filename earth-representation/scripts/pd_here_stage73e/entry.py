"""Band-conditioned 4x4 dictionary entry. SAR inputs already use asinh."""

import torch
import torch.nn.functional as F
from pd_here_stage73.entry import bound
from pd_here_stage73d.entry import continuous_quadrature
from torch import nn

from .descriptor import Axis, entry_metadata


def planes(x, q, m, dn, s):
    x = x.float().masked_fill(~q, 0)
    calibrated = ~dn[:, None, :, None]
    a = torch.where(
        m[:, None, :, 6, None].bool(),
        (x - 300) / 20,
        torch.where(m[:, None, :, 7, None].bool(), x, (x / s).asinh()),
    )
    a = a.masked_fill(~(q & calibrated), 0)
    dims = (1, 3)
    count = q.sum(dims, keepdim=True).clamp_min(1)
    clipped = x
    for i in range(2):
        center = clipped.sum(dims, keepdim=True) / count
        delta = (clipped - center).masked_fill(~q, 0)
        scale = (delta.square().sum(dims, keepdim=True) / count).sqrt()
        if i == 0:
            clipped = (center + delta.clamp(-3 * scale, 3 * scale)).masked_fill(~q, 0)
    r = 4 * torch.tanh(((x - center) / scale.clamp_min(1e-12)).asinh() / 4)
    return r.masked_fill(calibrated | ~q | (scale <= 1e-12), 0), a


class Entry(nn.Module):
    def __init__(self, s=0.1):
        super().__init__()
        self.register_buffer("s", torch.tensor(float(s)))
        self.descriptor = Axis(18)
        self.generate = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 33))
        self.U = nn.Parameter(torch.empty(32, 128, 2, 4, 4))
        nn.init.normal_(self.U, std=0.12)
        self.mix = nn.Linear(128, 128)
        self.gain = nn.Parameter(torch.zeros(()))
        self.dim = 128

    def features(self, x, q, layouts):
        fixed, m, known, same, dn = entry_metadata(layouts, x.device)
        legal = q.any(-1)
        ok = legal.any(-1)
        with torch.autocast("cuda", enabled=False):
            # Pack the legal pattern before deduplication to avoid a row sort.
            n, _, b = legal.shape
            if b <= 32:
                bits = 1 << torch.arange(b, device=x.device)
                keys = (legal.long() * bits).sum(-1) + (
                    torch.arange(n, device=x.device)[:, None] << b
                )
                unique, inv = keys.unique(return_inverse=True)
                ids = unique >> b
                valid = (unique[:, None, None] & bits) != 0
                density = continuous_quadrature(
                    fixed[ids], known[ids], same[ids], valid
                )[:, 0][inv]
            else:
                density = continuous_quadrature(fixed, known, same, legal)
            raw = self.generate(torch.cat([fixed, self.descriptor(fixed, m)], -1))
            coef = F.normalize(raw[..., :32], dim=-1)
            scores = raw[:, None, :, 32] + density.clamp_min(1e-30).log()
            alpha = scores.masked_fill(~legal, -1e30).softmax(-1) * legal
            r, a = planes(x, q, m, dn, self.s)
        # Contract dictionary once per band, then reduce all weighted patches.
        z = 0
        for j in range(0, x.size(2), 32):
            sl = slice(j, j + 32)
            kernel = (
                (coef[:, sl] @ self.U.flatten(1))
                .unflatten(-1, (128, 32))
                .transpose(-1, -2)
            )
            vals = torch.cat([r[:, :, sl], a[:, :, sl]], -1) * alpha[:, :, sl, None]
            z = z + torch.bmm(vals.flatten(2), kernel.flatten(1, 2))
        return z.float(), ok

    def forward(self, x, q, layouts, prepared=None):
        z, ok = self.features(x, q, layouts)
        with torch.autocast("cuda", enabled=False):
            return bound(self.mix(z), self.gain), ok

    @torch.no_grad()
    def ridge(self, batches, alpha: float = 1e-3):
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

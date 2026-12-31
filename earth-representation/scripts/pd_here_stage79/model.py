"""Stage 79: directional physical response fitting and a two-scale conditional readout."""

from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F
from pd_here.spec import STAGE76, build
from pd_here_stage76.model import UnifiedHead

SPEC = replace(STAGE76, cross_loss_mode="huber_unc")


def fit_response(src, dst, valid, comp):
    """Ridge fit the target electromagnetic response on comparable, visible bands.
    These are physical descriptors, not reference-scene coordinates.
    """
    with torch.autocast("cuda", enabled=False):
        s, t = [F.normalize(x[..., :64].float(), dim=-1) for x in (src, dst)]
        mask = comp[:, 0].bool() & valid[:, None, :]
        design = s[:, None] * mask[..., None]
        gram = design @ design.transpose(-1, -2)
        rhs = design @ t.unsqueeze(-1)
        eye = torch.eye(s.size(1), device=s.device)
        w = torch.linalg.solve_ex(gram + 0.1 * eye, rhs).result
        fitted = (design.transpose(-1, -2) @ w).squeeze(-1)
        return torch.cat([fitted, t - fitted, mask.any(-1, True).float()], -1)


class Readout(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base

    def forward(self, levels, deep_only=False):
        result = self.base(levels, deep_only)
        deep = result if deep_only else result[1]
        # Source context only. The same area operator subsequently reads both streams.
        context = deep.float().mean(1, keepdim=True).to(deep.dtype)
        field = torch.cat([deep, context.expand_as(deep)], -1)
        return field if deep_only else (result[0], field)


class Head(UnifiedHead):
    def __init__(self, base):
        super().__init__()
        self.load_state_dict(base.state_dict())
        self.response = nn.Sequential(
            nn.Linear(129, 128), nn.GELU(), nn.Linear(128, 256)
        )
        self.local = nn.Linear(256, 128, bias=False)
        self.kernel = nn.Linear(256, 128)
        nn.init.normal_(self.kernel.weight, std=0.001)
        nn.init.zeros_(self.kernel.bias)
        # Retain only the mean output of the P1A background head.
        previous = self.film.out
        self.film.out = nn.Linear(256, 1)
        self.film.out.load_state_dict(
            {k: v[:1] for k, v in previous.state_dict().items()}
        )

    def encode(self, src, dst, valid, comp, dt):
        base = super().encode(src, dst, valid, comp, dt)
        return base + self.response(fit_response(src, dst, valid, comp))

    def reconstruct(self, x, q, deep=False):
        return super().reconstruct(x[..., :256], q, deep)

    def cross(self, x, q, geo):
        cell, context = x.chunk(2, -1)
        # A single background per prediction band, independent of cell position.
        bg = self.film(context, self.condition(q, torch.zeros_like(geo), 2))
        delta = self.local(cell - context)
        detail = (delta * self.kernel(self.condition(q, geo, 2))).sum(-1)
        return torch.stack([bg + detail, detail], -1)


def create(pretrained=True):
    net = build(SPEC, pretrained)
    with torch.random.fork_rng(devices=[]):
        net.head = Head(net.head)
        net.readout = Readout(net.readout)
    return net.cuda()

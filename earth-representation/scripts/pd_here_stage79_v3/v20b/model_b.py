"""Double-online contrast. No queue, momentum keys, or cross-step state."""

import torch
from torch.nn import functional as F

from ..contrast20 import Head, contrast
from ..model import Model, area_read
from ..xjepa import Joint19


def in_batch(arrows, features, diagnostic=None):
    # Only registered targets are eligible, including on one-way NAIP rows.
    losses = []
    for i, j, bucket, site, parent, other in arrows:
        q, pi = features[i]
        k = features[j][0]
        remote = [
            features[r][0].detach()
            for _, r, b, s, p, _ in arrows
            if b == bucket and s != site and p not in (parent, other)
        ]
        bank = torch.cat(remote, 0) if remote else None
        losses.append(contrast(q, k, bank, pi))
        if diagnostic is not None:
            diagnostic.append((q, k, bank, pi))
    return torch.stack(losses)


class JointB(Joint19):
    def __init__(self, pretrained=True):
        Model.__init__(self, pretrained, "phys", "base", "single")
        self.cross_latent = None
        with torch.random.fork_rng(devices=[]):
            self.predictor = Head(self.encoder.widths, "route_b")

    def pair_loss(self, b, accel=None, diagnostic=None):
        if accel is None:
            levels, _ = self.encoder(b.full, True)
        else:
            h, _ = self.encoder.tokens(b.full, True)
            levels = accel.student_backbone(h, slot=1)
        features = {}
        for c, u, v, (ids, row, col, w, pi) in b.maps:
            f = c ^ 1
            fine = area_read(levels[v][f : f + 1], (row, col, w), len(ids))
            for index, x, lv in ((c, levels[u][c, ids], u), (f, fine, v)):
                features[index] = (F.normalize(self.predictor.g(x, lv), dim=-1), pi)
        # Keep all graph output gradients defined even for coarse-only batches.
        return in_batch(b.arrows, features, diagnostic) + sum(
            h[0, 0, 0] * 0 for h in levels
        )

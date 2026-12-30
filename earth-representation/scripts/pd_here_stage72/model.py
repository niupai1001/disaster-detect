"""Stage 72 model: Native Swin-Base-22K with EntryIso (256->128), C2 CoordJEPAPredictor, 3-axis distance encoder, and discardable InfoNCE head."""

from __future__ import annotations

from copy import deepcopy
from unittest.mock import patch

import torch
from pd_here_stage68 import model as base68
from torch import nn

from .entry import EntryIso


class Encoder(base68.Encoder):
    """Native Swin-Base-22K with Stage 72 Coordinate-Isometric EntryIso (256 -> 128)."""

    def __init__(self, pretrained: bool = False, learned: bool = False, film_mode: str = "none"):
        with patch.object(base68, "Entry", EntryIso):
            super().__init__(pretrained=pretrained, learned=learned, film_mode=film_mode)


class Predictor(nn.Module):
    """Stage 72 full predictor: Encoder + EMA Teacher + Render Decoder + C2 CoordJEPA + Distance Encoder + Discardable InfoNCE head."""

    def __init__(self, pretrained: bool = False):
        super().__init__()
        self.encoder = Encoder(pretrained=pretrained)
        self.teacher = deepcopy(self.encoder).eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.render = base68.Decoder()
        self.jepa = base68.CoordJEPAPredictor(width=512, bottleneck=256, depth=2)
        # Zero-init relative Euclidean distance encoder [||dE||, ||dS||, ||dT||, ||dP||] -> 256
        self.dist_embed = nn.Sequential(
            nn.Linear(4, 64),
            nn.GELU(),
            nn.Linear(64, 256),
        )
        nn.init.zeros_(self.dist_embed[-1].weight)
        nn.init.zeros_(self.dist_embed[-1].bias)
        # Discardable lightweight InfoNCE projector on C2 (512 -> 256 -> 128)
        self.nce_proj = nn.Sequential(
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, 128),
        )
        self.jepa_levels = "c2"
        self.mixed_heads = False

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher.eval()
        return self

    @torch.no_grad()
    def sync_teacher(self):
        self.teacher.load_state_dict(self.encoder.state_dict())
        self.teacher.eval()

    @torch.no_grad()
    def ema(self, progress: float):
        import math

        p = min(1.0, max(0.0, float(progress)))
        m = 0.996 + 0.002 * (1.0 - math.cos(math.pi * p))
        torch._foreach_lerp_(
            list(self.teacher.parameters()),
            list(self.encoder.parameters()),
            1.0 - m,
        )
        return m

    def predict_c2_with_dist(self, c2, vis_support, disp, dist4, valid):
        pred = self.jepa
        cond = pred.coord_embed(disp) + self.dist_embed(dist4)
        x = pred.in_proj(c2)
        has_vis = (vis_support > 0)[..., None]
        tokens = torch.where(has_vis, x, pred.mask_query.expand_as(x)) + pred.pos_emb + cond[:, None]
        for blk in pred.blocks:
            tokens = blk(tokens, cond, valid).masked_fill(~valid[..., None], 0)
        return pred.out_proj(pred.out_norm(tokens)).masked_fill(~valid[..., None], 0)

    def forward(self, batch, arm: str = "full", step: int = 0):
        from .objective import objectives

        return objectives(self, batch, arm, step)

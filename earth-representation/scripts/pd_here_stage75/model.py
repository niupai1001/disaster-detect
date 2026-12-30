"""Single-source Swin and independent physical and native latent paths."""

from __future__ import annotations

import math
from copy import deepcopy

import torch
import torch.nn.functional as F
from eo_unified_prediction_v1.physics import Descriptor
from pd_here_stage68.data import evidence
from pd_here_stage68.model import State
from pd_here_stage73 import ROOT
from pd_here_vnext.backbone import Encoder as Swin
from torch import nn

from .entry import Entry

LEVEL_DIMS = (128, 256, 512, 1024)
SIDES = (56, 28, 14, 7)


class Encoder(Swin):
    def __init__(self, pretrained=False, s=0.1):
        super().__init__(pretrained)
        del self.fusion
        self.amp = True
        self.config = {"s": float(s)}
        self.entry = Entry(s)
        if pretrained:
            # Swin.__init__ verifies this file against the official SHA before loading layers.
            path = (
                ROOT
                / "weights/pd_here_s60/swin_base_patch4_window7_224_22k/official.pth"
            )
            state = torch.load(path, map_location="cpu", weights_only=False)
            self.entry.init_swin(state.get("model", state))
        nn.init.normal_(self.mask, std=0.02)

    def tokens(self, x, q, layouts, prepared=None):
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=self.training and self.amp
        ):
            z, ok = self.entry(x, q, layouts, prepared)
        mask = self.mask
        return torch.where(ok[..., None], z, mask).view(len(x), 56, 56, 128)

    def pyramid(self, x, q, layouts, depth=4, prepared=None, pitch=None):
        h = self.tokens(x, q, layouts, prepared=prepared)
        h = h.float()
        levels = []
        for i in range(depth):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                h = self.layers[i](h)
            h = h.float()
            levels.append(self.exits[i](h.flatten(1, 2)))
        return levels, None, None

    def forward(self, v):
        v = evidence(v)
        x, q = [z.to(self.mask.device) for z in v.packed()]
        levels = self.pyramid(x, q, (v.bands,))[0]
        w = q.any(2).float().mean(-1).view(1, 1, 56, 56)
        return State(v, levels, [F.avg_pool2d(w, 2**i).flatten() for i in range(4)])


class PhysicalReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.projs = nn.ModuleList(nn.Linear(d, 128) for d in LEVEL_DIMS)
        self.fine = nn.Sequential(nn.Conv2d(512, 256, 1), nn.GELU())
        self.refine = nn.Conv2d(256, 256, 3, padding=1)
        self.scale = nn.Parameter(torch.full((1, 256, 1, 1), 1e-4))
        self.coarse = nn.Sequential(nn.Conv2d(256, 256, 1), nn.GELU())
        self.to(memory_format=torch.channels_last)

    def forward(self, levels, deep_only=False):
        maps = [
            None
            if deep_only and i < 2
            else self.projs[i](x)
            .transpose(1, 2)
            .reshape(len(x), 128, SIDES[i], SIDES[i])
            for i, x in enumerate(levels)
        ]

        def up(x, n):
            return F.interpolate(x, size=n, mode="bilinear", align_corners=False)

        deep = (
            self.coarse(torch.cat([maps[2], up(maps[3], 14)], 1))
            .flatten(2)
            .transpose(1, 2)
        )
        if deep_only:
            return deep
        fine = self.fine(torch.cat([maps[0]] + [up(x, 56) for x in maps[1:]], 1))
        fine = fine + self.refine(fine) * self.scale.to(fine.dtype)
        return fine.flatten(2).transpose(1, 2), deep


class NativePredictor(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.feature = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.condition = nn.Linear(256, d)
        self.cross_condition = nn.Linear(256, d)
        self.out = nn.Sequential(nn.GELU(), nn.Linear(d, d))

    def forward(self, x, q):
        return self.out(self.feature(x) * (1 + self.condition(q)[:, None]))


class CrossFiLM(nn.Module):
    """A content-dependent response for one aligned ground cell."""

    def __init__(self):
        super().__init__()
        self.content = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 256))
        self.modulation = nn.Linear(256, 512)
        self.out = nn.Linear(256, 1)
        nn.init.normal_(self.modulation.weight, std=0.002)
        nn.init.zeros_(self.modulation.bias)
        nn.init.normal_(self.out.weight, std=0.01)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, c):
        gamma, beta = self.modulation(c).chunk(2, -1)
        return self.out(F.gelu((1 + gamma) * self.content(x) + beta)).squeeze(-1)


class UnifiedHead(nn.Module):
    def __init__(self, cross_head="linear"):
        super().__init__()
        self.physics = Descriptor()
        self.identity = nn.Embedding(7 * 16, 200)
        self.self_query = nn.Sequential(
            nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 256)
        )
        self.endpoint = nn.Sequential(
            nn.Linear(200, 128), nn.GELU(), nn.Linear(128, 128)
        )
        self.relation = nn.Sequential(
            nn.Linear(453, 256), nn.GELU(), nn.Linear(256, 256)
        )
        self.role = nn.Embedding(5, 256)
        self.position = nn.Sequential(nn.Linear(4, 64), nn.GELU(), nn.Linear(64, 256))
        self.norm = nn.LayerNorm(256)
        self.physical = nn.Linear(256, 257)
        self.native = nn.ModuleList(NativePredictor(d) for d in LEVEL_DIMS[2:])
        self.register_buffer(
            "subpixel",
            torch.cartesian_prod(torch.arange(4), torch.arange(4)).float() / 4 - 0.375,
        )
        nn.init.normal_(self.physical.weight, std=0.01)
        nn.init.zeros_(self.physical.bias)
        if cross_head not in ("linear", "film"):
            raise ValueError(cross_head)
        with torch.random.fork_rng(devices=[]):
            self.film = CrossFiLM() if cross_head == "film" else None

    def self_encode(self, b):
        with torch.autocast("cuda", enabled=False):
            desc = self.physics(b.layouts, [v.pitch for v in b.views])
            # Only E and S are exposed. Neither absolute dates nor windows enter this path.
            desc = torch.cat([desc[..., :128], torch.zeros_like(desc[..., 128:])], -1)
        h = self.endpoint(desc)
        valid = b.visible.any((1, 3))
        start = (h * valid[..., None]).sum(1) / valid.sum(1, True).clamp_min(1)
        return self.self_query(torch.cat([start[:, None].expand_as(h), h], -1))

    def describe(self, views, layouts):
        with torch.autocast("cuda", enabled=False):
            return self.physics(
                layouts,
                [v.pitch for v in views],
                [v.date for v in views],
                [v.window for v in views],
            )

    def encode(self, src, dst, valid, comp, dt):
        # Masked comparable deltas, never subtract unlike quantities.
        weights = comp.float() * valid[:, None, None, :]
        count = weights.sum(-1, True)

        def axes(v):
            return v[..., :192].unflatten(-1, (3, 64)).transpose(1, 2)

        with torch.autocast("cuda", enabled=False):
            delta = (axes(dst) - weights @ axes(src) / count.clamp_min(1)) * (count > 0)
        endpoint = self.endpoint(src)
        start = (endpoint * valid[..., None]).sum(1) / valid.sum(1, True).clamp_min(1)
        end = endpoint if src is dst else self.endpoint(dst)
        fields = [
            start[:, None].expand_as(end),
            end,
            delta.transpose(1, 2).flatten(2),
            (count[..., 0] > 0).transpose(1, 2),
            dt[:, None].expand(-1, dst.size(1), -1),
        ]
        return self.relation(torch.cat(fields, -1))

    def condition(self, q, geo, role):
        return self.norm(q + self.role.weight[role] + self.position(geo))

    def reconstruct(self, x, q, deep=False):
        k = 2.0 if deep else 0.0
        geo = torch.cat([self.subpixel, torch.full_like(self.subpixel, k)], 1)
        wb = self.physical(self.condition(q[:, :, None], geo, int(deep)))
        return torch.einsum("nld,nbpd->nlbp", x, wb[..., :256]) + wb[..., 256][:, None]

    def cross(self, x, q, geo):
        c = self.condition(q, geo, 2)
        if self.film is not None:
            return self.film(x, c)
        wb = self.physical(c)
        return (x * wb[:, :256]).sum(-1) + wb[:, 256]

    def latent(self, x, q, level, geo):
        cond = self.condition(q, geo, level + 1)
        head = self.native[level - 2]
        if x.ndim == 3:
            return head(x, cond)
        return head.out(head.feature(x) * (1 + head.cross_condition(cond)))


class Predictor75(nn.Module):
    def __init__(self, pretrained=True, s=0.1, arm="f", cross_head="linear"):
        self.arm = arm
        super().__init__()
        self.encoder = Encoder(pretrained, s)
        self.teacher = deepcopy(self.encoder).eval().requires_grad_(False)
        self.readout = PhysicalReadout()
        self.cross_head = cross_head
        self.head = UnifiedHead(cross_head)
        self.register_buffer("s_refl", torch.tensor(float(s)))

    def initialize(self):
        self.encoder.entry.initialize_residual()
        self.teacher.entry.load_state_dict(self.encoder.entry.state_dict())
        return self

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

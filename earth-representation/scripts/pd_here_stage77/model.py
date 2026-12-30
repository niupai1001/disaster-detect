"""Stage 77 Single-Source Swin with switchable Joint Observation Token Entry and preserved Stage 76 heads."""

from __future__ import annotations

import math
from copy import deepcopy

import torch
import torch.nn.functional as F
from eo_unified_prediction_v1.physics import Descriptor
from pd_here_stage68.data import evidence
from pd_here_stage68.model import State
from pd_here_stage73 import ROOT
from pd_here_stage76.entry import Entry as LegacyStage76Entry
from pd_here_stage76.model import (
    LEVEL_DIMS,
    SIDES,
    CrossFiLM,
    NativePredictor,
    PhysicalReadout,
)
from pd_here_vnext.backbone import Encoder as Swin
from torch import nn

from . import ENTRY_MODE_DEFAULT
from .entry import JointObservationEntry


class Encoder(Swin):
    def __init__(
        self,
        pretrained: bool = False,
        s: float = 0.15,
        entry_mode: str = ENTRY_MODE_DEFAULT,
    ):
        super().__init__(pretrained)
        del self.fusion
        if entry_mode not in ("joint_observation_v1", "stage76_legacy"):
            raise ValueError(f"Unsupported entry_mode: {entry_mode!r}")
        self.amp = True
        self.teacher_amp = False
        self.entry_mode = entry_mode
        self.config = {"s": float(s), "entry_mode": entry_mode}
        self.entry = (
            JointObservationEntry(s)
            if entry_mode == "joint_observation_v1"
            else LegacyStage76Entry(s)
        )
        if pretrained:
            path = (
                ROOT
                / "weights/pd_here_s60/swin_base_patch4_window7_224_22k/official.pth"
            )
            state = torch.load(path, map_location="cpu", weights_only=False)
            self.entry.init_swin(state.get("model", state))
        nn.init.normal_(self.mask, std=0.02)

    def tokens(
        self,
        x,
        q,
        layouts,
        prepared=None,
        pitch=None,
        dates=None,
        windows=None,
        mask=None,
        r_override=None,
        spatial_chunk=None,
    ):
        if self.entry_mode == "joint_observation_v1":
            with torch.autocast(
                "cuda",
                dtype=torch.bfloat16,
                enabled=self.amp and (self.training or self.teacher_amp),
            ):
                z, ok = self.entry(
                    x,
                    q,
                    layouts,
                    prepared=prepared,
                    pitch=pitch,
                    dates=dates,
                    windows=windows,
                    mask=mask,
                    r_override=r_override,
                    spatial_chunk=spatial_chunk,
                )
        else:
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=self.training and self.amp
            ):
                z, ok = self.entry(x, q, layouts, prepared)
        side = round(math.sqrt(z.size(1)))
        return torch.where(ok[..., None], z, self.mask).view(len(x), side, side, 128)

    def pyramid(
        self,
        x,
        q,
        layouts,
        depth: int = 4,
        prepared=None,
        pitch=None,
        dates=None,
        windows=None,
        mask=None,
        r_override=None,
        spatial_chunk=None,
    ):
        h = self.tokens(
            x,
            q,
            layouts,
            prepared=prepared,
            pitch=pitch,
            dates=dates,
            windows=windows,
            mask=mask,
            r_override=r_override,
            spatial_chunk=spatial_chunk,
        )
        h = h.float()
        levels = []
        for i in range(depth):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                h = self.layers[i](h)
            h = h.float()
            levels.append(self.exits[i](h.flatten(1, 2)))
        return levels, None, None

    def forward(self, v):
        """Strict single-source deployment interface (works with or without date)."""
        v = evidence(v)
        x, q = [z.to(self.mask.device) for z in v.packed()]
        levels = self.pyramid(
            x,
            q,
            (v.bands,),
            pitch=[v.pitch],
            dates=[v.date],
            windows=[v.window],
        )[0]
        w = q.any(2).float().mean(-1).view(1, 1, 56, 56)
        return State(v, levels, [F.avg_pool2d(w, 2**i).flatten() for i in range(4)])


class UnifiedHead77(nn.Module):
    """Exact Stage 76 UnifiedHead layout using versioned physics descriptor (`v2` for joint_observation_v1)."""

    def __init__(self, cross_head: str = "film", physics_version: str = "v2"):
        super().__init__()
        self.physics_version = physics_version
        self.physics = Descriptor(version=physics_version)
        self.identity = nn.Embedding(32 * 16, 200)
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
        if cross_head != "film":
            raise ValueError(cross_head)
        with torch.random.fork_rng(devices=[]):
            self.film = CrossFiLM()

    def self_encode(self, b):
        with torch.autocast("cuda", enabled=False):
            desc = self.physics(b.layouts, [v.pitch for v in b.views])
            # Preserve exact Stage 76 self_query boundary: E and S only, T/flags/grid zeroed.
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
        return self.film(x, c)

    def latent(self, x, q, level, geo):
        cond = self.condition(q, geo, level + 1)
        head = self.native[level - 2]
        if x.ndim == 3:
            return head(x, cond)
        return head.out(head.feature(x) * (1 + head.cross_condition(cond)))


class Predictor77(nn.Module):
    def __init__(
        self,
        pretrained: bool = True,
        s: float = 0.15,
        arm: str = "f",
        cross_head: str = "film",
        entry_mode: str = ENTRY_MODE_DEFAULT,
    ):
        self.arm = arm
        self.entry_mode = entry_mode
        super().__init__()
        self.encoder = Encoder(pretrained, s=s, entry_mode=entry_mode)
        self.teacher = deepcopy(self.encoder).eval().requires_grad_(False)
        self.teacher.teacher_amp = False  # Match Stage 76 eval-mode entry precision.
        self.readout = PhysicalReadout()
        self.cross_head = cross_head
        phys_ver = "v2" if entry_mode == "joint_observation_v1" else "v1"
        self.head = UnifiedHead77(cross_head, physics_version=phys_ver)
        self.register_buffer("s_refl", torch.tensor(float(s)))

    def initialize(self):
        if self.entry_mode == "stage76_legacy":
            self.encoder.entry.initialize_residual()
            self.teacher.entry.load_state_dict(self.encoder.entry.state_dict())
        return self

    def train(self, mode: bool = True):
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


__all__ = ["Encoder", "LEVEL_DIMS", "Predictor77", "SIDES", "UnifiedHead77"]

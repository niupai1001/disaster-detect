"""Stage 68 model: Native 4-level Swin-B (no P, no FiLM), V-JEPA 2-AC narrow-bottleneck coord predictor, high-capacity 60-A bilinear coord renderer."""

import math
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from pd_here_vnext.backbone import Encoder as Swin
from timm.models.swin_transformer import WindowAttention
from torch import nn

from pd_here_stage68.data import evidence

from .coordinates import DOMAINS
from .entry import Entry


@contextmanager
def backbone_math(tf32):
    if tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
    try:
        yield
    finally:
        if tf32:
            torch.backends.cuda.matmul.allow_tf32 = False


class MetricWindow(WindowAttention):
    fast = False

    def forward(self, x, mask=None):
        if not self.fast:
            return super().forward(x, mask)
        n, l, d = x.shape
        q, k, v = (
            self.qkv(x)
            .view(n, l, 3, self.num_heads, -1)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        logits = (q @ k.mT).float().view(
            -1, self.windows, self.num_heads, l, l
        ) * self.scale
        extra = (
            self.radial[:, None, None, None]
            * self.metric_gain[None, :, None, None]
            * self.distance
        )
        bias = super()._get_rel_pos_bias().float() + extra
        logits = logits + bias[:, None]
        if mask is not None:
            logits = logits + mask[None, :, None].float()
        attn = logits.softmax(-1, dtype=torch.float32).flatten(0, 1)
        z = self.attn_drop(attn.to(v.dtype)) @ v
        return self.proj_drop(self.proj(z.transpose(1, 2).reshape(n, l, d)))

    def _get_rel_pos_bias(self):
        base = super()._get_rel_pos_bias()
        extra = (
            self.radial[:, None, None, None]
            * self.metric_gain[None, :, None, None]
            * self.distance
        )
        return base + extra.repeat_interleave(self.windows, 0)


@dataclass
class State:
    v: object
    levels: list
    support: list


class Encoder(Swin):
    """Native Swin-Base-22K with Stage 68 Entry, MetricWindow spatial bias, zero FiLM, zero discardable P."""

    def __init__(self, pretrained=False, learned=False, film_mode="none"):
        if film_mode != "none":
            raise ValueError("Stage 68 keeps FiLM disabled by default")
        super().__init__(pretrained)
        del self.fusion
        self.entry = Entry()
        self.film_mode = film_mode
        self.bf16 = ()
        grid = torch.cartesian_prod(torch.arange(7), torch.arange(7)).float()
        dist = -0.5 * (grid[:, None] - grid[None, :]).square().sum(-1)
        for i, layer in enumerate(self.layers):
            for blk in layer.blocks:
                a = blk.attn
                a.__class__ = MetricWindow
                a.windows = (8 >> i) ** 2
                a.register_buffer("distance", dist, persistent=False)
                a.metric_gain = nn.Parameter(torch.zeros(a.num_heads))
                a.fused_attn = True

    def configure(self, stats):
        for k, v in stats.items():
            self.entry.stats[DOMAINS.index(k)] = self.entry.stats.new_tensor(v[:2])

    def pyramid(self, x, q, layouts, depth=4, prepared=None, pitch=None):
        with torch.autocast("cuda", enabled=False):
            z, ok = self.entry(x, q, layouts, prepared)
        h = torch.where(ok[..., None], z, self.mask).view(len(x), 56, 56, 128)
        radial = (
            (pitch if pitch is not None else h.new_full((len(x),), 10.0)) / 10.0
        ).square()
        levels = []
        for i, layer in enumerate(self.layers):
            if i == depth:
                break
            for blk in layer.blocks:
                blk.attn.radial = radial
            with (
                torch.autocast("cuda", dtype=torch.bfloat16, enabled=i in self.bf16),
                backbone_math(getattr(self, "tf32", False)),
            ):
                if getattr(self, "late", None) is not None and i == 2:
                    h = layer.downsample(h)
                    for j, block in enumerate(layer.blocks):
                        with torch.autocast(
                            "cuda", dtype=torch.bfloat16, enabled=j >= self.late
                        ):
                            h = block(h)
                else:
                    h = layer(h)
            h = h.float()
            levels.append(self.exits[i](h.flatten(1, 2)))
        return levels, None, None

    def encode(self, values, qa, coords, layouts, indices, depth=4):
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with (
            torch.autocast("cuda", enabled=False),
            sdpa_kernel([SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION]),
        ):
            ids, valid = indices[0]

            def restore(t):
                out = t.new_zeros((len(t), 3137, *t.shape[2:]))
                return out.scatter(
                    1,
                    ids.long().masked_fill(~valid, 3136)[..., None, None].expand_as(t),
                    t,
                )[:, :3136]

            span = coords[:, 0, 0, 2:4].float().exp2() / 8
            pitch = span.amin(-1).to(values.device)
            if not (pitch.isfinite() & (pitch > 0)).all():
                raise ValueError("invalid metric grid")
            return self.pyramid(
                restore(values), restore(qa), layouts, depth, pitch=pitch
            )[0]

    def forward(self, v):
        v = evidence(v)
        x, q = v.packed()
        dev = self.mask.device
        levels = self.pyramid(
            x.to(dev), q.to(dev), (v.bands,), pitch=self.mask.new_tensor([v.pitch])
        )[0]
        s = q.any(2).float().mean(-1).reshape(1, 1, 56, 56).to(dev)
        return State(v, levels, [F.avg_pool2d(s, 2**i).flatten() for i in range(4)])


class NarrowPredictorBlock(nn.Module):
    """Lightweight narrow-bottleneck Transformer block (dim=256, 4 heads) with coordinate-displacement AdaLN."""

    def __init__(self, dim=256, heads=4):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )
        # AdaLN modulation conditioned on 3-axis coordinate displacement (zero-init residual)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 4 * dim))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)
        nn.init.normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.proj.bias)
        nn.init.normal_(self.mlp[-1].weight, std=0.02)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x, cond, valid):
        s1, b1, s2, b2 = self.ada(cond).chunk(4, -1)
        h = self.norm1(x) * (1.0 + s1[:, None]) + b1[:, None]
        n, l, d = h.shape
        q, k, v = (
            self.qkv(h)
            .reshape(n, l, 3, self.heads, d // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        z = (
            F.scaled_dot_product_attention(
                q, k, v, attn_mask=valid[:, None, :, None] & valid[:, None, None, :]
            )
            .transpose(1, 2)
            .reshape(n, l, d)
        )
        x = x + self.proj(z)
        h2 = self.norm2(x) * (1.0 + s2[:, None]) + b2[:, None]
        x = x + self.mlp(h2)
        return x


class CoordJEPAPredictor(nn.Module):
    def __init__(self, width=512, bottleneck=256, depth=2):
        super().__init__()
        self.in_proj = nn.Linear(width, bottleneck)
        self.coord_embed = nn.Sequential(
            nn.Linear(195, bottleneck),
            nn.GELU(),
            nn.Linear(bottleneck, bottleneck),
        )
        self.pos_emb = nn.Parameter(
            torch.randn(1, 196 if width == 512 else 49, bottleneck) * 0.02
        )
        self.mask_query = nn.Parameter(torch.randn(1, 1, bottleneck) * 0.02)
        self.blocks = nn.ModuleList(
            NarrowPredictorBlock(bottleneck, heads=4) for _ in range(depth)
        )
        self.out_norm = nn.LayerNorm(bottleneck)
        self.out_proj = nn.Linear(bottleneck, width)
        nn.init.normal_(self.out_proj.weight, std=0.01)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, c2, vis_support, disp, valid):
        cond = self.coord_embed(disp)
        x = self.in_proj(c2)
        # Masked tokens receive clean learnable query token + pos + coord condition; visible tokens keep context
        has_vis = (vis_support > 0)[..., None]
        tokens = (
            torch.where(has_vis, x, self.mask_query.expand_as(x))
            + self.pos_emb
            + cond[:, None]
        )
        for blk in self.blocks:
            tokens = blk(tokens, cond, valid).masked_fill(~valid[..., None], 0)
        return self.out_proj(self.out_norm(tokens)).masked_fill(~valid[..., None], 0)


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(128, 128, 3, padding=1),
        )

    def forward(self, x):
        return x + self.layers(x)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        from .coordinates import H

        self.register_buffer("axis", torch.tensor(H[3]), persistent=False)
        self.proj = nn.ModuleList(nn.Linear(w, 128) for w in Encoder.widths)
        self.cross = nn.Conv2d(128, 64, 1)
        self.top = Residual()
        self.merge = nn.ModuleList(
            nn.Sequential(nn.Conv2d(256, 128, 1), Residual()) for _ in range(3)
        )
        self.sub = nn.ModuleList(
            nn.Sequential(nn.Conv2d(128, 64 * 16, 1), nn.PixelShuffle(4))
            for _ in range(2)
        )
        self.query = nn.Sequential(nn.Linear(195, 128), nn.GELU(), nn.Linear(128, 65))

    def field(self, levels, deep_only=False):
        def proj(i):
            return self.proj[i](levels[i]).mT.reshape(
                len(levels[i]), 128, 56 >> i, 56 >> i
            )

        h = self.top(proj(3))
        for i in (2, 1, 0):
            h = self.merge[i](
                torch.cat(
                    (F.interpolate(h, scale_factor=2, mode="nearest"), proj(i)), 1
                )
            )
            if i == 2:
                if deep_only:
                    return h
                deep = self.sub[1](h)
        return self.sub[0](h), deep

    def forward(self, field, p, ratio):
        coords = p.clone()
        coords[..., 64:128] += self.axis * ratio.log()[..., None] * p[..., 193:194]
        w = self.query(coords)
        return ((w[..., :64] @ field.flatten(2)) / 8 + w[..., 64:]).unflatten(
            -1, field.shape[-2:]
        )


class Predictor(nn.Module):
    """Complete Stage 68 training wrapper (only `teacher` / `encoder` is exported for single-source deployment)."""

    def __init__(self, pretrained=False):
        super().__init__()
        self.encoder = Encoder(pretrained)
        self.teacher = deepcopy(self.encoder).requires_grad_(False).eval()
        self.render = Decoder()
        self.jepa3 = CoordJEPAPredictor(1024)
        self.jepa_levels = "c2c3"
        self.jepa = CoordJEPAPredictor()

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    @torch.no_grad()
    def ema(self, progress):
        momentum = 0.996 + 0.002 * (1 - math.cos(math.pi * progress))
        torch._foreach_lerp_(
            list(self.teacher.parameters()),
            list(self.encoder.parameters()),
            1 - momentum,
        )

    def forward(self, batch, arm="paired_phys", step=0):
        from .objective import objectives

        return objectives(self, batch, arm, step)

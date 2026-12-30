import math
from copy import deepcopy

import torch
import torch.nn.functional as F
from pd_here_stage68.data import evidence
from pd_here_stage68.entry import Entry as Legacy
from pd_here_stage68.model import State
from pd_here_vnext.backbone import Encoder as Swin
from torch import nn

from . import ROOT
from .entry import Entry, bound, metadata


def zero(m):
    nn.init.zeros_(m.weight)
    nn.init.zeros_(m.bias)
    return m


def conditioned_block(block, x, scale, bias):
    h = block.norm1(x) * (1 + scale) + bias
    x = x + block.drop_path1(block._attn(h))
    shape = x.shape
    x = x.flatten(1, 2)
    return (x + block.drop_path2(block.mlp(block.norm2(x)))).reshape(shape)


class Encoder(Swin):
    def __init__(
        self,
        pretrained=False,
        learned=False,
        entry_mode="new_73",
        rs_mode="c2_c1",
        enable_reinject=False,
        s=0.1,
        drop=0.1,
        entry_init="fresh",
        entry_ref="legacy",
    ):
        super().__init__(pretrained)
        del self.fusion
        self.amp = False
        self.config = {
            "entry_mode": entry_mode,
            "rs_mode": rs_mode,
            "enable_reinject": enable_reinject,
            "s": s,
            "drop": drop,
        }
        new_entry = Entry(s, drop)
        if entry_ref == "fixed":
            new_entry.enable_fixed()
            self.config["entry_ref"] = entry_ref
        elif entry_ref != "legacy":
            raise ValueError(entry_ref)
        with torch.random.fork_rng(devices=[]):
            self.entry = new_entry if entry_mode == "new_73" else Legacy()
        if entry_mode != "new_73":
            # Verified Stage 68 training-panel domain stats (prevents raw 304K thermal blowup on fresh legacy control).
            self.entry.stats.copy_(
                self.entry.stats.new_tensor(
                    [
                        [0.13916015625, 0.1929931640625],
                        [0.033011939376592636, 0.06521419435739517],
                        [304.25, 17.25],
                        [0.315673828125, 0.38666123151779175],
                        [0.0, 1.0],
                        [0.0, 1.0],
                    ]
                )
            )
        if pretrained and entry_init == "stage68_ckpt":
            if entry_mode == "new_73":
                raise ValueError("stage68_ckpt is for legacy entries only")
            ck = torch.load(
                ROOT / "training-runs/pd_here/stage68_paired_phys_sub80/ema_last.pt",
                map_location="cpu",
                weights_only=False,
                mmap=True,
            )
            self.entry.load_state_dict(
                {k[6:]: v for k, v in ck["model"].items() if k.startswith("entry.")}
            )
        if entry_mode == "old_68_rms":
            self.gain = nn.Parameter(torch.zeros(()))
        nn.init.normal_(self.mask)
        self.film = nn.ModuleList(zero(nn.Linear(32, 2 * d)) for d in self.widths)
        self.side = nn.Linear(256, 128) if rs_mode == "c2_c1" else None
        self.G = nn.Sequential(
            nn.Linear(512 + (128 if self.side else 0), 128),
            nn.GELU(),
            nn.LayerNorm(128),
        )
        if enable_reinject:
            self.inject = nn.Linear(128, 512)
            self.a = nn.Parameter(torch.zeros(()))
        self.shallow = False

    def tokens(self, x, q, layouts, prepared=None):
        if self.config["entry_mode"] == "new_73":
            z, ok, c = self.entry(x, q, layouts, prepared=prepared)
            mask = bound(self.mask, self.entry.gain)
        else:
            z, ok = self.entry(x, q, layouts)
            w = q.any((1, 3)).float()
            meta_c = (
                prepared[0] if prepared is not None else metadata(layouts, x.device)
            )
            c = F.pad(
                (meta_c * w[..., None]).sum(1) / w.sum(1, True).clamp_min(1),
                (0, 12),
            )
            mask = self.mask
            if hasattr(self, "gain"):
                z = bound(z, self.gain)
                mask = bound(mask, self.gain)
        return torch.where(ok[..., None], z, mask).view(len(x), 56, 56, 128), c

    def stage(self, i, h, c, first=False, aux=False):
        layer = self.layers[i]
        scale, bias = (0.1 * self.film[i](c).tanh())[:, None, None].chunk(2, -1)
        if aux and i == 2 and not first:
            with torch.no_grad():
                h = layer.downsample(h)
                h = conditioned_block(layer.blocks[0], h, scale, bias)
                for blk in layer.blocks[1:-3]:
                    h = blk(h)
            h = h.detach()
            for blk in layer.blocks[-3:]:
                h = blk(h)
            return h
        h = layer.downsample(h)
        h = conditioned_block(layer.blocks[0], h, scale, bias)
        if not first:
            for blk in layer.blocks[1:]:
                h = blk(h)
        return h

    def pyramid(self, x, q, layouts, depth=4, prepared=None, pitch=None, aux=False):
        if aux:
            with torch.no_grad():
                h, c = self.tokens(x, q, layouts, prepared=prepared)
        else:
            h, c = self.tokens(x, q, layouts, prepared=prepared)
        levels = []
        r = None
        for i in range(depth):
            if aux and i < 2:
                with (
                    torch.no_grad(),
                    torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp),
                ):
                    h = self.stage(i, h, c, aux=aux)
            else:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                    h = self.stage(i, h, c, aux=aux)
            h = h.float()
            levels.append(
                self.exits[i](h.flatten(1, 2)).detach()
                if aux and i < 2
                else self.exits[i](h.flatten(1, 2))
            )
            if i == 2:
                z = levels[2]
                if self.side is not None:
                    side = (
                        levels[1]
                        .detach()
                        .view(len(x), 14, 2, 14, 2, 256)
                        .mean((2, 4))
                        .flatten(1, 2)
                    )
                    z = torch.cat((z, 0.1 * self.side(side)), -1)
                r = self.G(z)
                if hasattr(self, "inject") and depth > 3:
                    delta = self.inject(F.layer_norm(r.detach(), (128,))).view_as(h)
                    ratio = (
                        h.detach().norm(p=2, dim=(1, 2, 3), keepdim=True)
                        / delta.norm(p=2, dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
                    ).clamp_max(1)
                    h = h + 0.05 * self.a.tanh() * ratio * delta
        if self.shallow:
            levels[2:] = [torch.zeros_like(y) for y in levels[2:]]
        return levels, r, None

    def forward(self, v):
        v = evidence(v)
        x, q = [z.to(self.mask.device) for z in v.packed()]
        levels = self.pyramid(x, q, (v.bands,))[0]
        w = q.any(2).float().mean(-1).view(1, 1, 56, 56)
        return State(v, levels, [F.avg_pool2d(w, 2**i).flatten() for i in range(4)])


def pool(c2, q):
    support = q.any(2).view(len(q), 56, 56, 16).float().mean(-1)
    ok = F.avg_pool2d(support, 4).flatten(1) >= 0.5
    ok = ok | ~ok.any(1, True)
    return F.normalize((c2 * ok[..., None]).sum(1) / ok.sum(1, True), dim=-1)


class Predictor(nn.Module):
    def __init__(self, enable_rho=False, deep_spatial=False, amp="fp32", **kwargs):
        super().__init__()
        self.encoder = Encoder(**kwargs)
        self.teacher = deepcopy(self.encoder).eval().requires_grad_(False)
        self.encoder.amp = amp == "bf16"
        self.lateral = nn.ModuleList([nn.Conv2d(d, 64, 1) for d in (128, 256)])
        self.refine = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.GELU())
        self.patches = nn.Linear(20, 16 * 64)
        self.deep = nn.Linear(1024, 128)
        self.y = nn.Linear(20, 129)
        self.time = zero(nn.Linear(7, 129))
        self.rho = nn.Linear(48, 129) if enable_rho else None
        self.deep_sp_c2 = nn.Linear(20, 512) if deep_spatial else None
        self.deep_sp_c3 = nn.Linear(20, 1024) if deep_spatial else None
        for head in (self.deep_sp_c2, self.deep_sp_c3):
            if head is not None:
                nn.init.normal_(head.weight, std=0.01)
                nn.init.zeros_(head.bias)

        self.register_buffer("ref_norm", torch.tensor(0.0))
        self.register_buffer("ref_norm_b3", torch.tensor(0.0))
        self.register_buffer("s_refl", torch.tensor(float(kwargs.get("s", 0.1))))
        object.__setattr__(self, "_anchor_teacher", None)

    def freeze_anchor_teacher(self):
        t = deepcopy(self.encoder).eval().requires_grad_(False)
        object.__setattr__(self, "_anchor_teacher", t)

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    @torch.no_grad()
    def ema(self, progress):
        m = 0.996 + 0.002 * (1 - math.cos(math.pi * min(1.0, max(0.0, progress))))
        torch._foreach_lerp_(
            list(self.teacher.parameters()), list(self.encoder.parameters()), 1 - m
        )
        return m

    def decode(self, levels, c):
        a, b = [
            op(z.transpose(1, 2).reshape(len(z), -1, n, n))
            for op, z, n in zip(self.lateral, levels, (56, 28))
        ]
        field = self.refine(a + F.interpolate(b, scale_factor=2, mode="bilinear"))
        return torch.einsum(
            "ncl,nbpc->nlbp", field.flatten(2), self.patches(c).unflatten(-1, (16, 64))
        )

    def forward(self, b):
        return self.encoder.pyramid(
            b.x, b.visible, b.layouts, prepared=getattr(b, "entry_prep", None)
        )[:2]

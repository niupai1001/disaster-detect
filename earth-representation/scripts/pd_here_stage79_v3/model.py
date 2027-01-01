"""Joint Fourier observations, generated patch kernels and directed predictions."""

import hashlib
import math
from copy import deepcopy

import timm
import torch
import torch.nn.functional as F
from pd_here_stage76.objective import average, by_band, reduce_sources
from pd_here_stage79_v2.model import (
    GraphAccel as LegacyGraph,
    _BackboneCore,
    _no_gc,
    area_read,
    equal_source,
    means,
    sum_by,
)
from timm.models.swin_transformer import (
    PatchMerging,
    SwinTransformerBlock,
    checkpoint_filter_fn,
)
from torch import nn

from .data import ROOT, inverse, transform
from .physics import Operator

SWIN_PATH = ROOT / "weights/pd_here_s60/swin_base_patch4_window7_224_22k/official.pth"
SWIN_SHA = "d5e6bcfda4c1d73bc325829745d2fabe1ef1bc9e58f651b2fd0fa9feb56a20f6"


def _verify_sha(path, expected):
    with path.open("rb") as f:
        got = hashlib.file_digest(f, "sha256").hexdigest()
    if got != expected:
        raise ValueError(f"Checksum mismatch for {path.name}: {got} != {expected}")


def pool(v, s, ok):
    logits = s.float().masked_fill(~ok[..., None], torch.finfo(torch.float32).min)
    return (logits.softmax(-2) * ok[..., None] * v.float()).sum(-2)


ARCHES = ("base", "scratch_wide", "shallow_phys")
ENTRY_MODES = ("single", "dual", "xband_integral")
BASE_WIDTHS = (128, 256, 512, 1024)


class PhysicalReadout(nn.Module):
    """FPN fine reconstruction and two native, unnormalized physical states."""

    def __init__(self, widths):
        super().__init__()
        self.projs = nn.ModuleList(nn.Linear(d, 128) for d in widths)
        self.fine = nn.Sequential(nn.Conv2d(512, 256, 1), nn.GELU())
        self.refine = nn.Conv2d(256, 256, 3, padding=1)
        self.scale = nn.Parameter(torch.full((1, 256, 1, 1), 1e-4))
        self.coarse_c2 = nn.Sequential(nn.Conv2d(256, 256, 1), nn.GELU())
        self.coarse_c3 = nn.Sequential(nn.Conv2d(128, 256, 1), nn.GELU())
        self.to(memory_format=torch.channels_last)

    def forward(self, levels, deep_only=False):
        maps = [
            None if deep_only and i < 2 else proj(x).mT.reshape(len(x), 128, n, n)
            for i, (proj, x, n) in enumerate(
                zip(self.projs, levels, (56, 28, 14, 7), strict=True)
            )
        ]

        def up(x, n):
            return F.interpolate(x, size=n, mode="bilinear", align_corners=False)

        deep = self.coarse_c2(torch.cat([maps[2], up(maps[3], 14)], 1)).flatten(2).mT
        if deep_only:
            return deep
        coarse = self.coarse_c3(maps[3]).flatten(2).mT
        fine = self.fine(torch.cat([maps[0]] + [up(x, 56) for x in maps[1:]], 1))
        fine = fine + self.refine(fine) * self.scale.to(fine.dtype)
        return fine.flatten(2).mT, deep, coarse


def cell_target(raw, mask, side, cal):
    # B,3136,C,16 packed pixels -> B,side**2,C. Invalid data never enter sums.
    def aggregate(t):
        b, _, c, _ = t.shape
        k = 56 // side
        return t.sum(-1).reshape(b, side, k, side, k, c).sum((2, 4)).flatten(1, 2)

    n = aggregate(mask.float())
    x = aggregate(raw.masked_fill(~mask, 0)) / n.clamp_min(1)
    return transform(x, *cal), n / (224 // side) ** 2


def centered_errors(e, m):
    # Centering is differentiable, including the weighted predicted mean.
    mass = m.sum(1)
    pi = m / mass[:, None].clamp_min(1e-12)
    mu = (pi * e).sum(1)
    rho = lambda z: F.smooth_l1_loss(z, torch.zeros_like(z), beta=0.1, reduction="none")
    keep = mass.square() >= 4 * m.square().sum(1)
    valid = mass > 0
    local = (rho(e - mu[:, None]) * pi).sum(1) * (valid & keep)
    return rho(mu), local, valid, valid & ~keep


def mode_average(parts):
    values, ok = zip(*parts)
    return reduce_sources(*average(torch.stack(values, 1), torch.stack(ok, 1), 1))


def spatial_losses(b, pred, p2, p3):
    if hasattr(b, "drop"):
        masks = (b.qa & b.hole & ~b.drop, b.qa & b.drop)
    else:
        # Unpartitioned synthetic diagnostic views.
        masks = (b.qa & ~b.vis, torch.zeros_like(b.qa))
    target = transform(
        b.x.masked_fill(~b.qa, 0), *[x[:, None, :, None] for x in b.scale.unbind(-1)]
    )
    err = F.smooth_l1_loss(pred, target, beta=0.1, reduction="none")
    out = {"fine": mode_average([by_band(err, m) for m in masks])}
    cal = [x[:, None] for x in b.scale.unbind(-1)]
    visible_band = masks[1] & ~b.hole if hasattr(b, "drop") else masks[1]
    locals_by_level = []
    for level, side, estimate in ((2, 14, p2), (3, 7, p3)):
        parts = []
        for mask in masks:
            y, m = cell_target(b.x, mask, side, cal)
            err = F.smooth_l1_loss(estimate, y, beta=0.1, reduction="none")
            band, ok = average(err, m * (m >= 0.5), 1)
            parts.append(average(band, ok, 1))
        out[f"deep_{level}"] = mode_average(parts)
        # Contrast only where spatial context survived. Empty bands and scales
        # must not dilute valid ones.
        y, m = cell_target(b.x, visible_band, side, cal)
        _, local, valid, skip = centered_errors(estimate - y, m * (m >= 0.5))
        locals_by_level.append(average(local, valid & ~skip, 1))
        out[f"filtered_{level}"] = skip.sum().float() / valid.sum().clamp_min(1)
    out["band_local"] = mode_average(locals_by_level)
    out["deep"] = out["deep_2"] + 0.5 * out["deep_3"]
    return out


class _Conditioned(nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.layers, self.exits, self.shallow_mod = (
            enc.layers,
            enc.exits,
            enc.shallow_mod,
        )

    def forward(self, h, c):
        return tuple(Encoder.backbone_forward(self, h, c))


class _ScaledSwinBlock(SwinTransformerBlock):
    def __init__(self, *args, ls_init=0.1, **kwargs):
        super().__init__(*args, **kwargs)
        self.ls1 = nn.Parameter(torch.full((self.dim,), ls_init))
        self.ls2 = nn.Parameter(torch.full((self.dim,), ls_init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, C = x.shape
        x = x + self.drop_path1(self.ls1 * self._attn(self.norm1(x)))
        x = x.reshape(B, -1, C)
        x = x + self.drop_path2(self.ls2 * self.mlp(self.norm2(x)))
        x = x.reshape(B, H, W, C)
        return x


class _ScaledSwinStage(nn.Module):
    def __init__(
        self,
        dim,
        out_dim,
        input_resolution,
        depth,
        downsample,
        num_heads,
        ls_init=0.1,
    ):
        super().__init__()
        out_res = (
            tuple(i // 2 for i in input_resolution) if downsample else input_resolution
        )
        self.downsample = (
            PatchMerging(dim=dim, out_dim=out_dim) if downsample else nn.Identity()
        )
        self.blocks = nn.Sequential(
            *(
                _ScaledSwinBlock(
                    dim=out_dim,
                    input_resolution=out_res,
                    num_heads=num_heads,
                    window_size=7,
                    shift_size=0 if i % 2 == 0 else 3,
                    dynamic_mask=True,
                    mlp_ratio=4.0,
                    ls_init=ls_init,
                )
                for i in range(depth)
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.downsample(x))


class GraphAccel(LegacyGraph):
    def __init__(self, net, pair_size=None):
        super().__init__(net)
        self.pair_size = pair_size

    def student_backbone(self, h, cond=None, slot=0):
        n = h.size(0)
        training = self.net.encoder.training
        bb_grad = next(self.net.encoder.layers.parameters()).requires_grad
        h_grad = h.requires_grad
        if cond is None:
            phase = (training, h_grad, bb_grad)
            if self._stu_phase is not None and self._stu_phase != phase:
                self._stu_graphs.clear()
                self._stu_nograd_graphs.clear()
            self._stu_phase = phase
            if not h_grad and not bb_grad:
                rec = self._stu_nograd_graphs.get((n, slot))
                if rec is None:
                    with _no_gc():
                        xb = torch.zeros_like(h)
                        s = torch.cuda.Stream()
                        s.wait_stream(torch.cuda.current_stream())
                        with self._capture_rng(), torch.cuda.stream(s), torch.no_grad():
                            for _ in range(3):
                                _ = self._stu_core(xb)
                        torch.cuda.current_stream().wait_stream(s)
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g), torch.no_grad():
                            yb = self._stu_core(xb)
                        rec = (g, xb, yb)
                        self._stu_nograd_graphs[(n, slot)] = rec
                g, xb, yb = rec
                xb.copy_(h)
                g.replay()
                return [y.clone() for y in yb]
            key = (n, training, h_grad, bb_grad, slot)
            fn = self._stu_graphs.get(key)
            if fn is None:
                with _no_gc():
                    sx0 = torch.zeros_like(h, requires_grad=h_grad)
                    sx1 = h.new_zeros(
                        (self.pair_size or n, *h.shape[1:]), requires_grad=h_grad
                    )
                    with self._capture_rng():
                        fn0, fn1 = torch.cuda.make_graphed_callables(
                            (
                                _BackboneCore(self.net.encoder),
                                _BackboneCore(self.net.encoder),
                            ),
                            ((sx0,), (sx1,)),
                        )
                    self._stu_graphs[(n, training, h_grad, bb_grad, 0)] = fn0
                    self._stu_graphs[
                        (self.pair_size or n, training, h_grad, bb_grad, 1)
                    ] = fn1
                fn = self._stu_graphs[key]
            return list(fn(h))
        mod_grad = any(
            p.requires_grad for p in self.net.encoder.shallow_mod.parameters()
        )
        c_grad = cond.requires_grad
        phase = (training, h_grad, c_grad, bb_grad, mod_grad)
        if self._stu_phase != phase:
            self._stu_graphs.clear()
            self._stu_nograd_graphs.clear()
            self._stu_phase = phase
        if not (h_grad or c_grad or bb_grad or mod_grad):
            rec = self._stu_nograd_graphs.get((n, slot))
            if rec is None:
                x, c = torch.zeros_like(h), torch.zeros_like(cond)
                core = _Conditioned(self.net.encoder)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with self._capture_rng(), torch.cuda.stream(stream), torch.no_grad():
                    for _ in range(3):
                        core(x, c)
                torch.cuda.current_stream().wait_stream(stream)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g), torch.no_grad():
                    y = core(x, c)
                rec = (g, x, c, y)
                self._stu_nograd_graphs[(n, slot)] = rec
            g, x, c, y = rec
            x.copy_(h)
            c.copy_(cond)
            g.replay()
            return [t.clone() for t in y]
        key = (n, phase, slot)
        if key not in self._stu_graphs:
            with self._capture_rng():
                s0 = tuple(
                    torch.zeros_like(t, requires_grad=t.requires_grad)
                    for t in (h, cond)
                )
                s1 = tuple(
                    torch.zeros_like(t, requires_grad=t.requires_grad)
                    for t in (h, cond)
                )
                fn0, fn1 = torch.cuda.make_graphed_callables(
                    (_Conditioned(self.net.encoder), _Conditioned(self.net.encoder)),
                    (s0, s1),
                )
                self._stu_graphs[(n, phase, 0)] = fn0
                self._stu_graphs[(n, phase, 1)] = fn1
        return list(self._stu_graphs[key](h, cond))

    @torch.no_grad()
    def teacher_backbone(self, h, cond=None):
        if cond is None:
            return super().teacher_backbone(h)
        key = len(h)
        if key not in self._tch_graphs:
            x, c = torch.zeros_like(h), torch.zeros_like(cond)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.net.teacher.backbone_forward(x, c)
            torch.cuda.current_stream().wait_stream(stream)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                y = self.net.teacher.backbone_forward(x, c)
            self._tch_graphs[key] = (g, x, c, y)
        g, x, c, y = self._tch_graphs[key]
        x.copy_(h)
        c.copy_(cond)
        g.replay()
        return [t.clone() for t in y]


class SoftRMS(nn.Module):
    """Smooth zero-crossing-safe RMS normalization that preserves relative physical amplitude."""

    def __init__(self, dim, floor=1.0):
        super().__init__()
        self.floor = float(floor)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return (
            x
            * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.floor)
            * self.weight
        )


class Entry(nn.Module):
    """Joint descriptor -> signed 4x4 kernels, cross-band attention, and continuous integral aggregation."""

    def __init__(self, mode, dim=128, entry_mode="xband_integral"):
        super().__init__()
        if entry_mode not in ENTRY_MODES:
            raise ValueError(entry_mode)
        self.operator = Operator(mode)
        self.dim = dim
        self.d_band = dim
        self.entry_mode = entry_mode
        self.register_buffer(
            "col_scale",
            torch.tensor([1.0] * 16 + [0.25] * 16 + [0.25]).view(1, 1, 1, 33),
            persistent=False,
        )
        self.generate = nn.Linear(128, dim * 33, bias=False)
        with torch.no_grad():
            groups = [
                nn.init.orthogonal_(torch.empty(dim * n, 128), gain=g).reshape(
                    dim, n, 128
                )
                for n, g in ((16, 8.0), (16, 8.0), (1, 2.0))
            ]
            self.generate.weight.copy_(torch.cat(groups, 1).flatten(0, 1))
        if entry_mode == "dual":
            # generate is G_d. deepcopy preserves the entire single-mode RNG stream.
            self.generate_mean = deepcopy(self.generate)
            self.w0 = nn.Parameter(torch.zeros(dim, 16))
        self.proj = nn.Linear(dim, dim, bias=False)
        nn.init.eye_(self.proj.weight)
        self.norm = nn.LayerNorm(dim)
        if entry_mode == "xband_integral":
            # Isolate cross-band init RNG so all shared encoder/head tensors match single mode byte-for-byte.
            with torch.random.fork_rng(devices=[]):
                self.heads = 4
                self.attn_norm = SoftRMS(dim, floor=1.0)
                self.qkv = nn.Linear(dim, 3 * dim, bias=False)
                self.attn_out = nn.Linear(dim, dim, bias=False)
                nn.init.orthogonal_(self.attn_out.weight, gain=0.25)
                self.dist_log_scale = nn.Parameter(torch.zeros(()))
                self.ffn_norm = SoftRMS(dim, floor=1.0)
                self.ffn1 = nn.Linear(dim, 2 * dim)
                self.ffn2 = nn.Linear(2 * dim, dim)
                nn.init.orthogonal_(self.ffn2.weight, gain=0.25)
                nn.init.zeros_(self.ffn2.bias)
                self.gate_z = nn.Linear(dim, dim, bias=False)
                self.gate_d = nn.Linear(128, dim, bias=False)
                nn.init.zeros_(self.gate_z.weight)
                nn.init.zeros_(self.gate_d.weight)

    def kernels(self, d, common=False):
        generate = self.generate_mean if common else self.generate
        w = generate(d * 0.125).unflatten(-1, (self.d_band, 33)) * self.col_scale
        # Centre across OUTPUT filters, never across pixels or input bands.
        # Flat targets and single-band images must retain their DC information.
        return w - w.mean(-2, keepdim=True)

    def forward(self, b, full=False, reference=False):
        q = b.qa if full else b.vis
        x = transform(b.x.masked_fill(~q, 0), *b.scale[:, None, :, :, None].unbind(3))
        x = x.masked_fill(~q, 0)
        d = self.operator(b.raw)
        with torch.autocast(x.device.type, enabled=False):
            w = self.kernels(d.float())
        valid = q.any(-1)
        # The final column is a generated bias, active only on observed patches.
        # A single uniform band would otherwise lose amplitude under LayerNorm.
        x = torch.cat(
            (x, (~q & valid[..., None]).to(x.dtype), valid.unsqueeze(-1).to(x.dtype)),
            dim=-1,
        )
        if self.entry_mode == "xband_integral":
            with torch.autocast(x.device.type, enabled=False):
                y = self.xband_integral_response(
                    x.float(), valid, d.float(), w.float(), reference
                )
        elif self.entry_mode == "dual":
            with torch.autocast(x.device.type, enabled=False):
                y = self.dual_response(
                    x.float(),
                    valid,
                    w.float(),
                    self.kernels(d.float(), True),
                    reference,
                )
        else:
            if reference:
                y = torch.einsum("npbs,nbks->npk", x, w)
            else:
                y = self.band_bmm(x, w)
            y = y / valid.sum(-1, keepdim=True).clamp_min(1)
        return self.norm(self.proj(y)), valid.any(-1), d

    @staticmethod
    def band_bmm(x, w):
        return torch.bmm(x.flatten(2), w.transpose(2, 3).flatten(1, 2))

    def xband_integral_response(self, a, valid, d, w, reference=False):
        """Per-channel local conv -> physics-distance cross-band attention -> continuous softmax integral."""
        n, l, b, _ = a.shape
        if reference:
            h = torch.einsum("npbs,nbks->npbk", a, w)
        else:
            h = (
                torch.bmm(
                    a.transpose(1, 2).reshape(n * b, l, 33),
                    w.transpose(2, 3).reshape(n * b, 33, self.d_band),
                )
                .view(n, b, l, self.d_band)
                .transpose(1, 2)
            )
        mask = valid[..., None].float()
        h = h * mask

        # Symmetric physics-distance attention bias in continuous joint Fourier space.
        u = F.normalize(d, dim=-1)
        dist_sq = (2.0 - 2.0 * (u @ u.mT)).clamp_min(0.0)
        phys_bias = -0.5 * F.softplus(self.dist_log_scale) * dist_sq

        hn = self.attn_norm(h)
        q, k, v = (
            self.qkv(hn)
            .view(n, l, b, 3, self.heads, self.d_band // self.heads)
            .permute(3, 0, 1, 4, 2, 5)
            .unbind(0)
        )
        scores = (
            torch.matmul(q, k.mT) * ((self.d_band // self.heads) ** -0.5)
            + phys_bias[:, None, None]
        )
        has_any = valid.any(-1, keepdim=True)
        safe_valid = valid | ~has_any
        scores = scores.masked_fill(~safe_valid[:, :, None, None, :], -1e9)
        z = (
            torch.matmul(scores.softmax(dim=-1), v)
            .transpose(-3, -2)
            .reshape(n, l, b, self.d_band)
        )
        h = h + self.attn_out(z) * mask
        h = h + self.ffn2(F.gelu(self.ffn1(self.ffn_norm(h)))) * mask

        # Zero-init per-dimension physics+content continuous normalized integral over visible bands.
        hg = h * torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + 1.0)
        logits = self.gate_z(hg) + self.gate_d(d * 0.125)[:, None]
        logits = logits.masked_fill(~safe_valid[..., None], -1e9)
        alpha = logits.softmax(dim=2) * mask
        return (alpha * h).sum(dim=2)

    def dual_response(self, a, valid, wd, wm, reference=False):
        # Invalid bands have all 33 entries zero, including the validity column.
        count = valid.sum(-1, keepdim=True).clamp_min(1)
        mean = a.sum(2) / count
        support = valid[..., None]
        w0 = self.w0 - self.w0.mean(0, keepdim=True)
        if reference:
            # Explicit common and centered terms. Never materialize per-patch kernels.
            common = torch.einsum("npbs,nbks->npk", support * mean[:, :, None], wm)
            delta = support * (a - mean[:, :, None])
            diff = torch.einsum("npbs,nbks->npk", delta, wd)
            z = common + diff
        else:
            z = self.band_bmm(a, wd) + self.band_bmm(
                support * mean[:, :, None], wm - wd
            )
        return z / count + F.linear(mean[..., :16], w0)


class Encoder(nn.Module):
    widths = (128, 256, 512, 1024)

    def __init__(
        self,
        pretrained=True,
        input_mode="phys",
        backbone="swin_base",
        arch="base",
        entry_mode="single",
    ):
        super().__init__()
        assert backbone == "swin_base" and input_mode in ("phys", "id")
        self.input_mode = input_mode
        self.backbone = backbone
        if arch not in ARCHES or (arch == "shallow_phys" and input_mode != "phys"):
            raise ValueError(arch)
        self.arch = arch
        self.entry_mode = entry_mode
        wide = arch == "scratch_wide"
        self.widths = (256, 512, 1024, 1024) if wide else BASE_WIDTHS
        self.entry = Entry(input_mode, self.widths[0], entry_mode)
        # Match visible token RMS (~1.0 after LayerNorm) to avoid residual scale mismatch under heavy masking.
        self.mask = nn.Parameter(torch.randn(self.widths[0]))
        if wide:
            self.layers = nn.Sequential(
                *(
                    _ScaledSwinStage(
                        dim=self.widths[max(0, i - 1)],
                        out_dim=d,
                        input_resolution=(side, side),
                        depth=depth,
                        downsample=i > 0,
                        num_heads=d // 32,
                        ls_init=0.1,
                    )
                    for i, (d, side, depth) in enumerate(
                        zip(self.widths, (56, 56, 28, 14), (2, 2, 4, 2))
                    )
                )
            )
            with torch.no_grad():
                for mod in self.layers.modules():
                    if isinstance(mod, nn.Linear):
                        nn.init.trunc_normal_(mod.weight, std=0.02)
                        if mod.bias is not None:
                            nn.init.zeros_(mod.bias)
                    elif isinstance(mod, nn.LayerNorm):
                        nn.init.ones_(mod.weight)
                        nn.init.zeros_(mod.bias)
        else:
            m = timm.create_model(
                "swin_base_patch4_window7_224.ms_in22k",
                pretrained=False,
                num_classes=0,
                strict_img_size=False,
            )
            if pretrained:
                _verify_sha(SWIN_PATH, SWIN_SHA)
                ck = torch.load(SWIN_PATH, map_location="cpu", weights_only=False)
                sd = checkpoint_filter_fn(
                    {
                        k: v
                        for k, v in ck.get("model", ck).items()
                        if k.startswith("layers.")
                    },
                    m,
                )
                m.layers.load_state_dict(
                    {k[7:]: v for k, v in sd.items() if k.startswith("layers.")},
                    strict=True,
                )
            self.layers = m.layers
        self.shallow_mod = nn.ModuleList()
        if arch == "shallow_phys":
            with torch.random.fork_rng(devices=[]):
                for d in self.widths[:2]:
                    for _ in range(2):
                        mod = nn.Linear(128, 4 * d)
                        nn.init.zeros_(mod.weight)
                        nn.init.zeros_(mod.bias)
                        self.shallow_mod.append(nn.Sequential(nn.SiLU(), mod))
        self.exits = nn.ModuleList(nn.LayerNorm(d) for d in self.widths)

    def tokens(self, b, full=False, reference=False):
        x, ok, d = self.entry(b, full, reference)
        return torch.where(ok[..., None], x, self.mask).reshape(
            -1, 56, 56, self.widths[0]
        ), d

    @torch.no_grad()
    def encode_views(self, views, metadata=None):
        """Frozen single-scene inference without targets, teacher, census or prediction heads."""
        from .batch import scene
        from .data import REFERENCES

        if self.training or self.input_mode != "phys":
            raise ValueError("Expected an evaluation-mode physical encoder")
        if metadata is None:
            metadata = [{} for _ in views]
        b = scene(views, [v.q for v in views], metadata, REFERENCES, self.mask.device)
        return self(b, full=True)[0]

    def condition(self, b, d, full=False):
        if not self.shallow_mod:
            return None
        active = (b.qa if full else b.vis).any((1, 3))
        return (d * active[..., None]).sum(1) / active.sum(1, keepdim=True).clamp_min(1)

    def backbone_forward(self, h, cond=None):
        levels = []
        for i, (layer, norm) in enumerate(zip(self.layers, self.exits)):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=h.is_cuda):
                if self.shallow_mod and i < 2:
                    h = layer.downsample(h)
                    for j, block in enumerate(layer.blocks):
                        g, b, g2, b2 = (
                            self.shallow_mod[2 * i + j](cond).float().chunk(4, -1)
                        )
                        a = block.norm1(h) * (1 + g[:, None, None]) + b[:, None, None]
                        h = h + block.drop_path1(block._attn(a))
                        x = h.flatten(1, 2)
                        a = block.norm2(x) * (1 + g2[:, None]) + b2[:, None]
                        h = (x + block.drop_path2(block.mlp(a))).reshape_as(h)
                else:
                    h = layer(h)
            h = h.float()
            levels.append(norm(h.flatten(1, 2)))
        return levels

    def forward(self, b, full=False, reference=False):
        h, d = self.tokens(b, full, reference)
        return self.backbone_forward(h, self.condition(b, d, full)), d


def temporal_delta_features(src_raw, dst_raw, idx):
    """Pure acquisition time and window shift (strictly zero at zero shift; zero sensor identity)."""
    t = src_raw[2][idx[:, 0]]
    u = dst_raw[2]
    dt_ok = u[:, 1] * t[:, 1]
    dw_ok = u[:, 3] * t[:, 3]
    dt = (u[:, 0] - t[:, 0]) * dt_ok
    dw = (u[:, 2] - t[:, 2]) * dw_ok
    dt_s = torch.asinh(dt)
    dt_a = torch.asinh(dt.abs())
    dw_a = dw.abs()
    feat = torch.stack((dt_s, dt_a, dw, dw_a), dim=-1)
    gate = torch.tanh(dt_a + dw_a)
    return feat, gate


class Response(nn.Module):
    """Unified zero-anchored physical response operator shared by deep single-scene recon and cross-obs value."""

    def __init__(self, mode, widths=BASE_WIDTHS, dim=256):
        super().__init__()
        self.mode = mode
        self.dim = dim
        self.norm = nn.LayerNorm(dim)
        # Shared target-channel physical readout weights & bias in transformed physical space.
        # Depends ONLY on target channel physical descriptor (zero source sensor identity).
        self.head = nn.Linear(128, dim + 1)
        # Zero-anchored temporal evolution residual: strictly zero when dt == 0 and dw == 0.
        self.delta = nn.Sequential(
            nn.Linear(dim + 4, dim), nn.GELU(), nn.Linear(dim, dim)
        )
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)
        # Target-observation + temporal-shift conditioning for Cross-JEPA (zero source sensor identity).
        self.latent_target = nn.Linear(128, 256)
        self.latent_cond = nn.Linear(128 + 4, 128)

    def weights(self, dst):
        wb = self.head(dst * 0.125)
        return wb[..., : self.dim], wb[..., self.dim]

    def predict_grid(self, deep, desc):
        """Single-scene deep coarse-cell prediction (dt=0, dw=0): [N, 196, dim] x [N, B, 128] -> [N, 196, B]."""
        z = self.norm(deep)
        w, bias = self.weights(desc)
        return torch.bmm(z, w.transpose(1, 2)) + bias[:, None, :]

    def predict_cross(self, t, b, deep, dst):
        """Cross-observation area-weighted prediction from deep surface state (C2/C3 only)."""
        z = self.norm(area_read(deep, t.mapping[1], t.count)[t.source])
        tau, gate = temporal_delta_features(b.raw, t.raw, t.idx)
        z_eff = z + gate[t.group, None] * self.delta(
            torch.cat((z, tau[t.group]), dim=-1)
        )
        w, bias = self.weights(dst.squeeze(1))
        return (z_eff * w[t.group]).sum(-1) + bias[t.group]

    def latent_condition(self, src_raw, dst_raw, src_idx, registered, td):
        """Target-observation + temporal-shift conditioning for Cross-JEPA."""
        v, l = self.latent_target(td * 0.125).chunk(2, -1)
        pooled = pool(v, l, registered)
        idx = torch.stack((src_idx, torch.zeros_like(src_idx)), dim=1)
        tau, _ = temporal_delta_features(src_raw, dst_raw, idx)
        return self.latent_cond(torch.cat((pooled, tau), dim=-1))


class SelfLatentHead(nn.Module):
    """Predict full-observation teacher latents conditioned on missing observation descriptor delta."""

    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.predict = nn.Sequential(
            nn.Linear(width + 128, width), nn.GELU(), nn.Linear(width, width)
        )

    def forward(self, src, delta):
        cond = delta[:, None].expand(-1, src.size(1), -1)
        return self.predict(torch.cat((self.norm(src), cond), -1))


class CrossLatentHead(nn.Module):
    """Predict the teacher's actual target, not equality between observations."""

    def __init__(self, width):
        super().__init__()
        self.predict = nn.Sequential(
            nn.Linear(width + 128, width), nn.GELU(), nn.Linear(width, width)
        )

    def forward(self, src, condition):
        return self.predict(torch.cat((src, condition), -1))


def decode_cross_value(x, scale):
    ref, soft, offset = scale.unbind(-1)
    shift = torch.asinh((ref - offset) / soft)
    arg = (x + shift).clamp(-15.0, 15.0)
    return offset + soft * torch.sinh(arg)


def value_loss(t, y, bs, details=False):
    ref, soft, offset = t.scale[t.group].unbind(-1)
    e = y - transform(t.y, ref, soft, offset)
    avg = means(t, e)
    rho = lambda x: F.smooth_l1_loss(x, torch.zeros_like(x), beta=0.1, reduction="none")
    count = sum_by((t.weight > 0).float(), t.group, len(avg))
    mass = sum_by(t.weight, t.group, len(avg))
    eff = mass.square() / sum_by(t.weight.square(), t.group, len(avg)).clamp_min(1e-15)

    def reduce(x):
        return equal_source(t, x, mass > 0, bs) * t.idx[:, 0].unique().numel() / bs

    mean = reduce(rho(avg))
    local = reduce(means(t, rho(e - avg[t.group])) * (count >= 2))
    if details:
        return dict(
            cross_y=mean + local,
            value_mean=mean,
            value_local=local,
            value_groups=(mass > 0).sum(),
            single_cell=(count == 1).float().mean(),
            area=mass.sum(),
            effective_cells=eff.mean(),
        )
    return mean + local


class Model(nn.Module):
    def __init__(
        self, pretrained=True, input_mode="phys", arch="base", entry_mode="single"
    ):
        super().__init__()
        self.encoder = Encoder(pretrained, input_mode, arch=arch, entry_mode=entry_mode)
        widths = self.encoder.widths
        self.teacher = deepcopy(self.encoder).requires_grad_(False).eval()
        self.readout = PhysicalReadout(widths)
        self.response = Response(input_mode, widths, dim=256)
        # Fine-scale (4x4 sub-pixel) dynamic reconstruction head; deep scale uses unified self.response.
        self.recon = nn.Linear(128, 16 * 257)
        self.self_head = nn.ModuleList(SelfLatentHead(d) for d in widths[2:])
        self.cross_latent = nn.ModuleList(CrossLatentHead(d) for d in widths[2:])

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    def cross(self, b, levels, desc=None):
        t = b.cross
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=b.x.is_cuda):
            deep = self.readout(levels, deep_only=True)
        y = self.response.predict_cross(
            t, b, deep.float(), self.encoder.entry.operator(t.raw).float()
        )
        return decode_cross_value(y, t.scale[t.group]), y

    def latent(self, b, levels, desc=None, accel=None, bs=None):
        if bs is None:
            bs = len(b.x)
        lat = b.latent
        target = lat.dst_scene
        td_online = self.encoder.entry.operator(target.raw)
        cond = self.response.latent_condition(
            b.raw, target.raw, lat.src, lat.registered, td_online.float()
        )
        with torch.no_grad():
            tok, td = self.teacher.tokens(lat.dst_scene, True)
            context = self.teacher.condition(lat.dst_scene, td, True)
            # Identical BF16 GEMM shapes for eager and graph, including the final partial chunk.
            pieces = []
            for j, chunk in enumerate(tok.split(bs)):
                c = (
                    None
                    if context is None
                    else F.pad(
                        context[j * bs : (j + 1) * bs], (0, 0, 0, bs - len(chunk))
                    )
                )
                padded = F.pad(chunk, (0, 0, 0, 0, 0, 0, 0, bs - len(chunk)))
                output = (
                    accel.teacher_backbone(padded, c)
                    if accel
                    else self.teacher.backbone_forward(padded, c)
                )
                pieces.append([x[: len(chunk)] for x in output])
            teacher = [torch.cat(parts) for parts in zip(*pieces)]
        n = len(lat.src)
        terms = []
        masks = []
        for lv, (r, c, w, dst, mass, did) in enumerate(lat.maps, 2):
            if not len(dst):
                continue
            src = area_read(levels[lv], (r, c, w), len(dst))
            z = teacher[lv].flatten(0, 1)[dst]
            pred = self.cross_latent[lv - 2](src, cond[did])
            err = F.smooth_l1_loss(
                pred, F.layer_norm(z, (z.size(-1),)), reduction="none"
            ).mean(-1)
            den = sum_by(mass, did, n)
            terms.append(sum_by(err * mass, did, n) / den.clamp_min(1e-12))
            masks.append(den > 0)
        if not terms:
            return cond.new_zeros(())
        per = torch.stack(terms).sum(0) / torch.stack(masks).sum(0).clamp_min(1)
        count = sum_by(torch.ones_like(per), lat.src, bs)
        return (sum_by(per, lat.src, bs) / count.clamp_min(1)).mean()

    def forward(
        self,
        b,
        sf=1.0,
        cf=1.0,
        accel: GraphAccel | None = None,
        self_scale=1.0,
        cross_scale=None,
    ):
        # 1. Single-scene masked pass (spatial + spectral joint masking).
        if accel is not None:
            h_tok, desc = self.encoder.tokens(b, full=False)
            levels = accel.student_backbone(
                h_tok, self.encoder.condition(b, desc, full=False), slot=0
            )
            fine_feat, deep_feat, coarse_feat = accel.readout(levels)
        else:
            levels, desc = self.encoder(b, full=False)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=b.x.is_cuda):
                fine_feat, deep_feat, coarse_feat = self.readout(levels)
        nb = desc.size(1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=b.x.is_cuda):
            k = self.recon(desc * 0.125).unflatten(-1, (16, 257))
            w = k[..., :256].flatten(1, 2).transpose(1, 2)
            bias = k[..., 256][:, None]
            pred_fine = (
                torch.bmm(fine_feat, w).view(len(fine_feat), fine_feat.size(1), nb, 16)
                + bias
            ).float()
        pred_deep = self.response.predict_grid(deep_feat.float(), desc.float())

        pred3 = self.response.predict_grid(coarse_feat.float(), desc.float())
        losses = spatial_losses(b, pred_fine, pred_deep, pred3)
        total = losses["fine"] + 0.5 * losses["deep"] + 0.10 * losses["band_local"]
        if sf:
            with torch.no_grad():
                if accel is not None:
                    th_tok, td = self.teacher.tokens(b, True)
                    teacher = accel.teacher_backbone(
                        th_tok, self.teacher.condition(b, td, True)
                    )
                else:
                    teacher = self.teacher(b, True)[0]
            full_b = b.qa.any((1, 3)).float()
            vis_b = b.vis.any((1, 3)).float()
            d_full = (desc * full_b[..., None]).sum(1) / full_b.sum(
                1, keepdim=True
            ).clamp_min(1.0)
            d_vis = (desc * vis_b[..., None]).sum(1) / vis_b.sum(
                1, keepdim=True
            ).clamp_min(1.0)
            delta_d = (d_full - d_vis) * 0.125
            has_drop = (full_b > vis_b).any(1)
            full56 = b.qa.any(2).float().mean(-1).view(-1, 1, 56, 56)
            vis56 = b.vis.any(2).float().mean(-1).view(-1, 1, 56, 56)
            terms = []
            for lv, head in enumerate(self.self_head, 2):
                z = F.layer_norm(teacher[lv], (teacher[lv].size(-1),))
                err = F.smooth_l1_loss(
                    head(levels[lv], delta_d), z, reduction="none"
                ).mean(-1)
                full_sup = F.avg_pool2d(full56, 2**lv).flatten(1)
                vis_sup = F.avg_pool2d(vis56, 2**lv).flatten(1)
                w_sup = full_sup * ((vis_sup == 0) | has_drop[:, None]).float()
                terms.append(average(err, w_sup, 1))
            losses["self_f"] = reduce_sources(
                *average(*(torch.stack(k, 1) for k in zip(*terms)), 1)
            )
            total = total + (sf * self_scale) * losses["self_f"]

        # 2. Cross-observation FULL-SOURCE pass (100% valid QA source; unified deep surface state).
        b = getattr(b, "paired", b)
        need_cross = bool(cf and b.cross is not None)
        if cross_scale is None:
            cross_scale = 0.25 if cf else 0.0
        need_lat = bool(cross_scale and getattr(b, "latent", None) is not None)
        if need_cross or need_lat:
            if accel is not None:
                fh_tok, fdesc = self.encoder.tokens(b, full=True)
                full_levels = accel.student_backbone(
                    fh_tok, self.encoder.condition(b, fdesc, full=True), slot=1
                )
            else:
                full_levels, fdesc = self.encoder(b, full=True)
            if need_cross:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=b.x.is_cuda):
                    full_deep = self.readout(full_levels, deep_only=True)
                t = b.cross
                pred_cross = self.response.predict_cross(
                    t, b, full_deep.float(), self.encoder.entry.operator(t.raw).float()
                )
                losses.update(value_loss(t, pred_cross, len(b.x), True))
                total = total + cf * losses["cross_y"]
            if need_lat:
                losses["cross_f"] = self.latent(b, full_levels, fdesc, accel, len(b.x))
                total = total + cross_scale * losses["cross_f"]
        losses["total"] = total
        return losses


def local18(error, weight, idx, bs):
    """Per-channel area centering, then equal channels and equal sources."""
    mass = sum_by(weight, idx, bs)
    count = sum_by((weight > 0).float(), idx, bs)
    valid = (count >= 2) & (mass.square() >= 1.8 * sum_by(weight.square(), idx, bs))
    pi = weight / mass[idx].clamp_min(1e-12)
    residual = error - sum_by(error * pi, idx, bs)[idx]
    loss = F.smooth_l1_loss(
        residual, torch.zeros_like(residual), beta=0.1, reduction="none"
    )
    return sum_by(loss * pi, idx, bs), valid


class FrozenReadout(nn.Module):
    def __init__(self, state):
        super().__init__()
        self.operator = Operator("phys")
        self.operator.load_state_dict(state["ref_operator"])
        self.register_buffer(
            "matrix", torch.stack([state["B_A"], state["B_B"]]).float()
        )
        self.requires_grad_(False).eval()

    @torch.no_grad()
    def weights(self, raw, fold):
        d = self.operator(raw)
        return torch.bmm(d, self.matrix[1 - fold].transpose(1, 2))

    def forward(self, b, h, arm):
        t = b.cross
        bs = len(b.ids)
        z = area_read(h.float(), t.mapping[1], t.count)
        src = t.idx[:, 0]
        if arm == "j_fix":
            w = self.weights(t.raw, b.fold[src])[:, 0]
            error = (z[t.source] * w[t.group]).sum(-1) - transform(
                t.y, *t.scale[t.group].unbind(-1)
            )
            vals, valid = local18(error, t.weight, t.group, len(src))
            scores = sum_by(vals * valid, src, bs) / sum_by(
                valid.float(), src, bs
            ).clamp_min(1)
        elif arm == "u_eq":
            # All channels share one QA intersection and one cell map per site.
            first = t.idx[:, 1][t.group] == 0
            owner = src[t.group[first]]
            rows = t.source[first]
            w = self.weights(b.raw, b.fold)
            e = (z[rows, None, :] * w[owner]).sum(-1) - transform(
                b.own[rows], *b.scale[owner].unbind(-1)
            )
            vals, valid = local18(e, t.weight[first, None], owner, bs)
            active = b.qa.any((1, 3))
            scores = (vals * active).sum(1) / active.sum(1).clamp_min(1) * valid[:, 0]
        else:
            raise ValueError(arm)
        return scores.sum() / bs


def forward18(net, b, ref, arm, weight, accel=None):
    m = net(b, sf=3.0, cf=0.0, cross_scale=0.0, accel=accel)
    assert not {"cross_f", "cross_y", "value_mean"}.intersection(m)
    p = b.paired
    if accel is None:
        h = net.encoder(p, True)[0][2]
    else:
        token, _ = net.encoder.tokens(p, True)
        h = accel.student_backbone(token, slot=1)[2]
    m["single"] = m["total"]
    m["aux"] = ref(p, h, arm)
    m["total"] = m["single"] + weight * m["aux"]
    return m

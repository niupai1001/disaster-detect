"""Joint Fourier observations, generated patch kernels and directed predictions."""

import hashlib
import math
from copy import deepcopy

import timm
import torch
import torch.nn.functional as F
from pd_here_stage76.model import PhysicalReadout as LegacyReadout
from pd_here_stage76.objective import average, by_band, reduce_sources
from pd_here_stage79_v2.model import (
    GraphAccel as LegacyGraph,
    area_features,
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

from .data import ROOT, transform
from .physics import Operator, relative, fields, complex_product, PAIR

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
ENTRY_MODES = ("single", "dual", "xband")
BASE_WIDTHS = (128, 256, 512, 1024)


class PhysicalReadout(LegacyReadout):
    def __init__(self, widths):
        super().__init__()
        if widths != BASE_WIDTHS:
            self.projs = nn.ModuleList(nn.Linear(d, 128) for d in widths)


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
    def student_backbone(self, h, cond=None):
        if cond is None:
            return super().student_backbone(h)
        n = len(h)
        training = self.net.encoder.training
        bb_grad = next(self.net.encoder.layers.parameters()).requires_grad
        mod_grad = any(
            p.requires_grad for p in self.net.encoder.shallow_mod.parameters()
        )
        h_grad = h.requires_grad
        c_grad = cond.requires_grad
        phase = (training, h_grad, c_grad, bb_grad, mod_grad)
        if self._stu_phase != phase:
            self._stu_graphs.clear()
            self._stu_nograd_graphs.clear()
            self._stu_phase = phase
        if not (h_grad or c_grad or bb_grad or mod_grad):
            rec = self._stu_nograd_graphs.get(n)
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
                self._stu_nograd_graphs[n] = rec
            g, x, c, y = rec
            x.copy_(h)
            c.copy_(cond)
            g.replay()
            return [t.clone() for t in y]
        key = (n, phase)
        if key not in self._stu_graphs:
            with self._capture_rng():
                samples = tuple(
                    torch.zeros_like(t, requires_grad=t.requires_grad)
                    for t in (h, cond)
                )
                self._stu_graphs[key] = torch.cuda.make_graphed_callables(
                    _Conditioned(self.net.encoder), samples
                )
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


def cholesky_solve_small(mat, rhs):
    """Exact pure-PyTorch Cholesky solve for small SPD systems [..., K, K] x [..., K, D].

    Avoids cuSOLVER host synchronization so it is strictly deterministic and CUDA-Graph-safe.
    """
    k = mat.shape[-1]
    cols = []
    for j in range(k):
        v = mat[..., j:, j]
        if j > 0:
            prev_sub = torch.stack([cols[p][..., j - p :] for p in range(j)], dim=-1)
            prev_j = torch.stack([cols[p][..., j - p] for p in range(j)], dim=-1)
            v = v - (prev_sub * prev_j.unsqueeze(-2)).sum(-1)
        diag = v[..., :1].clamp_min(1e-12).sqrt()
        cols.append(torch.cat([diag, v[..., 1:] / diag], dim=-1))
    ys = []
    for i in range(k):
        b = rhs[..., i, :]
        if i > 0:
            l_row = torch.stack([cols[p][..., i - p] for p in range(i)], dim=-1)
            b = b - (l_row.unsqueeze(-1) * torch.stack(ys, dim=-2)).sum(-2)
        ys.append(b / cols[i][..., :1])
    xs = [None] * k
    for i in range(k - 1, -1, -1):
        b = ys[i]
        if i < k - 1:
            b = b - (
                cols[i][..., 1:].unsqueeze(-1) * torch.stack(xs[i + 1 :], dim=-2)
            ).sum(-2)
        xs[i] = b / cols[i][..., :1]
    return torch.stack(xs, dim=-2)


class Entry(nn.Module):
    """Joint descriptor -> signed 4x4 kernels, cross-band attention, and multi-direction aggregation."""

    def __init__(self, mode, dim=128, entry_mode="xband"):
        super().__init__()
        if entry_mode not in ENTRY_MODES:
            raise ValueError(entry_mode)
        self.operator = Operator(mode)
        self.dim = dim
        self.entry_mode = entry_mode
        self.register_buffer(
            "col_scale",
            torch.tensor([1.0] * 16 + [0.25] * 16 + [0.25]).view(1, 1, 1, 33),
            persistent=False,
        )
        if entry_mode == "xband":
            self.d_band = 64
            self.slots = 8
            self.heads = 4
            self.generate = nn.Linear(128, self.d_band * 33, bias=False)
            with torch.no_grad():
                bias_gain = 2.0 * math.sqrt(max(1.0, 128.0 / self.d_band))
                groups = [
                    nn.init.orthogonal_(
                        torch.empty(self.d_band * n, 128), gain=g
                    ).reshape(self.d_band, n, 128)
                    for n, g in ((16, 8.0), (16, 8.0), (1, bias_gain))
                ]
                self.generate.weight.copy_(torch.cat(groups, 1).flatten(0, 1))
            self.attn_norm = SoftRMS(self.d_band, floor=1.0)
            self.qkv = nn.Linear(self.d_band, 3 * self.d_band, bias=False)
            self.attn_out = nn.Linear(self.d_band, self.d_band, bias=False)
            nn.init.orthogonal_(self.attn_out.weight, gain=0.25)
            self.dist_log_scale = nn.Parameter(torch.zeros(()))
            self.ffn_norm = SoftRMS(self.d_band, floor=1.0)
            self.ffn1 = nn.Linear(self.d_band, 2 * self.d_band)
            self.ffn2 = nn.Linear(2 * self.d_band, self.d_band)
            nn.init.orthogonal_(self.ffn2.weight, gain=0.25)
            nn.init.zeros_(self.ffn2.bias)
            self.route = nn.Linear(128, self.slots - 1, bias=False)
            nn.init.orthogonal_(self.route.weight, gain=1.0)
            self.slot_norm = nn.LayerNorm(self.slots * self.d_band)
            self.proj = nn.Linear(self.slots * self.d_band, dim, bias=False)
            nn.init.orthogonal_(self.proj.weight)
            self.norm = nn.LayerNorm(dim)
        else:
            self.d_band = dim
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

    def kernels(self, d, common=False):
        generate = self.generate_mean if common else self.generate
        w = (
            generate(d * 0.125).unflatten(-1, (self.d_band, 33))
            * self.col_scale
        )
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
        if self.entry_mode == "xband":
            with torch.autocast(x.device.type, enabled=False):
                y = self.xband_response(x.float(), valid, d.float(), w.float(), reference)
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

    def xband_response(self, a, valid, d, w, reference=False):
        """Per-channel local conv -> physics-distance cross-band attention -> multi-slot ridge."""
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

        # Multi-direction physics-basis ridge aggregation (slot 0 = common mean, 1..K-1 = continuous axes).
        phi_rest = self.route(d) / math.sqrt(self.slots - 1)
        phi = F.normalize(
            torch.cat([torch.ones_like(d[..., :1]), phi_rest], dim=-1), dim=-1
        )
        wt = valid.float() / valid.sum(-1, keepdim=True).clamp_min(1.0)
        phi_w = phi[:, None] * wt[..., None]
        gram = torch.matmul(phi_w.mT, phi[:, None])
        lam = 1e-4 + gram.diagonal(dim1=-2, dim2=-1).sum(-1) / self.slots
        mat = gram + lam[..., None, None] * torch.eye(
            self.slots, device=gram.device, dtype=gram.dtype
        )
        rhs = torch.matmul(phi_w.mT, h)
        if reference:
            slots_feat = torch.linalg.solve(mat, rhs)
        else:
            slots_feat = cholesky_solve_small(mat, rhs)
        slots_feat = slots_feat.flatten(-2) * has_any.float()
        return self.slot_norm(slots_feat)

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
        entry_mode="xband",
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
        self.mask = nn.Parameter(torch.randn(self.widths[0]) * 0.02)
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


class Response(nn.Module):
    def __init__(self, mode, widths=BASE_WIDTHS):
        super().__init__()
        self.mode = mode
        self.map = nn.ModuleList(nn.Linear(d, 64) for d in widths[1:])
        self.pair = nn.Sequential(nn.Linear(PAIR, 192), nn.GELU(), nn.Linear(192, 256))
        self.target = nn.Linear(128, 256)
        self.local = nn.Sequential(nn.Linear(320, 128), nn.GELU(), nn.Linear(128, 1))

    def queries(self, t, b, src, dst):
        i = t.idx[:, 0]
        a = src[i]
        # Directional correlation in the joint Fourier coordinates. Swapping
        # source and target conjugates the relative phase (imaginary part).
        op = self.operator
        u = op.coordinates(b.raw)[i]
        z = op.coordinates(t.raw)
        relation = complex_product(z, u, True)
        ca = fields(b.raw)[3][i]
        cb = fields(t.raw)[3].expand_as(ca)
        v, l = self.pair(
            torch.cat(
                (a, dst.expand_as(a), relation, ca, cb, relative(b.raw, t.raw, t.idx)),
                dim=-1,
            )
        ).chunk(2, -1)
        q = pool(v, l, b.vis.any((1, 3))[i])
        return q

    def forward(self, t, b, levels, src, dst):
        q = self.queries(t, b, src, dst)
        h = area_features(t, [proj(f) for proj, f in zip(self.map, levels[1:])])
        y = self.local(torch.cat([h, q[t.group]], -1)).squeeze(-1)
        return y, q


class CrossLatentHead(nn.Module):
    """Predict the teacher's actual target, not equality between observations."""

    def __init__(self, width):
        super().__init__()
        self.predict = nn.Sequential(
            nn.Linear(width + 128, width), nn.GELU(), nn.Linear(width, width)
        )

    def forward(self, src, condition):
        return self.predict(torch.cat((src, condition), -1))


def cross_scale(scale):
    r, s, o = scale.unbind(-1)
    return (s.square() + (r - o).square()).sqrt()


def decode_cross_value(x, scale):
    return scale[..., 0] + cross_scale(scale) * x


def value_loss(t, y, bs, details=False):
    scale = t.scale[t.group]
    e = (decode_cross_value(y, scale) - t.y) / cross_scale(scale)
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
        self, pretrained=True, input_mode="phys", arch="base", entry_mode="xband"
    ):
        super().__init__()
        self.encoder = Encoder(pretrained, input_mode, arch=arch, entry_mode=entry_mode)
        widths = self.encoder.widths
        self.teacher = deepcopy(self.encoder).requires_grad_(False).eval()
        self.readout = PhysicalReadout(widths)
        self.response = Response(input_mode, widths)
        object.__setattr__(self.response, "operator", self.encoder.entry.operator)
        self.recon = nn.ModuleList(nn.Linear(128, 16 * 257) for _ in range(2))
        self.self_head = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
            for d in widths[2:]
        )
        self.cross_latent = nn.ModuleList(CrossLatentHead(d) for d in widths[2:])

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    def cross(self, b, levels, desc):
        t = b.cross
        y, q = self.response(t, b, levels, desc, self.encoder.entry.operator(t.raw))
        return decode_cross_value(y, t.scale[t.group]), q

    def latent(self, b, levels, desc, accel, bs):
        from types import SimpleNamespace

        lat = b.latent
        target = lat.dst_scene
        valid = lat.registered
        row, col = valid.nonzero(as_tuple=True)
        raw = tuple(
            x[row] if j == 2 else x[row, col][:, None] for j, x in enumerate(target.raw)
        )
        temp = SimpleNamespace(idx=torch.stack([lat.src[row], col], 1), raw=raw)
        q = self.response.queries(temp, b, desc, self.encoder.entry.operator(raw))
        n = len(lat.src)
        tok, td = self.teacher.tokens(lat.dst_scene, True)
        context = self.teacher.condition(lat.dst_scene, td, True)
        # Identical BF16 GEMM shapes for eager and graph, including the final partial chunk.
        pieces = []
        for j, chunk in enumerate(tok.split(bs)):
            c = (
                None
                if context is None
                else F.pad(context[j * bs : (j + 1) * bs], (0, 0, 0, bs - len(chunk)))
            )
            padded = F.pad(chunk, (0, 0, 0, 0, 0, 0, 0, bs - len(chunk)))
            output = (
                accel.teacher_backbone(padded, c)
                if accel
                else self.teacher.backbone_forward(padded, c)
            )
            pieces.append([x[: len(chunk)] for x in output])
        teacher = [torch.cat(parts) for parts in zip(*pieces)]
        v, l = self.response.target(q).chunk(2, -1)
        ok = torch.arange(n, device=q.device)[:, None] == row
        cond = pool(v[None], l[None], ok)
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
            return q.new_zeros(())
        per = torch.stack(terms).sum(0) / torch.stack(masks).sum(0).clamp_min(1)
        count = sum_by(torch.ones_like(per), lat.src, bs)
        return (sum_by(per, lat.src, bs) / count.clamp_min(1)).mean()

    def forward(self, b, sf=1.0, cf=1.0, accel: GraphAccel | None = None):
        if accel is not None:
            h_tok, desc = self.encoder.tokens(b)
            levels = accel.student_backbone(h_tok, self.encoder.condition(b, desc))
            features = accel.readout(levels)
        else:
            levels, desc = self.encoder(b)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=b.x.is_cuda):
                features = self.readout(levels)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=b.x.is_cuda):
            preds = []
            nb = desc.size(1)
            for proj, x in zip(self.recon, features):
                k = proj(desc).unflatten(-1, (16, 257))
                w = k[..., :256].flatten(1, 2).transpose(1, 2)
                y = (
                    torch.bmm(x, w).view(len(x), x.size(1), nb, 16)
                    + k[..., 256][:, None]
                )
                preds.append(y.float())
        hidden = b.qa & ~b.vis
        cal = [v[:, None, :, None] for v in b.scale.unbind(-1)]
        raw = b.x.masked_fill(~hidden, 0)

        def tiles(x):
            return (
                x.reshape(len(x), 14, 4, 14, 4, -1)
                .permute(0, 1, 3, 5, 2, 4)
                .flatten(1, 2)
                .flatten(-2)
            )

        n = hidden.sum(-1)
        coarse = tiles(raw.sum(-1) / n.clamp_min(1))
        wt = tiles(n.float() / 16)
        losses = {}
        for key, p, x, w in zip(
            ("fine", "deep"), preds, [raw, coarse], [hidden, wt * (wt >= 0.5)]
        ):
            err = F.smooth_l1_loss(p, transform(x, *cal), beta=0.1, reduction="none")
            losses[key] = reduce_sources(*by_band(err, w))
        total = losses["fine"] + 0.5 * losses["deep"]
        if sf:
            with torch.no_grad():
                if accel is not None:
                    th_tok, td = self.teacher.tokens(b, True)
                    teacher = accel.teacher_backbone(
                        th_tok, self.teacher.condition(b, td, True)
                    )
                else:
                    teacher = self.teacher(b, True)[0]
            support = hidden.any(2).float().mean(-1).view(-1, 1, 56, 56)
            terms = []
            for lv, head in enumerate(self.self_head, 2):
                z = F.layer_norm(teacher[lv], (teacher[lv].size(-1),))
                err = F.smooth_l1_loss(head(levels[lv]), z, reduction="none").mean(-1)
                terms.append(average(err, F.avg_pool2d(support, 2**lv).flatten(1), 1))
            losses["self_f"] = reduce_sources(
                *average(*(torch.stack(k, 1) for k in zip(*terms)), 1)
            )
            total = total + sf * losses["self_f"]
        if cf and b.cross is not None:
            t = b.cross
            pred, _ = self.response(
                t, b, levels, desc, self.encoder.entry.operator(t.raw)
            )
            losses.update(value_loss(t, pred, len(b.x), True))
            total = total + cf * losses["cross_y"]
        if cf and sf and getattr(b, "latent", None) is not None:
            losses["cross_f"] = self.latent(b, levels, desc, accel, len(b.x))
            total = total + cf * sf * losses["cross_f"]
        losses["total"] = total
        return losses

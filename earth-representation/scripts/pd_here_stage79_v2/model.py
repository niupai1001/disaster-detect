"""Stage 79 v2.1: Natural 128-token unified kernel entry, Swin/DINOv3-ConvNeXt backbones, and optional Cross-JEPA."""

from contextlib import contextmanager
from copy import deepcopy
import gc
import hashlib
import math
import torch
from torch import nn
import torch.nn.functional as F
import timm
from timm.models.swin_transformer import checkpoint_filter_fn
from pd_here_stage76.model import PhysicalReadout
from pd_here_stage76.objective import average, by_band, reduce_sources
from .physics import Operator, relative
from .data import ROOT, transform, linear_transform, inverse

SWIN_PATH = ROOT / "weights/pd_here_s60/swin_base_patch4_window7_224_22k/official.pth"
SWIN_SHA = "d5e6bcfda4c1d73bc325829745d2fabe1ef1bc9e58f651b2fd0fa9feb56a20f6"
DINOV3_CNX_DIR = ROOT / "weights/pd_here_s60/dinov3_convnext_base_lvd1689m"
DINOV3_CNX_SHA = "ec90bd798b5fc5b8e30443796a6c24a7a73e28ad85c6c0ceda78b1d249a694cc"
BACKBONES = ("swin_base", "dinov3_convnext_base")


def _verify_sha(path, expected):
    with path.open("rb") as f:
        got = hashlib.file_digest(f, "sha256").hexdigest()
    if got != expected:
        raise ValueError(f"Checksum mismatch for {path.name}: {got} != {expected}")


def load_pretrained_stem(backbone="swin_base"):
    assert backbone in BACKBONES, backbone
    if backbone == "swin_base":
        _verify_sha(SWIN_PATH, SWIN_SHA)
        ck = torch.load(SWIN_PATH, map_location="cpu", weights_only=False)
        state = ck.get("model", ck)
        w3 = state["patch_embed.proj.weight"].flatten(2).permute(1, 0, 2).contiguous()
        bias = state["patch_embed.proj.bias"].clone()
        norm = {k: state["patch_embed.norm." + k].clone() for k in ("weight", "bias")}
        return w3, bias, norm
    from transformers import DINOv3ConvNextModel

    _verify_sha(DINOV3_CNX_DIR / "model.safetensors", DINOV3_CNX_SHA)
    m = DINOv3ConvNextModel.from_pretrained(str(DINOV3_CNX_DIR))
    conv = m.stages[0].downsample_layers[0]
    ln = m.stages[0].downsample_layers[1]
    w3 = conv.weight.detach().flatten(2).permute(1, 0, 2).contiguous()
    bias = conv.bias.detach().clone()
    norm = {"weight": ln.weight.detach().clone(), "bias": ln.bias.detach().clone()}
    return w3, bias, norm


class Entry(nn.Module):
    """Unified 128-token physical kernel integral over 32 shared [128, 16] spatial bases."""

    def __init__(
        self,
        pretrained,
        input_mode="dual",
        backbone="swin_base",
        lin_clip=10.0,
        beta_wl=5.0,
        beta_pol=0.5,
    ):
        super().__init__()
        assert input_mode in ("single", "dual"), input_mode
        assert backbone in BACKBONES, backbone
        self.input_mode = input_mode
        self.backbone = backbone
        self.lin_clip = float(lin_clip)
        self.beta_wl = float(beta_wl)
        self.beta_pol = float(beta_pol)
        self.operator = Operator()
        planes = 2 if input_mode == "dual" else 1
        self.U = nn.Parameter(
            torch.empty(32, 128, 16) if planes == 1 else torch.empty(32, 128, 2, 16)
        )
        nn.init.normal_(self.U, std=0.025)
        self.generate = nn.Sequential(
            nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 32)
        )
        # Zero-init residual projection so step-0 matches the canonical physical anchor
        # while allowing unconstrained full-strength gradients from step 1 (no 0.1*tanh cap).
        nn.init.zeros_(self.generate[-1].weight)
        nn.init.zeros_(self.generate[-1].bias)
        self.register_buffer(
            "_v_wl",
            torch.tensor(
                [
                    [1.0, -1.0 / math.sqrt(3.0)],
                    [0.0, 2.0 / math.sqrt(3.0)],
                    [-1.0, -1.0 / math.sqrt(3.0)],
                ],
                dtype=torch.float32,
            ),
            persistent=False,
        )
        self.register_buffer(
            "_v_pol", torch.tensor([1.0, 0.0, -1.0], dtype=torch.float32), persistent=False
        )
        self.bias = nn.Parameter(torch.zeros(128))
        eps = 1e-6 if backbone == "dinov3_convnext_base" else 1e-5
        self.norm = nn.LayerNorm(128, eps=eps)
        if pretrained:
            w3, bias, norm = load_pretrained_stem(backbone)
            with torch.no_grad():
                if planes == 1:
                    self.U[:3].copy_(w3)
                else:
                    self.U[:3, :, 0, :].copy_(w3)
                    # Zero-init linear stream on pretrained bases so step-0 distribution
                    # matches pretrained backbone exactly while receiving full grad at step 1.
                    self.U[:3, :, 1, :].zero_()
                self.bias.copy_(bias)
                self.norm.load_state_dict(norm)

    def _anchor_logits(self, f: torch.Tensor) -> torch.Tensor:
        u = f[..., 0]
        has_wl = f[..., 2]
        s1_rx = f[..., 38]
        sech = 1.0 / torch.cosh(u.clamp(-15.0, 15.0))
        th = torch.tanh(u)
        psi1 = has_wl * sech * th
        psi2 = has_wl * sech * (1.0 - 2.0 * th * th)
        return (
            self.beta_wl
            * (psi1[..., None] * self._v_wl[:, 0] + psi2[..., None] * self._v_wl[:, 1])
            + self.beta_pol * s1_rx[..., None] * self._v_pol
        )

    def forward(self, b, full=False, reference=False):
        q = b.qa if full else b.vis
        d, pred = self.operator(b.raw)
        c, s = b.scale[:, :, :2].unbind(-1)
        raw_x = b.x.masked_fill(~q, 0)
        x = transform(raw_x, c[:, None, :, None], s[:, None, :, None]).masked_fill(
            ~q, 0
        )
        # Per-pixel multiplicity accounts for missing copies. Mean fill only within a
        # partially observed patch; an entirely absent patch becomes a mask token.
        rep = b.raw[3]
        counts = (
            (rep @ q.transpose(1, 2).flatten(2).float())
            .view_as(q.transpose(1, 2))
            .transpose(1, 2)
        )
        density = q.float() / counts.clamp_min(1)
        den = density.sum(2, True)
        weight = density / den.clamp_min(1.0)
        z = x * weight
        valid = den > 0
        valid_den = valid.sum(-1, True).clamp_min(1)
        z = z + (~valid) * z.sum(-1, True) / valid_den
        n, _, nb, _ = q.shape
        if reference:
            # Pure grayscale reference (equal 1/1/1 sum of the 3 pretrained 128x16 bases).
            alpha_pre = torch.ones((n, nb, 3), dtype=x.dtype, device=x.device)
            if self.input_mode == "single":
                k = (alpha_pre @ self.U[:3].flatten(1)).view(n, nb, 128, 16)
                tok = torch.bmm(z.flatten(2), k.transpose(2, 3).flatten(1, 2)) + self.bias
            else:
                k = (alpha_pre @ self.U[:3, :, 0, :].flatten(1)).view(n, nb, 128, 16)
                tok = torch.bmm(z.flatten(2), k.transpose(2, 3).flatten(1, 2)) + self.bias
            return self.norm(tok), valid.any((2, 3)), pred

        z0 = self._anchor_logits(b.raw[1])
        delta = self.generate(d)
        alpha_pre = 3.0 * F.softmax(z0 + delta[..., :3], dim=-1)
        alpha = torch.cat([alpha_pre, delta[..., 3:]], dim=-1)
        if self.input_mode == "single":
            k = (alpha @ self.U.flatten(1)).view(n, nb, 128, 16)
            tok = torch.bmm(z.flatten(2), k.transpose(2, 3).flatten(1, 2)) + self.bias
        else:
            cl, sl = b.lin_scale.unbind(-1)
            xl = linear_transform(
                raw_x, cl[:, None, :, None], sl[:, None, :, None], self.lin_clip
            ).masked_fill(~q, 0)
            zl = xl * weight
            zl = zl + (~valid) * zl.sum(-1, True) / valid_den
            k = (alpha @ self.U.flatten(1)).view(n, nb, 128, 32)
            z_dual = torch.cat([z, zl], dim=-1)
            tok = (
                torch.bmm(z_dual.flatten(2), k.transpose(2, 3).flatten(1, 2)) + self.bias
            )
        return self.norm(tok), valid.any((2, 3)), pred


class Encoder(nn.Module):
    widths = (128, 256, 512, 1024)

    def __init__(self, pretrained=True, input_mode="dual", backbone="swin_base"):
        super().__init__()
        assert backbone in BACKBONES, backbone
        self.input_mode = input_mode
        self.backbone = backbone
        self.entry = Entry(pretrained, input_mode=input_mode, backbone=backbone)
        self.mask = nn.Parameter(torch.zeros(128))
        nn.init.normal_(self.mask, std=0.02)
        if backbone == "swin_base":
            m = timm.create_model(
                "swin_base_patch4_window7_224.ms_in22k",
                pretrained=False,
                num_classes=0,
                strict_img_size=False,
            )
            if pretrained:
                _verify_sha(SWIN_PATH, SWIN_SHA)
                ck = torch.load(SWIN_PATH, map_location="cpu", weights_only=False)
                sd = checkpoint_filter_fn(ck.get("model", ck), m)
                m.layers.load_state_dict(
                    {k[7:]: v for k, v in sd.items() if k.startswith("layers.")},
                    strict=True,
                )
            self.layers = m.layers
            self.exits = nn.ModuleList(nn.LayerNorm(d) for d in self.widths)
        else:
            from transformers import DINOv3ConvNextConfig, DINOv3ConvNextModel

            if pretrained:
                _verify_sha(DINOV3_CNX_DIR / "model.safetensors", DINOV3_CNX_SHA)
                m = DINOv3ConvNextModel.from_pretrained(str(DINOV3_CNX_DIR))
            else:
                cfg = DINOv3ConvNextConfig(
                    hidden_sizes=[128, 256, 512, 1024], depths=[3, 3, 27, 3]
                )
                m = DINOv3ConvNextModel(cfg)
            # Stage 0 stem (4x4 conv + LN) is already absorbed into unified Entry.
            m.stages[0].downsample_layers = nn.ModuleList()
            self.layers = m.stages
            self.exits = nn.ModuleList(nn.LayerNorm(d, eps=1e-6) for d in self.widths)
            if pretrained:
                self.exits[3].load_state_dict(m.layer_norm.state_dict())

    def tokens(self, b, full=False, reference=False):
        x, ok, d = self.entry(b, full, reference)
        return torch.where(ok[..., None], x, self.mask).reshape(-1, 56, 56, 128), d

    def backbone_forward(self, h):
        levels = []
        if self.backbone == "swin_base":
            for layer, norm in zip(self.layers, self.exits):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h = layer(h)
                h = h.float()
                levels.append(norm(h.flatten(1, 2)))
        else:
            h = h.permute(0, 3, 1, 2).contiguous()
            for si, (stage, norm) in enumerate(zip(self.layers, self.exits)):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    if si > 0:
                        for dl in stage.downsample_layers:
                            h = dl(h)
                    for blk in stage.layers:
                        h = blk(h)
                h = h.float()
                levels.append(norm(h.flatten(2).transpose(1, 2)))
        return levels

    def forward(self, b, full=False, reference=False):
        h, d = self.tokens(b, full, reference)
        return self.backbone_forward(h), d


class _BackboneCore(nn.Module):
    def __init__(self, enc: Encoder):
        super().__init__()
        self.backbone = enc.backbone
        self.layers = enc.layers
        self.exits = enc.exits

    def forward(self, h):
        out = []
        if self.backbone == "swin_base":
            for layer, norm in zip(self.layers, self.exits):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h = layer(h)
                h = h.float()
                out.append(norm(h.flatten(1, 2)))
        else:
            h = h.permute(0, 3, 1, 2).contiguous()
            for si, (stage, norm) in enumerate(zip(self.layers, self.exits)):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    if si > 0:
                        for dl in stage.downsample_layers:
                            h = dl(h)
                    for blk in stage.layers:
                        h = blk(h)
                h = h.float()
                out.append(norm(h.flatten(2).transpose(1, 2)))
        return tuple(out)


class _ReadoutCore(nn.Module):
    def __init__(self, ro):
        super().__init__()
        self.ro = ro

    def forward(self, c0, c1, c2, c3):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.ro((c0, c1, c2, c3))


@contextmanager
def _no_gc():
    gc.collect()
    torch.cuda.synchronize()
    was = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was:
            gc.enable()


class GraphAccel:
    """Zero-drift CUDA Graph accelerator for student backbone, readout, and EMA teacher."""

    def __init__(self, net):
        self.net = net
        self._stu_core = _BackboneCore(net.encoder)
        self._tch_core = _BackboneCore(net.teacher).eval()
        self._stu_graphs = {}
        self._stu_nograd_graphs = {}
        self._stu_phase = None
        self._ro_graphs = {}
        self._ro_phase = None
        self._tch_graphs = {}
        self._tch_pool = torch.cuda.graphs.graph_pool_handle()

    def _capture_rng(self):
        return torch.random.fork_rng(devices=[next(self.net.parameters()).device])

    def student_backbone(self, h: torch.Tensor) -> list[torch.Tensor]:
        n = h.size(0)
        training = self.net.encoder.training
        bb_grad = next(self.net.encoder.layers.parameters()).requires_grad
        h_grad = h.requires_grad
        phase = (training, h_grad, bb_grad)
        if self._stu_phase is not None and self._stu_phase != phase:
            self._stu_graphs.clear()
            self._stu_nograd_graphs.clear()
        self._stu_phase = phase
        if not h_grad and not bb_grad:
            rec = self._stu_nograd_graphs.get(n)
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
                    self._stu_nograd_graphs[n] = rec
            g, xb, yb = rec
            xb.copy_(h)
            g.replay()
            return [y.clone() for y in yb]
        key = (n, training, h_grad, bb_grad)
        fn = self._stu_graphs.get(key)
        if fn is None:
            with _no_gc():
                sx = torch.zeros_like(h, requires_grad=h_grad)
                with self._capture_rng():
                    fn = torch.cuda.make_graphed_callables(
                        _BackboneCore(self.net.encoder), (sx,)
                    )
                self._stu_graphs[key] = fn
        return list(fn(h))

    def readout(self, levels: list[torch.Tensor]):
        training = self.net.readout.training
        req = levels[0].requires_grad
        phase = (training, req)
        if self._ro_phase is not None and self._ro_phase != phase:
            self._ro_graphs.clear()
        self._ro_phase = phase
        key = (levels[0].size(0), training, req)
        fn = self._ro_graphs.get(key)
        if fn is None:
            with _no_gc():
                s_in = tuple(
                    torch.zeros_like(lv, requires_grad=lv.requires_grad) for lv in levels
                )
                with self._capture_rng():
                    fn = torch.cuda.make_graphed_callables(
                        _ReadoutCore(self.net.readout), s_in
                    )
                self._ro_graphs[key] = fn
        return fn(*levels)

    @torch.no_grad()
    def teacher_backbone(self, h: torch.Tensor) -> list[torch.Tensor]:
        n = h.size(0)
        if n == 0 or n > 32:
            return list(self._tch_core(h))
        rec = self._tch_graphs.get(n)
        if rec is None:
            with _no_gc():
                xb = torch.zeros_like(h)
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3):
                        _ = self._tch_core(xb)
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=self._tch_pool):
                    yb = self._tch_core(xb)
                rec = (g, xb, yb)
                self._tch_graphs[n] = rec
        g, xb, yb = rec
        xb.copy_(h)
        g.replay()
        return [y.clone() for y in yb]

    @torch.no_grad()
    def teacher_backbone_chunked(self, h: torch.Tensor, chunk: int = 20) -> list[torch.Tensor]:
        """Reuse the single fixed-size teacher CUDA Graph across arbitrary target counts."""
        n = h.size(0)
        if n == 0:
            return list(self._tch_core(h))
        if n == chunk:
            return self.teacher_backbone(h)
        outs = [[], [], [], []]
        for start in range(0, n, chunk):
            sub = h[start : start + chunk]
            m = sub.size(0)
            if m < chunk:
                pad = sub.new_zeros((chunk - m, *sub.shape[1:]))
                sub_in = torch.cat([sub, pad], dim=0)
            else:
                sub_in = sub
            lvs = self.teacher_backbone(sub_in)
            for idx, lv in enumerate(lvs):
                outs[idx].append(lv[:m])
        return [torch.cat(chunks, dim=0) for chunks in outs]


def sum_by(x, i, n):
    return x.new_zeros((n, *x.shape[1:])).index_add_(0, i, x)


def reduce_cells(t, x):
    return sum_by(x, t.group, len(t.labels))


def means(t, x):
    w = t.weight.reshape(-1, *([1] * (x.ndim - 1)))
    return reduce_cells(t, x * w) / reduce_cells(t, w).clamp_min(1e-12)


def area_read(feat, mapping, count):
    r, c, w = mapping
    return sum_by(feat.flatten(0, 1)[c] * w[:, None], r, count)


def area_features(t, levels):
    out = []
    for f, m in zip(levels, t.mapping):
        out.append(area_read(f, m, t.count))
    return torch.cat(out, -1)[t.source]


class Response(nn.Module):
    def __init__(self):
        super().__init__()
        self.map = nn.ModuleList(nn.Linear(d, 64) for d in [256, 512, 1024])
        self.pair = nn.Sequential(
            nn.Linear(128 * 3 + 50, 192), nn.SiLU(), nn.Linear(192, 128)
        )
        self.bg = nn.Sequential(nn.Linear(320, 128), nn.SiLU(), nn.Linear(128, 1))
        self.film = nn.Linear(320, 256)
        self.local = nn.Linear(192, 128, bias=False)
        self.out = nn.Linear(128, 1, bias=False)

    def forward(self, t, b, levels, src, target, return_rel=False):
        idx = t.idx[:, 0]
        j = t.group
        a = src[idx]
        dst = target.expand_as(a)
        delta = relative(b.raw, t.raw, t.idx)
        rel = self.pair(torch.cat([a, dst, a * dst, delta], -1))
        mask = b.vis.any((1, 3)).float()
        density = mask / (b.raw[3] @ mask[..., None]).squeeze(-1).clamp_min(1)
        w = density[idx]
        rel = (rel * w[..., None]).sum(1) / w.sum(1, True).clamp_min(1)
        x = area_features(t, [m(f) for m, f in zip(self.map, levels[1:])])
        context = means(t, x)
        cond = torch.cat([context, rel], -1)
        c, s, sbg, sloc = t.scale.T
        bg = inverse(self.bg(cond).squeeze(-1), c, s)
        gamma, beta = self.film(cond).chunk(2, -1)
        h = self.local(x - context[j])
        raw = self.out(F.silu((1 + gamma[j]) * h + beta[j])).squeeze(-1)
        loc = (raw - means(t, raw)[j]) * sloc[j]
        if return_rel:
            return bg, loc, rel
        return bg, loc


class CrossLatentHead(nn.Module):
    """Physics-conditioned Cross-JEPA latent predictor (C2/C3)."""

    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.cond = nn.Linear(128, 2 * d)
        self.fc1 = nn.Linear(d, d)
        self.fc2 = nn.Linear(d, d)
        nn.init.zeros_(self.cond.weight)
        nn.init.zeros_(self.cond.bias)

    def forward(self, src_feat, rel_dir):
        gamma, beta = self.cond(rel_dir).chunk(2, dim=-1)
        h = self.norm(src_feat) * (1.0 + gamma) + beta
        return self.fc2(F.gelu(self.fc1(h)))


def cross_loss(t, bg, loc):
    # All averages precede any nonlinearity. Separate robust, fixed physical scales.
    mu = means(t, t.y)
    j = t.group
    c, _, sbg, sloc = t.scale.T
    loss = lambda x, y: F.smooth_l1_loss(x, y, beta=0.1, reduction="none")
    bgerr = loss(transform(bg, c, sbg), transform(mu, c, sbg))
    detail = t.y - mu[j]
    err = means(t, loss(transform(loc, 0, sloc[j]), transform(detail, 0, sloc[j])))
    active = reduce_cells(t, torch.ones_like(j)) >= 2
    return bgerr, err, active


def equal_source(t, values, valid, bs):
    # equal bands within direction, directions within source, then active sources.
    if hasattr(t, "dir_idx"):
        i = t.dir_idx
        n = t.n_dirs
    else:
        keys = {}
        ix = [keys.setdefault((a, b), len(keys)) for a, b, _, _ in t.labels]
        i = torch.tensor(ix, device=values.device)
        n = len(keys)
    den = sum_by(valid.float(), i, n)
    direction = sum_by(values * valid, i, n) / den.clamp_min(1)
    src = torch.zeros(n, dtype=torch.long, device=i.device).scatter_(0, i, t.idx[:, 0])
    count = sum_by((den > 0).float(), src, bs)
    return reduce_sources(sum_by(direction, src, bs) / count.clamp_min(1), count > 0)


def equal_source_dir(dir_src, values, bs):
    # Equal directions within source, then equal active sources.
    count = sum_by(torch.ones_like(values), dir_src, bs)
    return reduce_sources(sum_by(values, dir_src, bs) / count.clamp_min(1), count > 0)


class Model(nn.Module):
    def __init__(
        self,
        pretrained=True,
        input_mode="dual",
        backbone="swin_base",
        cross_f_weight=0.0,
    ):
        super().__init__()
        self.input_mode = input_mode
        self.backbone = backbone
        self.cross_f_weight = float(cross_f_weight)
        self.encoder = Encoder(pretrained, input_mode=input_mode, backbone=backbone)
        self.teacher = deepcopy(self.encoder).requires_grad_(False).eval()
        self.readout = PhysicalReadout()
        self.response = Response()
        self.recon = nn.ModuleList(nn.Linear(128, 16 * 257) for _ in range(2))
        self.self_head = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
            for d in (512, 1024)
        )
        self.cross_latent = (
            nn.ModuleList(CrossLatentHead(d) for d in (512, 1024))
            if self.cross_f_weight > 0
            else None
        )

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    def cross(self, b, levels, src, return_rel=False):
        t = b.cross
        target = self.encoder.entry.operator(t.raw)[1]
        return self.response(t, b, levels, src, target, return_rel=return_rel)

    @torch.no_grad()
    def _teacher_chunked_eager(self, h: torch.Tensor, chunk: int = 20) -> list[torch.Tensor]:
        n = h.size(0)
        if n == 0 or n == chunk:
            return self.teacher.backbone_forward(h)
        outs = [[], [], [], []]
        for start in range(0, n, chunk):
            sub = h[start : start + chunk]
            m = sub.size(0)
            if m < chunk:
                pad = sub.new_zeros((chunk - m, *sub.shape[1:]))
                sub_in = torch.cat([sub, pad], dim=0)
            else:
                sub_in = sub
            lvs = self.teacher.backbone_forward(sub_in)
            for idx, lv in enumerate(lvs):
                outs[idx].append(lv[:m])
        return [torch.cat(chunks, dim=0) for chunks in outs]

    def cross_latent_loss(self, b, levels, rel, accel: GraphAccel | None = None):
        t = b.cross
        lat = t.latent
        dst = lat.dst_scene
        # Density-weighted aggregation of target-band relation vectors -> observation rel_dir
        dmask = dst.qa.any((1, 3)).float()
        ddens = dmask / (dst.raw[3] @ dmask[..., None]).squeeze(-1).clamp_min(1)
        gw = ddens[lat.group_dst_band[:, 0], lat.group_dst_band[:, 1]]
        rel_dir = sum_by(rel * gw[:, None], t.dir_idx, t.n_dirs) / sum_by(
            gw, t.dir_idx, t.n_dirs
        ).clamp_min(1e-12)[:, None]
        with torch.no_grad():
            th_tok, _ = self.teacher.tokens(dst, full=True)
            if accel is not None:
                teacher_dst = accel.teacher_backbone_chunked(th_tok, chunk=len(b.x))
            else:
                teacher_dst = self._teacher_chunked_eager(th_tok, chunk=len(b.x))
        w_sum = sum_by(lat.weight, lat.group, t.n_dirs).clamp_min(1e-12)
        terms = []
        for idx_lv, (lv, head) in enumerate(zip((2, 3), self.cross_latent)):
            src_f = area_read(levels[lv], lat.src_map[idx_lv], lat.count)
            tgt_f = area_read(teacher_dst[lv], lat.dst_map[idx_lv], lat.count)
            tgt_n = F.layer_norm(tgt_f, (tgt_f.size(-1),))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = head(src_f, rel_dir[lat.group]).float()
            err = F.smooth_l1_loss(pred, tgt_n, reduction="none").mean(-1)
            dir_err = sum_by(err * lat.weight, lat.group, t.n_dirs) / w_sum
            terms.append(equal_source_dir(lat.dir_src, dir_err, len(b.x)))
        return 0.5 * (terms[0] + terms[1])

    def forward(self, b, sf=1.0, cf=1.0, accel: GraphAccel | None = None):
        if accel is not None:
            h_tok, desc = self.encoder.tokens(b)
            levels = accel.student_backbone(h_tok)
            features = accel.readout(levels)
        else:
            levels, desc = self.encoder(b)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                features = self.readout(levels)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            preds = []
            nb = desc.size(1)
            for proj, x in zip(self.recon, features):
                k = proj(desc).unflatten(-1, (16, 257))
                w = k[..., :256].flatten(1, 2).transpose(1, 2)
                y = torch.bmm(x, w).view(len(x), x.size(1), nb, 16) + k[..., 256][:, None]
                preds.append(y.float())
        hidden = b.qa & ~b.vis
        c, s = [v[:, None, :, None] for v in b.scale[..., :2].unbind(-1)]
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
            err = F.smooth_l1_loss(p, transform(x, c, s), beta=0.1, reduction="none")
            losses[key] = reduce_sources(*by_band(err, w))
        total = losses["fine"] + 0.5 * losses["deep"]
        if sf:
            with torch.no_grad():
                if accel is not None:
                    th_tok, _ = self.teacher.tokens(b, True)
                    teacher = accel.teacher_backbone(th_tok)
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
            want_lat = (
                self.cross_f_weight > 0
                and self.cross_latent is not None
                and getattr(b.cross, "latent", None) is not None
            )
            if want_lat:
                bg, loc, rel = self.cross(b, levels, desc, return_rel=True)
            else:
                bg, loc = self.cross(b, levels, desc)
            u, v, active = cross_loss(b.cross, bg, loc)
            losses["bg"] = equal_source(b.cross, u, torch.ones_like(active), len(b.x))
            losses["loc"] = equal_source(b.cross, v, active, len(b.x))
            losses["cross_x"] = losses["bg"] + losses["loc"]
            if want_lat:
                losses["cross_f"] = self.cross_latent_loss(b, levels, rel, accel=accel)
                total = total + cf * (
                    losses["cross_x"] + self.cross_f_weight * losses["cross_f"]
                )
            else:
                total = total + cf * losses["cross_x"]
        losses["total"] = total
        return losses

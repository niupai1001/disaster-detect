"""Single-plane set encoder and directed physical/latent predictions."""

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


def _verify_sha(path, expected):
    with path.open("rb") as f:
        got = hashlib.file_digest(f, "sha256").hexdigest()
    if got != expected:
        raise ValueError(f"Checksum mismatch for {path.name}: {got} != {expected}")


from pd_here_stage79_v2.model import (
    GraphAccel,
    area_features,
    area_read,
    sum_by,
    means,
    reduce_cells,
    equal_source,
    CrossLatentHead,
)


def pool(v, s, ok):
    logits = s.float().masked_fill(~ok[..., None], torch.finfo(torch.float32).min)
    return (logits.softmax(-2) * ok[..., None] * v.float()).sum(-2)


class Entry(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.operator = Operator(mode)

        def block(n, gain=1.0):
            layer = nn.Linear(n, 128, bias=False)
            nn.init.orthogonal_(layer.weight, gain=gain)
            return layer

        self.u = block(16, 2.5)
        self.g = block(16, 2.5)
        self.mu = block(16, 0.05)
        self.d1 = block(128, 0.4)
        self.d2 = block(128, 1.5)
        self.m1 = block(16, 0.1)
        self.m2 = block(16, 0.1)
        self.v = block(128)
        self.s = block(128, 0.2)
        self.cd = block(128, 0.2)
        self.rm = block(16, 0.1)
        self.proj = block(128)
        self.norm = nn.LayerNorm(128)

    def forward(self, b, full=False, reference=False):
        q = b.qa if full else b.vis
        c, s = b.scale[..., :2].unbind(-1)
        x = transform(
            b.x.masked_fill(~q, 0), c[:, None, :, None], s[:, None, :, None]
        ).masked_fill(~q, 0)
        d, p = self.operator(b.raw)
        valid = q.any(-1)
        missing = (~q).float()
        u = self.u(x) + self.mu(missing)
        mod = 1 + 0.5 * torch.tanh(self.d1(d)[:, None] + self.m1(missing))
        h = (u * mod) * F.silu(self.g(x) + self.d2(d)[:, None] + self.m2(missing))
        v = self.v(h)
        l = self.s(h) + self.cd(d)[:, None] + self.rm(missing)
        return self.norm(self.proj(pool(v, l, valid))), valid.any(-1), p


class Encoder(nn.Module):
    widths = (128, 256, 512, 1024)

    def __init__(self, pretrained=True, input_mode="phys", backbone="swin_base"):
        super().__init__()
        assert backbone == "swin_base" and input_mode in ("phys", "id")
        self.input_mode = input_mode
        self.backbone = backbone
        self.entry = Entry(input_mode)
        self.mask = nn.Parameter(torch.randn(128) * 0.02)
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
            self.exits = nn.ModuleList(nn.LayerNorm(d) for d in self.widths)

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
        return levels

    def forward(self, b, full=False, reference=False):
        h, d = self.tokens(b, full, reference)
        return self.backbone_forward(h), d


class Response(nn.Module):
    def __init__(self):
        super().__init__()
        self.map = nn.ModuleList(nn.Linear(d, 64) for d in (256, 512, 1024))
        self.pair = nn.Sequential(nn.Linear(277, 192), nn.GELU(), nn.Linear(192, 256))
        self.target = nn.Linear(128, 256)
        self.local = nn.Sequential(nn.Linear(320, 128), nn.GELU(), nn.Linear(128, 1))

    def queries(self, t, b, src, dst):
        i = t.idx[:, 0]
        a = src[i]
        v, l = self.pair(
            torch.cat([a, dst.expand_as(a), relative(b.raw, t.raw, t.idx)], -1)
        ).chunk(2, -1)
        q = pool(v, l, b.vis.any((1, 3))[i])
        return q

    def forward(self, t, b, levels, src, dst):
        q = self.queries(t, b, src, dst)
        h = area_features(t, [proj(f) for proj, f in zip(self.map, levels[1:])])
        y = self.local(torch.cat([h, q[t.group]], -1)).squeeze(-1)
        c, s = t.scale[:, :2].T
        return inverse(y, c[t.group], s[t.group]), q


def value_loss(t, y):
    mu = means(t, y)
    true = means(t, t.y)
    j = t.group

    def err(x):
        return F.smooth_l1_loss(x, torch.zeros_like(x), beta=0.1, reduction="none")

    bg = err((mu - true) / t.scale[:, 2])
    loc = means(t, err((y - mu[j] - t.y + true[j]) / t.scale[j, 3]))
    active = reduce_cells(t, torch.ones_like(j)) >= 2
    return bg, loc, active


class Model(nn.Module):
    def __init__(self, pretrained=True, input_mode="phys"):
        super().__init__()
        self.encoder = Encoder(pretrained, input_mode)
        self.teacher = deepcopy(self.encoder).requires_grad_(False).eval()
        self.readout = PhysicalReadout()
        self.response = Response()
        self.recon = nn.ModuleList(nn.Linear(128, 16 * 257) for _ in range(2))
        self.self_head = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
            for d in (512, 1024)
        )
        self.cross_latent = nn.ModuleList(CrossLatentHead(d) for d in (512, 1024))

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    def cross(self, b, levels, desc):
        t = b.cross
        return self.response(t, b, levels, desc, self.encoder.entry.operator(t.raw)[1])

    def latent(self, b, levels, desc, accel, bs):
        from types import SimpleNamespace

        lat = b.latent
        target = lat.dst_scene
        valid = target.qa.any((1, 3))
        row, col = valid.nonzero(as_tuple=True)
        raw = tuple(
            x[row] if j == 2 else x[row, col][:, None] for j, x in enumerate(target.raw)
        )
        temp = SimpleNamespace(idx=torch.stack([lat.src[row], col], 1), raw=raw)
        q = self.response.queries(temp, b, desc, self.encoder.entry.operator(raw)[1])
        n = len(lat.src)
        tok, _ = self.teacher.tokens(lat.dst_scene, True)
        teacher = (
            accel.teacher_backbone_chunked(tok, chunk=bs)
            if accel
            else self.teacher.backbone_forward(tok)
        )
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
                y = (
                    torch.bmm(x, w).view(len(x), x.size(1), nb, 16)
                    + k[..., 256][:, None]
                )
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
            t = b.cross
            y, q = self.cross(b, levels, desc)
            u, v, active = value_loss(t, y)
            bs = len(b.x)
            t.src_ids = set(a for a, _, _, _ in t.labels)
            factor = len(t.src_ids) / bs
            losses["bg"] = factor * equal_source(t, u, torch.ones_like(active), bs)
            losses["loc"] = factor * equal_source(
                t, v * active, torch.ones_like(active), bs
            )
            total = total + cf * (losses["bg"] + losses["loc"])
        if cf and getattr(b, "latent", None) is not None:
            losses["cross_f"] = self.latent(b, levels, desc, accel, len(b.x))
            total = total + cf * sf * losses["cross_f"]
        losses["total"] = total
        return losses

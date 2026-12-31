"""Joint Fourier observations, generated patch kernels and directed predictions."""

import hashlib
from copy import deepcopy

import timm
import torch
import torch.nn.functional as F
from pd_here_stage76.model import PhysicalReadout
from pd_here_stage76.objective import average, by_band, reduce_sources
from pd_here_stage79_v2.model import (
    GraphAccel,
    area_features,
    area_read,
    equal_source,
    means,
    sum_by,
)
from timm.models.swin_transformer import checkpoint_filter_fn
from torch import nn

from .data import ROOT, inverse, transform
from .physics import Operator, relative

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


class Entry(nn.Module):
    """Joint descriptor -> full signed 4x4 kernels, shared over spatial locations."""

    def __init__(self, mode):
        super().__init__()
        self.operator = Operator(mode)
        self.generate = nn.Linear(128, 128 * 17, bias=False)
        nn.init.orthogonal_(self.generate.weight)
        self.proj = nn.Linear(128, 128, bias=False)
        nn.init.eye_(self.proj.weight)
        self.norm = nn.LayerNorm(128)

    def kernels(self, d):
        w = self.generate(d).unflatten(-1, (128, 17))
        # Centre across OUTPUT filters, never across pixels or input bands.
        # Flat targets and single-band images must retain their DC information.
        return w - w.mean(-2, keepdim=True)

    def forward(self, b, full=False, reference=False):
        q = b.qa if full else b.vis
        x = transform(b.x.masked_fill(~q, 0), *b.scale[:, None, :, :, None].unbind(3))
        x = x.masked_fill(~q, 0)
        d = self.operator(b.raw)
        w = self.kernels(d)
        valid = q.any(-1)
        # The final column is a generated bias, active only on observed patches.
        # A single uniform band would otherwise lose amplitude under LayerNorm.
        x = torch.cat((x, valid.unsqueeze(-1).to(x.dtype)), dim=-1)
        # Average the valid, signed channel contributions.
        # No positive gate, band slots, per-band norm, or RGB backprojection.
        if reference:
            y = torch.einsum("npbs,nbks->npk", x, w)
        else:
            y = torch.bmm(x.flatten(2), w.transpose(2, 3).flatten(1, 2))
        y = y / valid.sum(-1, keepdim=True).clamp_min(1)
        return self.norm(self.proj(y)), valid.any(-1), d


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

    def backbone_forward(self, h):
        levels = []
        if self.backbone == "swin_base":
            for layer, norm in zip(self.layers, self.exits):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=h.is_cuda):
                    h = layer(h)
                h = h.float()
                levels.append(norm(h.flatten(1, 2)))
        return levels

    def forward(self, b, full=False, reference=False):
        h, d = self.tokens(b, full, reference)
        return self.backbone_forward(h), d


class Response(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.map = nn.ModuleList(nn.Linear(d, 64) for d in (256, 512, 1024))
        self.pair = nn.Sequential(
            nn.Linear(128 * 3 + 23, 192), nn.GELU(), nn.Linear(192, 256)
        )
        self.target = nn.Linear(128, 256)
        self.local = nn.Sequential(nn.Linear(320, 128), nn.GELU(), nn.Linear(128, 1))

    def queries(self, t, b, src, dst):
        i = t.idx[:, 0]
        a = src[i]
        # Directional correlation in the joint Fourier coordinates. Swapping
        # source and target conjugates the relative phase (imaginary part).
        x, y = b.raw[0][i].chunk(2, -1)
        p, r = t.raw[0].chunk(2, -1)
        relation = torch.cat((p * x + r * y, r * x - p * y), dim=-1)
        if self.mode == "id":
            relation = dst - a
        v, l = self.pair(
            torch.cat(
                (a, dst.expand_as(a), relation, relative(b.raw, t.raw, t.idx)), dim=-1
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


def value_loss(t, y, bs):
    # Aggregate the measured signal in physical units first. Use the same
    # invertible calibration as the masked targets, not per-pair fitted scales.
    target = transform(t.y, *t.scale[t.group].T)
    per_band = means(t, F.smooth_l1_loss(y, target, beta=0.1, reduction="none"))
    valid = torch.ones_like(per_band, dtype=torch.bool)
    return (
        equal_source(t, per_band, valid, bs) * len({a for a, _, _, _ in t.labels}) / bs
    )


class Model(nn.Module):
    def __init__(self, pretrained=True, input_mode="phys"):
        super().__init__()
        self.encoder = Encoder(pretrained, input_mode)
        self.teacher = deepcopy(self.encoder).requires_grad_(False).eval()
        self.readout = PhysicalReadout()
        self.response = Response(input_mode)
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
        y, q = self.response(t, b, levels, desc, self.encoder.entry.operator(t.raw))
        return inverse(y, *t.scale[t.group].T), q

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
        q = self.response.queries(temp, b, desc, self.encoder.entry.operator(raw))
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
            pred, _ = self.response(
                t, b, levels, desc, self.encoder.entry.operator(t.raw)
            )
            losses["cross_y"] = value_loss(t, pred, len(b.x))
            total = total + cf * losses["cross_y"]
        if cf and sf and getattr(b, "latent", None) is not None:
            losses["cross_f"] = self.latent(b, levels, desc, accel, len(b.x))
            total = total + cf * sf * losses["cross_f"]
        losses["total"] = total
        return losses

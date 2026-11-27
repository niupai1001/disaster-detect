"""Physical descriptors, dual native stems, Group-Swin, and native readout."""
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
from math import log

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .geometry import WorkGrid, footprint_map
from .data import Physics


@dataclass(frozen=True)
class Config:
    slots: int = 16
    stride: int = 2
    spectral: str = 'band_self_then_latent'
    readout: str = 'all'
    descriptor: str = 'correct'
    position_chunk: int = 128
    target_chunk: int = 16384
    target_descriptor: str = 'correct'
    attribute_dropout: float = .15
    curve_holdout: float = .15
    curve_loss_weight: float = .05

    def __post_init__(self):
        if (self.slots not in (4, 8, 16, 32) or self.stride not in (1, 2)
                or self.spectral not in ('band_self_then_latent', 'latent_only')
                or self.readout not in ('all', 'fine')
                or self.descriptor not in ('correct', 'missing', 'shuffled')
                or self.target_descriptor not in ('correct', 'missing', 'shuffled')
                or not 0 <= self.attribute_dropout < 1 or not 0 <= self.curve_holdout < 1
                or not 0 <= self.curve_loss_weight < float('inf')
                or min(self.position_chunk, self.target_chunk) < 1):
            raise ValueError('Invalid PD-HERE model configuration')


@dataclass(frozen=True)
class Stage:
    values: torch.Tensor
    grid: WorkGrid
    support: torch.Tensor


@dataclass(frozen=True)
class EncoderPyramid:
    stages: tuple[Stage, Stage, Stage]


def mlp(width, hidden, output):
    return nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, output))


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(width, width)
        self.kv = nn.Linear(width, width * 2)
        self.out = nn.Linear(width, width)

    def forward(self, x, context=None, valid=None, bias=None):
        if context is None:
            context = x
        q = self.q(x).unflatten(-1, (self.heads, -1)).transpose(1, 2)
        k, v = (z.unflatten(-1, (self.heads, -1)).transpose(1, 2)
                for z in self.kv(context).chunk(2, dim=-1))
        if valid is not None:
            allowed = valid[:, None, None, :]
            bias = allowed if bias is None else bias.masked_fill(~allowed, -torch.inf)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        y = self.out(y.transpose(1, 2).flatten(2))
        if valid is not None:
            y = y.masked_fill(~valid.any(-1)[:, None, None], 0.)
        return y


class Descriptor(nn.Module):
    names = ('center', 'bandwidth', 'srf', 'gsd', 'psf', 'mtf')
    states = ('missing', 'observed', 'estimated', 'not_applicable', 'withheld')

    def __init__(self):
        super().__init__()
        self.fields = nn.ModuleList(mlp(10, 32, 32) for _ in self.names)
        self.curves = nn.ModuleDict({k: mlp(3, 32, 32) for k in ('srf', 'psf', 'mtf')})
        self.spec = mlp(96, 64, 64)
        self.spatial = mlp(96, 64, 64)
        self.spec_relation = Attention(64, 4)
        self.spatial_relation = Attention(64, 4)
        self.joint = mlp(128, 64, 64)
        self.scale = nn.Linear(64, 64)

    @staticmethod
    @lru_cache(maxsize=256)
    @torch.inference_mode(False)
    def metadata_tensors(name, attrs, device, dtype):
        flags = []
        for attr in attrs:
            summary = attr.summary
            if name in ('gsd', 'bandwidth'):
                summary = tuple(log(value) for value in summary)
            flags.append(summary + (0.,) * (3 - len(summary)) +
                         tuple(float(attr.status == s) for s in Descriptor.states) +
                         (float(bool(attr.samples)), float(bool(attr.summary))))
        flags = torch.tensor(flags, device=device, dtype=dtype)
        paths = [(i, p) for i, a in enumerate(attrs) for p in a.samples]
        if not paths:
            return flags, None, None
        ids, points = zip(*paths)
        return flags, torch.tensor(points, device=device, dtype=dtype), torch.tensor(ids, device=device)

    def field_features(self, specs):
        like = self.fields[0][0].weight
        outputs = []
        for name, project in zip(self.names, self.fields):
            attrs = tuple(getattr(physics, name) for physics in specs)
            flags, points, ids = self.metadata_tensors(name, attrs, like.device, like.dtype)
            features = project(flags)
            if points is not None:
                values = self.curves[name](points[:, :3])
                weights = points[:, 3:]
                total = features.new_zeros(features.shape).index_add_(0, ids, values * weights)
                mass = weights.new_zeros((len(attrs), 1)).index_add_(0, ids, weights)
                features = features + total / mass.clamp_min(1e-12)
            outputs.append(features)
        return outputs

    def encode(self, specs, features=None):
        outputs = self.field_features(specs) if features is None else features
        return self.spec(torch.cat(outputs[:3], -1)), self.spatial(torch.cat(outputs[3:], -1))

    @staticmethod
    @lru_cache(maxsize=2048)
    def spatial_groups(specs):
        groups = {}
        route, indices = [], []
        for index, physics in enumerate(specs):
            key = tuple((a.status,a.unit,a.summary,a.samples) for a in (physics.gsd,physics.psf,physics.mtf))
            if key not in groups:
                groups[key] = len(indices)
                indices.append(index)
            route.append(groups[key])
        return indices, route

    def related_bands(self, specs, encoded=None):
        spec, spatial = self.encode(specs) if encoded is None else encoded
        indices, route = self.spatial_groups(tuple(specs))
        group = spatial[indices]
        group = group + self.spatial_relation(group[None])[0]
        spatial = group[route]
        spec = spec + self.spec_relation(spec[None])[0]
        joint = self.joint(torch.cat((spec, spatial), -1))
        return spec, spatial, joint, self.scale(group.mean(0))

    def forward(self, specs, encoded=None):
        spec, spatial, joint, scale = self.related_bands(specs, encoded)
        return spec, spatial, joint.mean(0), scale

    def targets(self, requests, mode):
        specs = [select_physics(r, mode) for r in requests]
        spec, spatial = self.encode(specs)
        return self.joint(torch.cat((spec, spatial), -1))


def select_physics(item, mode):
    if mode == 'missing':
        return Physics()
    if mode == 'shuffled':
        if item.wrong_physics is None:
            raise ValueError('Wrong-physics ablation requires a different catalog band')
        return item.wrong_physics
    return item.physics


@lru_cache(maxsize=64)
@torch.inference_mode(False)
def window_offsets(wh, ww, spacing, device):
    rows, cols = torch.meshgrid(torch.arange(wh, device=device), torch.arange(ww, device=device), indexing='ij')
    dx, dy = spacing
    x = (cols.flatten()[:, None] - cols.flatten()) * dx
    y = (rows.flatten()[:, None] - rows.flatten()) * dy
    return torch.stack((x.sign() * torch.log1p(x.abs() / 10.),
                        y.sign() * torch.log1p(y.abs() / 10.),
                        torch.log1p((x.abs() + y.abs()) / 10.)), -1)


class GroupBlock(nn.Module):
    def __init__(self, width, heads, shifted):
        super().__init__()
        self.slot = Attention(width, heads)
        self.window = Attention(width, heads)
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(3))
        self.ffn = mlp(width, 4 * width, width)
        self.slot_q = nn.Linear(64, heads)
        self.slot_k = nn.Linear(64, heads)
        self.slot_condition = nn.Linear(64, heads)
        self.scale_condition = nn.Linear(64, heads * 3)
        self.shifted = shifted

    def forward(self, x, valid, roles, joint, scale, spacing):
        h, w, slots, width = x.shape
        slot_bias = self.slot_q(roles).T[:, :, None] * self.slot_k(roles).T[:, None, :]
        slot_bias = slot_bias * torch.tanh(self.slot_condition(joint))[:, None, None]
        n = self.norms[0](x).reshape(h * w, slots, width)
        x = x + self.slot(n, bias=slot_bias[None]).reshape_as(x)
        n = self.norms[1](x).permute(2, 3, 0, 1)
        wh, ww = min(8, h), min(8, w)
        sy = wh // 2 if self.shifted and h > wh else 0
        sx = ww // 2 if self.shifted and w > ww else 0
        padding = (sx, (-(w + sx)) % ww, sy, (-(h + sy)) % wh)
        n = F.pad(n, padding)
        hp, wp = n.shape[-2:]
        nh, nw = hp // wh, wp // ww
        windows = n.reshape(slots, width, nh, wh, nw, ww).permute(2, 4, 0, 3, 5, 1)
        windows = windows.reshape(nh * nw * slots, wh * ww, width)
        window_valid = F.pad(valid, padding).reshape(nh, wh, nw, ww).permute(0, 2, 1, 3)
        window_valid = window_valid.reshape(nh * nw, wh * ww).repeat_interleave(slots, dim=0)
        direction, distance = self.scale_condition(scale).reshape(-1, 3).split((2, 1), dim=-1)
        coefficients = torch.cat((direction.tanh(), -F.softplus(distance)), dim=-1)
        bias = (coefficients[:,None,None] * window_offsets(wh, ww, spacing, x.device).to(x)).sum(-1)
        n = self.window(windows, valid=window_valid, bias=bias[None])
        n = n.reshape(nh, nw, slots, wh, ww, width).permute(0, 3, 1, 4, 2, 5)
        x = x + n.reshape(hp, wp, slots, width)[sy:sy + h, sx:sx + w]
        return (x + self.ffn(self.norms[2](x))).masked_fill(~valid[..., None, None], 0.)


    def forward_group(self, x, valid, roles, joint, scale, spacing):
        batch, h, w, slots, width = x.shape
        heads = self.slot.heads
        slot_bias = self.slot_q(roles).T[:, :, None] * self.slot_k(roles).T[:, None, :]
        slot_bias = slot_bias[None] * torch.tanh(self.slot_condition(joint))[:, :, None, None]
        norm = self.norms[0](x).reshape(batch * h * w, slots, width)
        bias = slot_bias[:, None].expand(-1, h*w, -1, -1, -1).reshape(-1, heads, slots, slots)
        x = x + self.slot(norm, bias=bias).reshape_as(x)

        wh, ww = min(8, h), min(8, w)
        sy = wh // 2 if self.shifted and h > wh else 0
        sx = ww // 2 if self.shifted and w > ww else 0
        padding = (sx, (-(w + sx)) % ww, sy, (-(h + sy)) % wh)
        norm = F.pad(self.norms[1](x).permute(0, 3, 4, 1, 2), padding)
        hp, wp = norm.shape[-2:]
        nh, nw = hp // wh, wp // ww
        windows = norm.reshape(batch, slots, width, nh, wh, nw, ww).permute(0, 3, 5, 1, 4, 6, 2)
        windows = windows.reshape(-1, wh * ww, width)
        supported = F.pad(valid, padding).reshape(batch, nh, wh, nw, ww).permute(0, 1, 3, 2, 4)
        supported = supported.reshape(-1, wh*ww).repeat_interleave(slots, dim=0)
        direction, distance = self.scale_condition(scale).reshape(batch, heads, 3).split((2, 1), dim=-1)
        coefficients = torch.cat((direction.tanh(), -F.softplus(distance)), dim=-1)
        bias = (coefficients[:, :, None, None] * window_offsets(wh, ww, spacing, x.device)).sum(-1)
        bias = bias[:, None].expand(-1, nh*nw*slots, -1, -1, -1).reshape(-1, heads, wh*ww, wh*ww)
        norm = self.window(windows, valid=supported, bias=bias)
        norm = norm.reshape(batch, nh, nw, slots, wh, ww, width).permute(0, 1, 4, 2, 5, 3, 6)
        x = x + norm.reshape(batch, hp, wp, slots, width)[:, sy:sy+h, sx:sx+w]
        return (x + self.ffn(self.norms[2](x))).masked_fill(~valid[..., None, None], 0.)


def merge(x, projection):
    h, w, slots, width = x.shape
    padded = F.pad(x, (0, 0, 0, 0, 0, w % 2, 0, h % 2))
    neighbors = padded.reshape((h + 1) // 2, 2, (w + 1) // 2, 2, slots, width)
    return projection(neighbors.permute(0, 2, 4, 1, 3, 5).flatten(3))


class Encoder(nn.Module):
    widths = (64, 128, 256)

    def __init__(self, config, descriptor=None):
        super().__init__()
        self.config = config
        self.descriptor = descriptor if descriptor is not None else Descriptor()
        self.stems = nn.ModuleList(nn.Sequential(nn.Conv2d(2, 32, 3, padding=1), nn.GELU()) for _ in range(2))
        self.modulation = nn.ModuleList(nn.Linear(64, 32) for _ in range(2))
        self.stem_gain = nn.Parameter(torch.full((2, 32), .001))
        self.spec_projection = nn.Linear(32, 64)
        self.space_projection = nn.Linear(32, 64)
        self.space_score = nn.Linear(32, 1)
        self.space_physics = nn.Linear(64, 1)
        self.band_relation = Attention(64, 4) if config.spectral == 'band_self_then_latent' else None
        self.band_bias_q = nn.Linear(64, 4)
        self.band_bias_k = nn.Linear(64, 4)
        self.query_relation = Attention(64, 4)
        self.query_bias = nn.Linear(64, 4)
        self.slots = nn.Parameter(torch.randn(config.slots + 1, 64) * .02)
        self.empty = nn.Parameter(torch.randn(config.slots + 1, 64) * .02)
        self.empty_condition = nn.Parameter(torch.zeros(2, 64))
        self.fusion_ffn = nn.Sequential(nn.LayerNorm(64), mlp(64, 128, 64))
        self.steps = nn.ModuleList(nn.ModuleList(GroupBlock(c, heads, i % 2 == 1) for i in range(depth))
                                   for c, heads, depth in zip(self.widths, (4, 4, 8), (2, 2, 4)))
        self.merges = nn.ModuleList(nn.Sequential(nn.LayerNorm(c * 4), nn.Linear(c * 4, c * 2))
                                    for c in self.widths[:-1])

    def stem_features(self, bands, work, spec, spatial):
        grouped = defaultdict(list)
        for i, band in enumerate(bands):
            grouped[band.grid].append(i)
        output = [[None] * len(bands) for _ in range(2)]
        support = [None] * len(bands)
        for grid, ids in grouped.items():
            native = torch.stack([torch.stack((bands[i].values, bands[i].observed)) for i in ids])
            visible = native[:, 1].bool()
            features = []
            for index, condition in enumerate((spec, spatial)):
                gain = torch.tanh(self.modulation[index](condition[ids])) * self.stem_gain[index]
                features.append(self.stems[index](native) * (1 + gain[..., None, None]))
            mapping = footprint_map(grid, work.shape, work.origin, work.spacing, native.device)
            values, weights = mapping.aggregate(torch.cat(features, 1).flatten(2).transpose(1, 2), visible)
            spectral, spatial_values = values.chunk(2, -1)
            for local, original in enumerate(ids):
                output[0][original], output[1][original] = spectral[local], spatial_values[local]
                support[original] = weights[local]
        return torch.stack(output[0], 1), torch.stack(output[1], 1), torch.stack(support, 1)

    def fuse_spectral(self, x, valid, bias, band_bias):
        slots = self.slots[1:].expand(x.shape[0], -1, -1)
        if self.band_relation is not None:
            x = x + self.band_relation(x, valid=valid, bias=band_bias)
        slots = slots + self.query_relation(slots, x, valid, bias)
        return slots + self.fusion_ffn(slots)

    def front(self, visible_observation, *, dense_spectral=False, encoded_physics=None, phase=nullcontext):
        bands, work = visible_observation.bands, visible_observation.work
        h, w = work.shape
        if bands:
            with phase('frontend'):
                spec, spatial, joint, scale = self.descriptor(
                    [select_physics(b, self.config.descriptor) for b in bands], encoded_physics)
                spectral, spatial_values, support = self.stem_features(bands, work, spec, spatial)
            with phase('fusion'):
                valid = support > 0
                occupied = valid.any(-1)
                active = None if dense_spectral else occupied.nonzero().flatten()
                if active is not None and active.numel() == occupied.numel():
                    active = None
                if active is not None:
                    spectral, valid = spectral[active], valid[active]
                spectral = self.spec_projection(spectral)
                chunks = zip(spectral.split(self.config.position_chunk), valid.split(self.config.position_chunk))
                # Recompute band attention by chunk to bound retained B² scores for hyperspectral inputs.
                pool = self.empty[1:].expand(h * w, -1, -1)
                if spectral.shape[0]:
                    query_bias = self.query_bias(spec).T[None, :, None, :]
                    band_bias = None
                    if self.band_relation is not None:
                        q, k = self.band_bias_q(spec).T, self.band_bias_k(spec).T
                        band_bias = (q[:, :, None] * k[:, None, :])[None]
                    if self.training and torch.is_grad_enabled() and len(bands) > 32:
                        compact = torch.cat([checkpoint(self.fuse_spectral, x, mask, query_bias, band_bias, use_reentrant=False)
                                             for x, mask in chunks])
                    else:
                        compact = torch.cat([self.fuse_spectral(x, mask, query_bias, band_bias) for x, mask in chunks])
                    pool = compact if active is None else pool.index_copy(0, active, compact)
                logits = self.space_score(spatial_values).squeeze(-1) + self.space_physics(spatial).T
                logits = logits + support.clamp_min(1e-12).log()
                logits = logits.masked_fill(support <= 0, -torch.inf).masked_fill(~occupied[:, None], 0.)
                summary = (torch.softmax(logits, 1)[..., None] * spatial_values).sum(1)
                x = torch.cat((self.space_projection(summary)[:, None, :], pool), 1)
                x = torch.where(occupied[:, None, None], x, self.empty)
                support = support.amax(1).reshape(h, w)
        else:
            joint, scale = self.empty_condition.unbind()
            x = self.empty.expand(h * w, -1, -1)
            support = x.new_zeros((h, w))
        return x.reshape(h, w, *self.empty.shape), work, support, joint, scale

    def forward(self, visible_observation, *, dense_spectral=False, encoded_physics=None, phase=nullcontext):
        x, work, support, joint, scale = self.front(
            visible_observation, dense_spectral=dense_spectral, encoded_physics=encoded_physics, phase=phase)
        with phase('backbone'):
            x = x.masked_fill(~work.valid[..., None, None], 0.)
            stages = []
            for index, blocks in enumerate(self.steps):
                for block in blocks:
                    x = block(x, work.valid, self.slots, joint, scale, work.spacing)
                stages.append(Stage(x, work, support))
                if index < len(self.merges):
                    x = merge(x, self.merges[index])
                    h, w = work.shape
                    support = F.pad(support, (0, w % 2, 0, h % 2))
                    support = support.reshape((h + 1) // 2, 2, (w + 1) // 2, 2).amax((1, 3))
                    work = work.merge()
                    x = x.masked_fill(~work.valid[..., None, None], 0.)
        return EncoderPyramid(tuple(stages))


    def forward_group(self, observations):
        if len(observations) == 1:
            return (self(observations[0]),)
        fronts = [self.front(obs) for obs in observations]
        features, grids, support, joint, scale = zip(*fronts, strict=True)
        x, joint, scale = map(torch.stack, (features, joint, scale))
        stages = [[] for _ in observations]
        for index, blocks in enumerate(self.steps):
            valid = torch.stack([grid.valid for grid in grids])
            x = x.masked_fill(~valid[..., None, None], 0.)
            for block in blocks:
                x = block.forward_group(x, valid, self.slots, joint, scale, grids[0].spacing)
            for row, values, grid, mass in zip(stages, x.unbind(), grids, support, strict=True):
                row.append(Stage(values, grid, mass))
            if index < len(self.merges):
                b, h, w, slots, width = x.shape
                hh, ww = (h + 1) // 2, (w + 1) // 2
                neighbors = F.pad(x, (0, 0, 0, 0, 0, w % 2, 0, h % 2))
                neighbors = neighbors.reshape(b, hh, 2, ww, 2, slots, width)
                x = self.merges[index](neighbors.permute(0, 1, 3, 5, 2, 4, 6).flatten(4))
                grids = [grid.merge() for grid in grids]
                support = [F.pad(mass, (0, w%2, 0, h%2)).reshape(hh, 2, ww, 2).amax((1, 3))
                           for mass in support]
        return tuple(EncoderPyramid(tuple(row)) for row in stages)


def align_stage(field, grid, fine):
    if grid.shape == fine.shape and grid.spacing == fine.spacing:
        return field
    h, w = fine.shape
    hh, ww = grid.shape
    x = (torch.arange(w, device=field.device, dtype=field.dtype) + .5) * (2 * fine.spacing[0] / (ww * grid.spacing[0])) - 1
    y = (torch.arange(h, device=field.device, dtype=field.dtype) + .5) * (2 * fine.spacing[1] / (hh * grid.spacing[1])) - 1
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    locations = torch.stack((xx, yy), -1)[None]
    valid = grid.valid[None, None].to(field)
    values = field.flatten(2).permute(2, 0, 1)[None]
    mass = F.grid_sample(valid, locations, padding_mode='border', align_corners=False)
    values = F.grid_sample(values * valid, locations, padding_mode='border', align_corners=False)
    return (values / mass.clamp_min(1e-12))[0].permute(1, 2, 0).reshape(h, w, *field.shape[-2:])


class Decoder(nn.Module):
    def __init__(self, config, descriptor=None):
        super().__init__()
        self.config = config
        self.descriptor = descriptor if descriptor is not None else Descriptor()
        self.projection = nn.ModuleList(nn.Linear(c, 64) for c in Encoder.widths)
        self.weight = nn.Parameter(torch.zeros(3))
        self.read = Attention(64, 4)
        self.pixel = mlp(132, 64, 1)

    def query(self, q, field, cells):
        return self.read(q, field[cells])[:, 0]

    def read_pixels(self, features, incidence, weight, desc, coordinates, output=None):
        blended = (features[incidence] * weight[..., None]).sum(1)
        inputs = torch.cat((blended, desc.expand(len(blended), -1), coordinates), -1)
        if output is None:
            return self.pixel(inputs).flatten()
        return output(self.pixel[1](self.pixel[0](inputs))).flatten()

    def forward(self, pyramid, target_requests, *, output=None):
        stages = pyramid.stages if self.config.readout == 'all' else pyramid.stages[:1]
        fine = stages[0].grid
        weight = self.weight[:len(stages)].softmax(0)
        field = sum(weight[i] * align_stage(self.projection[i](s.values), s.grid, fine)
                    for i, s in enumerate(stages))
        field = field.flatten(0, 1)
        condition = self.descriptor.targets(target_requests, self.config.target_descriptor)
        recompute = self.training and torch.is_grad_enabled() and sum(r.cells.numel() for r in target_requests) > 262144
        results = []
        for request, desc in zip(target_requests, condition, strict=True):
            dx, dy = fine.spacing
            gx, gy = request.grid.spacing
            _, _, left, _, _, top = request.grid.affine
            pixel = request.pixels[request.output_index]
            left = (left - fine.origin[0]) / dx + (pixel % request.grid.shape[1]) * (gx / dx)
            top = (top - fine.origin[1]) / dy - (pixel // request.grid.shape[1]) * (gy / dy)
            h, w = fine.shape
            col = (request.cells % w).to(field)
            row = (request.cells // w).to(field)
            x = (torch.maximum(left, col) + torch.minimum(left + gx / dx, col + 1)) * .5
            y = (torch.maximum(top - gy / dy, row) + torch.minimum(top, row + 1)) * .5
            neighbors, weight = bilinear_neighbors(x, y, fine)
            cells, incidence = neighbors.unique(sorted=True, return_inverse=True)
            queries = desc.expand(cells.numel(), 1, -1)
            features = torch.cat([checkpoint(self.query, q, field, c, use_reentrant=False)
                                  if recompute else self.query(q, field, c) for q,c in
                                  zip(queries.split(self.config.position_chunk), cells.split(self.config.position_chunk))])
            coordinates = torch.stack((x / w, y / h, torch.full_like(x, gx / dx),
                                       torch.full_like(y, gy / dy)), -1)
            count = self.config.target_chunk
            parts = []
            for edges, blend, xy in zip(incidence.split(count), weight.split(count), coordinates.split(count)):
                args = (features, edges, blend, desc, xy, output)
                parts.append(checkpoint(self.read_pixels, *args, use_reentrant=False) if recompute
                             else self.read_pixels(*args))
            values = features.new_zeros(request.pixels.numel()).index_add_(
                0, request.output_index, torch.cat(parts) * request.area)
            results.append(values)
        return tuple(results)


def bilinear_neighbors(x, y, grid):
    h, w = grid.shape
    x, y = (x - .5).clamp(0., w - 1), (y - .5).clamp(0., h - 1)
    left, bottom = x.floor().long(), y.floor().long()
    right, top = (left + 1).clamp(max=w - 1), (bottom + 1).clamp(max=h - 1)
    u, v = x - left, y - bottom
    cells = torch.stack((bottom*w+left, bottom*w+right, top*w+left, top*w+right), -1)
    weights = torch.stack(((1-u)*(1-v), u*(1-v), (1-u)*v, u*v), -1)
    weights = weights * grid.valid.flatten()[cells]
    return cells, weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)


class Pretraining(nn.Module):
    def __init__(self, config):
        super().__init__()
        descriptor = Descriptor()
        self.encoder = Encoder(config, descriptor)
        self.decoder = Decoder(config, descriptor)
        self.curve_heads = nn.ModuleDict({k: mlp(66, 32, 1) for k in ('srf', 'psf', 'mtf')})

    def forward(self, view):
        return self.decoder(self.encoder(view.visible), view.requests)

    def loss(self, view, phase=nullcontext, band_weights=None):
        active_curves = view.curve_targets and self.encoder.config.curve_loss_weight != 0
        encoded = None
        if active_curves:
            with phase('frontend'):
                encoded = self.encoder.descriptor.encode([b.physics for b in view.visible.bands])
        pyramid = self.encoder(view.visible, encoded_physics=encoded, phase=phase)
        with phase('decoder'):
            prediction = self.decoder(pyramid, view.requests)
            loss = objective(prediction, view.truth) if band_weights is None else sum(
                weight * F.huber_loss(p, t, delta=1.)
                for weight, p, t in zip(band_weights, prediction, view.truth, strict=True))
        if not active_curves:
            return loss
        return loss + self.curves(view, encoded)

    def curves(self, view, encoded=None):
        if not view.curve_targets or not self.encoder.config.curve_loss_weight:
            return None
        spec, spatial = encoded if encoded is not None else self.encoder.descriptor.encode(
            [b.physics for b in view.visible.bands])
        losses = []
        for name, index, points in view.curve_targets:
            points = points.to(spec.device)
            xy, response, weight = points[:, :2], points[:, 2], points[:, 3]
            context = (spec if name == 'srf' else spatial)[index].expand(len(points), -1)
            predicted = self.curve_heads[name](torch.cat((context, xy), -1)).flatten()
            losses.append(((predicted-response).square() * weight).sum() / weight.sum())
        return self.encoder.config.curve_loss_weight * torch.stack(losses).mean()


def objective(predictions, target_truth, task_metadata=None):
    losses = [F.huber_loss(p, t, delta=1.) for p, t in zip(predictions, target_truth, strict=True)]
    return torch.stack(losses).mean()

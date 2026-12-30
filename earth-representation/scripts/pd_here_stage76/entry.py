"""Source E64 and one visible-only scene summary per image."""

from functools import lru_cache

import torch
import torch.nn.functional as F
from eo_unified_prediction_v1.physics import _extract_e_data
from pd_here_stage73d.entry import continuous_quadrature
from pd_here_stage73e.descriptor import Axis, entry_metadata
from pd_here_stage73e.entry import planes
from torch import nn


@lru_cache(2048)
def nodes(band):
    _, phi, w, _, _ = _extract_e_data(band)
    return torch.from_numpy(phi), torch.from_numpy(w)


def learned(axis, layouts, m):
    # Evaluate unique band nodes once per batch. Only the 18 whitelisted fields modulate E.
    bands = [b for row in layouts for b in row]
    ids = dict.fromkeys(bands)
    mapping = {b: i for i, b in enumerate(ids)}
    index = torch.tensor([mapping[b] for b in bands]).to(m.device, non_blocking=True)
    first = torch.tensor([bands.index(b) for b in ids]).to(m.device, non_blocking=True)
    phi, w = zip(*(nodes(b) for b in ids))

    def pad(values):
        return nn.utils.rnn.pad_sequence(values, batch_first=True).to(
            m.device, non_blocking=True
        )

    values = axis(pad(phi), m.flatten(0, 1)[first, None])
    return (values * pad(w)[..., None]).sum(1)[index].view(*m.shape[:2], 32)


class Scene(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer(
            "halves",
            torch.tensor(
                [[2, 2, 2, 1, 0, 0, 0], [0, 0, 0, 1, 2, 2, 2]], dtype=torch.float32
            )
            / 7,
        )
        self.cnn = nn.Sequential(
            *(
                nn.Sequential(
                    nn.Conv2d(a, b, 3, 2, 1, bias=False), nn.GroupNorm(4, b), nn.GELU()
                )
                for a, b in ((4, 16), (16, 32), (32, 64))
            )
        )

    def forward(self, x, q, density):
        # Density compensation prevents exact duplicate bands from moving the scene code.
        w = q * density[..., None]
        den = w.sum(2)
        valid = den > 0
        w = w / den.clamp_min(1e-12)[:, :, None]
        mean = (w * x).sum(2)
        std = (w * (x - mean[:, :, None]).square()).sum(2).sqrt()
        lo = x.masked_fill(~q, torch.inf).amin(2)
        hi = x.masked_fill(~q, -torch.inf).amax(2)
        maps = torch.stack((mean, std, lo, hi, valid.float()), 1).masked_fill(
            ~valid[:, None], 0
        )
        maps = (
            maps.view(len(x), 5, 56, 56, 4, 4)
            .transpose(3, 4)
            .reshape(len(x), 5, 224, 224)
        )
        # 224/64 = 3.5. Exact separable area average for uniform pixels.
        maps = maps.view(len(x), 5, 32, 7, 32, 7)
        halves = self.halves
        with torch.autocast("cuda", enabled=False):
            pooled = torch.einsum("ncixjy,ax,by->nciajb", maps, halves, halves).reshape(
                len(x), 5, 64, 64
            )
        coverage = pooled[:, 4:]
        h = self.cnn(pooled[:, :4] / coverage.clamp_min(1e-6))
        weight = F.avg_pool2d(coverage, 8)
        return (h * weight).sum((2, 3)) / weight.sum((2, 3)).clamp_min(1e-6)


class Entry(nn.Module):
    def __init__(self, s=0.1):
        super().__init__()
        self.register_buffer("s", torch.tensor(float(s)))
        self.descriptor = Axis(18)
        self.generate = nn.Sequential(
            nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 31)
        )
        self.U = nn.Parameter(torch.empty(32, 128, 2, 4, 4))
        nn.init.normal_(self.U, std=0.008)

        self.scene = Scene()
        self.delta = nn.Linear(128, 31)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)
        with torch.no_grad():
            self.generate[0].weight[:, 64:].zero_()
        self.register_buffer("scale", torch.tensor(16.0))
        self.register_buffer("floor", torch.tensor(0.1))
        self.register_buffer("origin", torch.tensor(0.65))
        self.bias = nn.Parameter(torch.zeros(128))
        self.norm = nn.LayerNorm(128)

    @torch.no_grad()
    def init_swin(self, state):
        w = state["patch_embed.proj.weight"]
        r, g, b = w.unbind(1)
        self.U[0].copy_(w.sum(1)[:, None])
        self.U[1].copy_(((r - g) / 2**0.5)[:, None])
        self.U[2].copy_(((r + g - 2 * b) / 6**0.5)[:, None])
        self.U[:3].mul_(3.0)
        self.bias.copy_(state["patch_embed.proj.bias"])
        self.norm.load_state_dict(
            {k: state["patch_embed.norm." + k] for k in ("weight", "bias")}
        )

    @torch.no_grad()
    def initialize_residual(self):
        # Device-specific independent streams leave training RNG untouched.
        gen = torch.Generator(device=self.U.device)
        self.U[3:].normal_(std=0.03, generator=gen.manual_seed(73))
        self.delta.weight.normal_(std=0.01, generator=gen.manual_seed(73))
        self.delta.weight[:, :64].zero_()

    def features(self, x, q, layouts):
        fixed, m, known, same, dn = entry_metadata(layouts, x.device)
        legal = q.any(-1)
        ok = legal.any(-1)
        with torch.autocast("cuda", enabled=False):
            # Pack the legal pattern before deduplication to avoid a row sort.
            n, _, b = legal.shape
            if b <= 32:
                bits = 1 << torch.arange(b, device=x.device)
                keys = (legal.long() * bits).sum(-1) + (
                    torch.arange(n, device=x.device)[:, None] << b
                )
                unique, inv = keys.unique(return_inverse=True)
                ids = unique >> b
                valid = (unique[:, None, None] & bits) != 0
                density = continuous_quadrature(
                    fixed[ids], known[ids], same[ids], valid
                )[:, 0][inv]
            else:
                density = continuous_quadrature(fixed, known, same, legal)

            r, a = planes(x, q, m, dn, self.s)
            a = torch.where(
                m[:, None, :, 5, None].bool(), x.masked_fill(~q, 0).asinh(), a
            )
            context = self.scene(r + a, q, density)
            e = learned(self.descriptor, layouts, m)
            features = torch.cat(
                [fixed, e, context[:, None].expand(-1, x.size(2), -1)], -1
            )
            # Broad smooth log-spectral opponent modes, integrated by the same SRF quadrature.
            # The two colour kernels are independent of the common brightness kernel.
            # Recover the low-frequency log-wavelength coordinate of the SRF.
            u = torch.atan2(fixed[..., 15], fixed[..., 31]) * (40 / (2 * torch.pi))

            def response(center):
                return torch.exp(-0.5 * ((u - center) / 0.17).square())

            nir, swir, vis = response(-0.15), response(0.76), response(-0.56)
            opponent = torch.stack((nir - swir, (nir + swir - 2 * vis) / 3**0.5), -1)
            coef = self.generate(features)
            # The scene-level common increment uses visible bands only.
            prior = density.sum(1)
            prior = prior / prior.sum(1, True).clamp_min(1e-12)
            delta = self.delta((features * prior[..., None]).sum(1))

            def center(values, valid):
                weight = density[..., None] * valid
                weight = weight / weight.sum(2, True).clamp_min(1e-12)
                mu = (weight * values).sum(2, True)
                return mu.squeeze(2), weight * (values - mu)

            mr, dr = center(r, q & dn[:, None, :, None])
            ma, da = center(a, q & ~dn[:, None, :, None])
            ma = ma - self.origin * (
                q & ~dn[:, None, :, None] & m[:, None, :, 4, None].bool()
            ).any(2)
            mu = torch.cat([mr, ma], -1)
        basis = self.U[1:].flatten(1)
        common = self.U[0].flatten(1)[None] + (delta @ basis).view(-1, 128, 32)
        base = torch.bmm(mu, common.transpose(1, 2))
        diff = 0
        for j in range(0, x.size(2), 32):
            sl = slice(j, j + 32)
            kernel = (coef[:, sl] @ basis).unflatten(-1, (128, 32)).transpose(-1, -2)
            vals = torch.cat([dr[:, :, sl], da[:, :, sl]], -1)
            diff = diff + torch.bmm(vals.flatten(2), kernel.flatten(1, 2))
        # Smooth signal-dependent strength, identical for every wavelength within a pixel.
        # The common kernel and original learned residual are unchanged at low signal.
        # Saturating strength follows the calibrated signal on the same support.
        power = ma.square() + self.floor
        signal = power / (1 + power)
        contrast = (da * signal[:, :, None]).transpose(2, 3) @ opponent[:, None]
        color = contrast.transpose(2, 3).flatten(2) @ self.U[1:3, :, 1].permute(
            0, 2, 3, 1
        ).reshape(32, 128)
        diff = diff + self.scale * color
        if getattr(self, "measure", False):
            self.energy = torch.stack(
                [v.float().square().mean().sqrt() for v in (base, diff)]
            )
        return base.float() + diff.float(), ok

    def forward(self, x, q, layouts, prepared=None):
        # Canonical single-scene inference order. Collapse only exact duplicates;
        # identical response functions with different samples retain their weights.
        if not self.training and len(layouts) == 1:
            row = layouts[0]
            ids = []
            for j in sorted(range(len(row)), key=lambda j: repr(row[j])):
                if (
                    ids
                    and row[j] == row[ids[-1]]
                    and torch.equal(q[:, :, j], q[:, :, ids[-1]])
                    and torch.equal(
                        x[:, :, j].masked_fill(~q[:, :, j], 0),
                        x[:, :, ids[-1]].masked_fill(~q[:, :, ids[-1]], 0),
                    )
                ):
                    continue
                ids.append(j)
            x, q, layouts = x[:, :, ids], q[:, :, ids], [tuple(row[j] for j in ids)]
        z, ok = self.features(x, q, layouts)
        with torch.autocast("cuda", enabled=False):
            return self.norm(z + self.bias), ok

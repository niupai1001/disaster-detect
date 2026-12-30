import math
from functools import lru_cache

import numpy as np
import torch
from pd_here_stage72.batch import _wavelength_um
from pd_here_vnext.measurement import phys
from torch import nn
from torch.utils.checkpoint import checkpoint


def spectral(p, freq):
    if not p.center.summary and not p.srf.samples:
        return [0.0] * 12
    units = {"nm": 0.001, "um": 1.0, "µm": 1.0, "μm": 1.0, "m": 1e6, "cm": 1e4}
    if p.srf.samples:
        a = np.asarray(p.srf.samples, dtype=float)
        wavelengths = a[:, 0] * units[p.srf.unit]
        mass = a[:, 2].clip(0) * a[:, 3].clip(0)
    else:
        center = p.center.summary[0] * units[p.center.unit]
        width = (
            p.bandwidth.summary[0] * units[p.bandwidth.unit]
            if p.bandwidth.summary
            else 0.0
        )
        nodes, mass = np.polynomial.legendre.leggauss(32)
        wavelengths = center + nodes * width / 2
    ok = (mass > 0) & (wavelengths > 0) & np.isfinite(mass + wavelengths)
    if not ok.any():
        return [0.0] * 12
    weight = mass[ok] / mass[ok].sum()
    phase = (
        np.log(wavelengths[ok, None])  # 1 um is the geometric centre of [0.4, 2.5]
        / np.log(2.5 / 0.4)
        * 2
        * np.pi
        * np.asarray(freq)
    )
    return np.r_[weight @ np.sin(phase), weight @ np.cos(phase)].tolist()


@lru_cache(8192)
def physical(b):
    p = phys(b)
    unit = getattr(b, "quantity", "reflectance")
    pol = getattr(b, "rx_pol", None)
    kind = [float(unit == t) for t in ("reflectance", "dn", "lst", "gamma0")]
    if unit in ("lst", "gamma0"):
        code = (
            kind
            + [
                float(pol == "H"),
                float(pol == "V"),
                float(getattr(b, "tx_pol", None) == "V"),
            ]
            + [0.0] * 5
        )
    else:
        # Two slow modes plus four separated SRF modes. Conditioned on
        # training S2 response curves only, without a band-index lookup.
        code = spectral(p, (0.125, 0.25, math.sqrt(2), 4.0, 8 * math.sqrt(2), 16.0))
    return (
        code
        + kind
        + [
            float(bool(p.center.summary)),
            float(bool(p.bandwidth.summary)),
            float(bool(p.srf.samples)),
            float(pol is not None),
        ]
    )


@lru_cache(8192)
def smooth_condition(b):
    if getattr(b, "quantity", None) in ("gamma0", "lst"):
        return physical(b)[:12]
    # The local kernel varies smoothly with wavelength. The contrast basis
    # is separate, retaining fine SRF distinctions in the outer product.
    omega = 0.25 * 64 ** ((1 + 2 * np.arange(6)) / 11)
    return spectral(phys(b), omega * np.log(2.5 / 0.4) / (2 * np.pi))


@lru_cache(4096)
def _meta_row(row):
    return torch.tensor([physical(b) for b in row], dtype=torch.float32)


@lru_cache(4096)
def _smooth_row(row):
    return torch.tensor([smooth_condition(b) for b in row], dtype=torch.float32)


def metadata(layouts, device):
    return torch.stack([_meta_row(tuple(row)) for row in layouts]).to(
        device, non_blocking=True
    )


def smooth_metadata(layouts, device):
    return torch.stack([_smooth_row(tuple(row)) for row in layouts]).to(
        device, non_blocking=True
    )


def prepare_entry(layouts, x_cpu, q_cpu):
    """Precompute entry metadata, smooth basis, DN robust stats, and density weights on CPU (zero GPU sync)."""
    c = metadata(layouts, "cpu")
    smooth = smooth_metadata(layouts, "cpu")
    q_b = q_cpu.bool()
    active = q_b.any((1, 3))
    dn = c[..., 13].bool()
    n_b, b_max = dn.shape
    dn_med = torch.zeros((n_b, b_max), dtype=torch.float32)
    dn_mad = torch.ones((n_b, b_max), dtype=torch.float32)
    dn_ok = torch.ones((n_b, b_max), dtype=torch.bool)
    has_dn = bool(dn.any().item())
    if has_dn:
        xf = x_cpu.float().masked_fill(~q_b, 0.0).transpose(1, 2).flatten(2)
        vf = q_b.transpose(1, 2).flatten(2)
        for n_i, b_i in dn.nonzero(as_tuple=False).tolist():
            if not active[n_i, b_i]:
                dn_ok[n_i, b_i] = False
                continue
            vals = xf[n_i, b_i][vf[n_i, b_i]]
            if vals.numel() == 0:
                active[n_i, b_i] = False
                dn_ok[n_i, b_i] = False
                continue
            med = vals.median()
            mad = (vals - med).abs().median()
            dn_med[n_i, b_i] = med
            dn_mad[n_i, b_i] = mad
            if not (mad > 0):
                active[n_i, b_i] = False
                dn_ok[n_i, b_i] = False
    mass, groups = density(layouts, active, "cpu")
    return c, smooth, mass, groups, has_dn, dn_med, dn_mad, dn_ok


def normalize(x, q, c, s, sar_asinh=True, has_dn=None, dn_stats=None):
    # [N,L,B,16]. SAR inputs must have passed data.evidence exactly once.
    if not sar_asinh:
        raise ValueError("gamma0 requires evidence()")
    x = x.float().masked_fill(~q, 0)
    dn = c[..., 13].bool()
    use_dn = bool(dn.any().item()) if has_dn is None else bool(has_dn)
    phys_z = torch.where(
        c[:, None, :, 14, None].bool(),
        (x - 300) / 20,
        torch.where(c[:, None, :, 15, None].bool(), x, torch.asinh(x / s)),
    )
    if use_dn:
        if dn_stats is not None:
            med, mad, mad_ok = dn_stats
            rel = (
                (x - med[:, None, :, None])
                / (1.4826 * mad[:, None, :, None]).clamp_min(0.001)
            ).clamp(-8, 8)
            q = q & (~dn | mad_ok)[:, None, :, None]
        else:
            val = x.transpose(1, 2).flatten(2)
            valid = q.transpose(1, 2).flatten(2)
            samples = val.masked_fill(~valid, float("nan"))
            med = samples.nanmedian(-1, keepdim=True).values.nan_to_num()
            mad = (samples - med).abs().nanmedian(-1, keepdim=True).values.nan_to_num()
            rel = (
                ((val - med) / (1.4826 * mad).clamp_min(0.001))
                .clamp(-8, 8)
                .view_as(x.transpose(1, 2))
                .transpose(1, 2)
            )
            q = q & (~dn | (mad[..., 0] > 0))[:, None, :, None]
        z = torch.where(dn[:, None, :, None], rel, phys_z)
    else:
        z = phys_z
    return z.masked_fill(~q, 0), q


def density(layouts, active, device):
    # Unique response identities share one Voronoi mass in log wavelength.
    rows = []
    ids = []
    for bands, ok in zip(layouts, active.tolist()):
        keys = [physical_tuple(b) for b in bands]
        groups = {k: i for i, k in enumerate(dict.fromkeys(keys))}
        waves = sorted({k[0] for k, v in zip(keys, ok) if v and k[0] > 0})
        mass = {}
        for i, w in enumerate(waves):
            gaps = [
                abs(math.log(w / u)) for u in waves[max(i - 1, 0) : i + 2] if u != w
            ]
            mass[w] = min(0.16, max(0.015, sum(gaps) / len(gaps))) if gaps else 0.08
        rows.append([mass.get(k[0], 0.08) for k in keys])
        ids.append([groups[k] for k in keys])
    return torch.tensor(rows, device=device), torch.tensor(ids, device=device)


def physical_tuple(b):
    return (_wavelength_um(b), *physical(b))


def bound(z, g):
    return (
        z
        / z.square().mean(-1, True).clamp_min(1e-20).sqrt()
        * (0.8 + 0.4 * g.sigmoid())
    )


class Entry(nn.Module):
    def __init__(self, s=0.1, drop=0.1, chunk=12):
        super().__init__()
        self.register_buffer("s_refl", torch.tensor(float(s)))
        self.drop = drop
        self.drop_rng = torch.Generator(device="cpu").manual_seed(7373)
        self.chunk = chunk
        self.f = nn.Sequential(nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 8))
        self.g = nn.Sequential(nn.Linear(30, 32), nn.GELU())
        self.P = nn.Linear(32, 128)
        self.W = nn.Linear(8, 8, bias=False)
        self.correction = nn.Linear(32, 12)
        self.mix = nn.Linear(117, 128)
        self.gain = nn.Parameter(torch.zeros(()))

    def enable_fixed(self):
        # Fixed uniform measure over distinct training responses, zero physical origin.
        self.register_buffer("e0", self.gain.new_zeros(12))
        self.register_buffer("t0", self.gain.new_zeros(9))

    def block(self, x, q, c, p):
        f = self.f(torch.cat((x, q.float()), -1))
        ok = q.any(-1)
        pooled = (f * ok[..., None]).sum(1) / ok.sum(1).clamp_min(1)[..., None]
        cond = self.g(torch.cat((c[..., 34:], c[..., 12:22], pooled), -1))
        # Descriptor fallback uses contrast against the visible scene, not static bias.
        corr = (self.correction(cond) + (1 - c[..., 20:21]) * c[..., 22:34]).tanh()
        e = torch.where(c[..., 20:21].bool(), c[..., :12] + 0.05 * corr, corr)
        h = torch.einsum(
            "nlbi,nboi->nlbo", x, self.P(cond).unflatten(-1, (8, 16))
        ) + self.W(f)
        t = (
            torch.cat((x.sum(-1, True) / q.sum(-1, True).clamp_min(1), h), -1)
            * p[..., None]
        )
        return (
            p.sum(2, True),
            t.sum(2),
            p @ e,
            torch.einsum("nbe,nlbt->nlet", e, t),
            p.mean(1)[:, None] @ cond,
            e,
        )

    def features(self, x, q, layouts, prepared=None):
        if prepared is not None:
            c, smooth, mass, groups, has_dn, dn_med, dn_mad, dn_ok = prepared
            x, q = normalize(
                x,
                q.bool(),
                c,
                self.s_refl,
                has_dn=has_dn,
                dn_stats=(dn_med, dn_mad, dn_ok),
            )
            ok = q.any(-1)
        else:
            c = metadata(layouts, x.device)
            smooth = smooth_metadata(layouts, x.device)
            x, q = normalize(x, q.bool(), c, self.s_refl)
            ok = q.any(-1)
            mass, groups = density(layouts, ok.any(1).cpu(), x.device)
        ix = groups[:, None].expand_as(ok)
        repeats = (
            torch.zeros_like(ok, dtype=torch.float)
            .scatter_add_(2, ix, ok.float())
            .gather(2, ix)
        )
        if hasattr(self, "e0"):
            # Equal prior per unique SRF, fractional QA, no visible-neighbour dependence.
            p = q.float().mean(-1) / repeats.clamp_min(1)
        else:
            p = ok * mass[:, None] / repeats.clamp_min(1)
        # Separate spectral and quantity/polarization groups per distinct band.
        # Retain one valid unit group even in a 100% spectral dropout test.
        keep = torch.ones(len(x), x.size(2), 2, device=x.device)
        if self.training and self.drop:
            draw = torch.rand(keep.shape, generator=self.drop_rng).to(x.device)
            keep = (
                draw.gather(1, groups[..., None].expand_as(draw)) >= self.drop
            ).float()
            active = ok.any(1)
            first = active.long().argmax(1, keepdim=True)
            missing = ~(keep[..., 1].bool() & active).any(1, keepdim=True)
            keep[..., 1].masked_fill_(
                missing & (groups == groups.gather(1, first)), 1.0
            )
        # Standardized visible per-band moments provide O(1) evidence if SRF is absent.
        count = q.sum((1, 3)).clamp_min(1)
        mean = x.sum((1, 3)) / count
        std = (
            (x.square().sum((1, 3)) / count - mean.square()).clamp_min(0) + 1e-8
        ).sqrt()
        stats = torch.stack((mean, std), -1)
        weights = p.sum(1)
        weights = weights / weights.sum(1, True).clamp_min(1e-8)
        centered = stats - (weights[..., None] * stats).sum(1, True)
        normed = (
            centered
            / ((weights[..., None] * centered.square()).sum(1, True) + 1e-7).sqrt()
        )
        hint = torch.cat((normed, normed.flip(-1), -normed), -1).repeat(1, 1, 2)
        c = torch.cat(
            (
                c[..., :12] * keep[..., :1],
                c[..., 12:16] * keep[..., 1:],
                c[..., 16:19] * keep[..., :1],
                c[..., 19:] * keep[..., 1:],
                keep,
                hint,
                smooth * keep[..., :1],
            ),
            -1,
        )
        acc = None
        codes = []
        for start in range(0, x.size(2), self.chunk):
            j = slice(start, start + self.chunk)
            args = (x[:, :, j], q[:, :, j], c[:, j], p[:, :, j])
            out = (
                checkpoint(self.block, *args, use_reentrant=False)
                if torch.is_grad_enabled() and x.size(2) > self.chunk
                else self.block(*args)
            )
            codes.append(out[-1])
            acc = (
                out[:-1] if acc is None else tuple(a + b for a, b in zip(acc, out[:-1]))
            )
        den, t, e, et, scene = acc
        scene = scene[:, 0] / den.mean(1).clamp_min(1e-9)
        d = den.clamp_min(1e-9)
        if hasattr(self, "e0"):
            cov = (
                et
                - self.e0[:, None] * t[:, :, None, :]
                - (e - den * self.e0)[..., None] * self.t0
            ) / d[..., None]
        else:
            cov = et / d[..., None] - (e / d)[..., None] * (t / d)[:, :, None, :]
        return (
            torch.cat((t / d, cov.flatten(2)), -1),
            den[..., 0] > 0,
            scene,
            torch.cat(codes, 1),
        )

    def forward(self, x, q, layouts, prepared=None):
        z, ok, scene, _ = self.features(x, q, layouts, prepared=prepared)
        return bound(self.mix(z), self.gain), ok, scene

    @torch.no_grad()
    def ridge(self, batches, alpha=1e-4):
        gram = torch.zeros(118, 118, device=self.gain.device, dtype=torch.double)
        cross = gram.new_zeros(118, 128)
        for x, q, layouts, old in batches:
            f, ok, _, _ = self.features(x, q, layouts)
            a = nn.functional.pad(f[ok].double(), (0, 1), value=1)
            gram += a.T @ a
            cross += a.T @ old[ok].double()
        gram.diagonal()[:-1].add_(
            alpha * gram[-1, -1]
        )  # regularize mean squared error, independent of patch count
        sol = torch.linalg.solve(gram, cross)
        self.mix.weight.copy_(sol[:-1].T)
        self.mix.bias.copy_(sol[-1])

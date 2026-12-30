"""Physical response integration, compact image evidence and eight-slot readout."""

from dataclasses import dataclass
import numpy as np
from functools import lru_cache
import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class Band:
    physics: object
    quantity: str = "reflectance"
    tx_pol: str | None = None
    rx_pol: str | None = None


def phys(b):
    return getattr(b, "physics", b)


@lru_cache(4096)
def descriptor(b):
    p = phys(b)
    scale = {"nm": 0.001, "um": 1.0, "µm": 1.0, "μm": 1.0, "m": 1e6, "cm": 1e4}
    if not p.center.summary:
        return np.zeros(32)
    s = p.srf
    if s.samples:
        a = np.asarray(s.samples, dtype=float)
        wave = a[:, 0] * scale[s.unit]
        mass = a[:, 2].clip(0) * a[:, 3].clip(0)
    else:
        c = p.center.summary[0] * scale[p.center.unit]
        w = (
            p.bandwidth.summary[0] * scale[p.bandwidth.unit]
            if p.bandwidth.summary
            else 0.0
        )
        nodes, mass = np.polynomial.legendre.leggauss(32)
        wave = c + nodes * w / 2
    good = (wave > 0) & (mass > 0) & np.isfinite(wave + mass)
    t = np.log(wave[good])
    m = mass[good]
    if not len(m):
        raise ValueError("invalid response")
    m = m / m.sum()
    phase = t[:, None] * np.geomspace(0.25, 16.0, 12)
    q = getattr(b, "quantity", "reflectance")
    if q not in ("reflectance", "toa", "radiance", "gamma0", "lst"):
        raise ValueError(q)
    return np.r_[
        m @ np.sin(phase),
        m @ np.cos(phase),
        m @ t / 12,
        [float(q == k) for k in ("reflectance", "toa", "radiance", "gamma0", "lst")],
        float(getattr(b, "tx_pol", None) == "V"),
        float(getattr(b, "rx_pol", None) == "H"),
    ]


def table(layouts, dev):
    cache = {}

    def row(b):
        if id(b) not in cache:
            cache[id(b)] = descriptor(b)
        return cache[id(b)]

    return torch.tensor(
        np.array([[row(b) for b in l] for l in layouts]),
        device=dev,
        dtype=torch.float32,
    )


@lru_cache(4096)
def ordered(layout, device):
    z = table([layout], device)[0]
    order = torch.tensor(
        sorted(range(len(layout)), key=lambda j: tuple(descriptor(layout[j]))),
        device=device,
    )
    return z[order], order


class Evidence(nn.Module):
    """Stage 52 convolution tile with Stage 54 active-only scheduling."""

    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(2, 64, 7, 4, 3)
        self.c2 = nn.Conv2d(64, 128, 3, 2, 1)
        self.skip = nn.Conv2d(64, 128, 1, 2, bias=False)
        self.c3 = nn.Conv2d(128, 128, 3, 2, 1)
        self.se = nn.Sequential(nn.Linear(128, 32), nn.SiLU(), nn.Linear(32, 128))
        self.spatial = nn.Conv2d(128, 1, 1, bias=False)
        self.fc = nn.Linear(448, 128)
        self.last = nn.Linear(128, 128)

    @staticmethod
    def pool(x, support):
        # Unsupported sites were cleared immediately after each block.
        return x.sum((2, 3), dtype=torch.float32) / support.sum((2, 3)).clamp_min(1)

    def _tile_with_feat(self, v, m):
        x = torch.cat((v.masked_fill(~m, 0), m.to(v.dtype)), 1).contiguous(
            memory_format=torch.channels_last
        )
        m = F.max_pool2d(m.float(), 7, 4, 3)
        x = F.silu(self.c1(x)).masked_fill(m == 0, 0)
        p1 = self.pool(x, m)
        m = F.max_pool2d(m, 3, 2, 1)
        x = F.silu(self.c2(x) + self.skip(x)).masked_fill(m == 0, 0)
        p2 = self.pool(x, m)
        m = F.max_pool2d(m, 3, 2, 1)
        x = F.silu(self.c3(x) + F.avg_pool2d(x, 2, 2)).masked_fill(m == 0, 0)
        p3 = self.pool(x, m)
        gate = 2 * self.se(p3).sigmoid()
        x = x * gate[:, :, None, None]
        valid = m.flatten(2).bool()
        logits = self.spatial(x).flatten(2).float()
        attn = logits.masked_fill(~valid, torch.finfo(torch.float32).min).softmax(-1)
        attn = attn.masked_fill(~valid, 0.0)
        context = (attn * x.flatten(2).float()).sum(-1)
        with torch.autocast("cuda", enabled=False):
            feat = F.silu(self.fc(torch.cat((p1, p2, p3 * gate, context), -1).float()))
            feat = feat.masked_fill(~valid.any(-1), 0.0)
            return self.last(feat), feat

    def forward(self, x, q):
        n, l, b, _ = x.shape
        side = int(l**0.5)
        idx = q.any((1, 3)).flatten().nonzero().flatten()

        def restore(a, j):
            return (
                a[j // b, :, j % b]
                .reshape(-1, side, side, 4, 4)
                .transpose(2, 3)
                .reshape(-1, 1, 4 * side, 4 * side)
            )

        parts = [
            self._tile_with_feat(restore(x, j), restore(q, j))[0].float()
            for j in idx.split(getattr(self, "chunk", 64))
            if j.numel()
        ]
        out = x.new_zeros((n * b, 128), dtype=torch.float32)
        if parts:
            out = out.index_copy(0, idx, torch.cat(parts))
        else:
            out = out + sum(w.flatten()[0] * 0 for w in self.parameters())
        return out.view(n, b, 128)


def _chunk_cholesky_solve(mat, rhs, chunk=4096):
    Ls = [torch.linalg.cholesky(m) for m in mat.split(chunk)]
    sols = [torch.cholesky_solve(r, L) for r, L in zip(rhs.split(chunk), Ls)]
    return torch.cat(sols), torch.cat(Ls)


def ridge(phi, x, legal, alpha=1.0, diagnostics=True):
    with torch.autocast(x.device.type, enabled=False):
        n, l, b, _ = x.shape
        p_norm = F.normalize(phi.float(), dim=-1)
        eye = torch.eye(8, device=x.device)
        if b <= 48:
            bits = torch.arange(b, device=x.device, dtype=torch.long)
            keys = (legal.long() << bits).sum(-1) + (
                torch.arange(n, device=x.device, dtype=torch.long) << b
            )[:, None]
            unique, inv = keys.flatten().unique(return_inverse=True)
            scene_u = unique >> b
            mask_u = ((unique[:, None] >> bits) & 1).float()
            w_u = mask_u / mask_u.sum(-1, True).clamp_min(1)
            p_u = p_norm[scene_u]
            pt_u = (p_u * w_u[..., None]).transpose(-1, -2)
            g_u = pt_u @ p_u
            trace_u = g_u.diagonal(dim1=-1, dim2=-2).sum(-1)
            reg_u = 1e-4 + alpha * trace_u / 8
            proj_u, L_u = _chunk_cholesky_solve(g_u + reg_u[..., None, None] * eye, pt_u)
            coef = torch.einsum(
                "nlmb,nlbd->nlmd", proj_u[inv].reshape(n, l, 8, b), x.float()
            )
            counts = torch.bincount(inv, minlength=len(unique)).float()
            rank_cap_u = mask_u.sum(-1).clamp(1, 8)
            bal_u = (
                g_u.square().sum((-2, -1)) - trace_u.square() / rank_cap_u
            ).clamp_min(0)
            balance = (bal_u * counts).sum() / float(max(n * l, 1))
            if not diagnostics:
                return coef, balance, {}
            with torch.no_grad():
                ev_u = (
                    torch.cat([torch.linalg.eigvalsh(a) for a in g_u.split(4096)])
                    .clamp_min(0)
                )
                prob_u = ev_u / trace_u[..., None].clamp_min(1e-9)
                erank_u = torch.exp(
                    -(prob_u * prob_u.clamp_min(1e-12).log()).sum(-1)
                ) * (trace_u > 0)
                cond_u = (ev_u[..., -1] + reg_u) / (ev_u[..., 0] + reg_u)
                res_u = torch.cat(
                    [
                        torch.cholesky_solve(ga, La)
                        for ga, La in zip(g_u.split(4096), L_u.split(4096))
                    ]
                )
                diag = dict(
                    condition=cond_u[inv].reshape(n, l),
                    effective_rank=erank_u[inv].reshape(n, l),
                    resolution=res_u[inv].reshape(n, l, 8, 8),
                )
            return coef, balance, diag
        w = legal.float()
        w = w / w.sum(-1, True).clamp_min(1)
        p = p_norm[:, None]
        pt = (p * w[..., None]).transpose(-1, -2)
        g = pt @ p
        trace = g.diagonal(dim1=-1, dim2=-2).sum(-1)
        reg = 1e-4 + alpha * trace / 8
        rhs = pt @ x.float()
        mat = (g + reg[..., None, None] * eye).reshape(-1, 8, 8)
        sol_flat, L_flat = _chunk_cholesky_solve(mat, rhs.reshape(-1, 8, x.shape[-1]))
        coef = sol_flat.reshape(n, l, 8, x.shape[-1])
        # Frame potential above the minimum for the number of observed bands.
        rank_cap = legal.sum(-1).clamp(1, 8)
        balance = (
            (g.square().sum((-2, -1)) - trace.square() / rank_cap).clamp_min(0).mean()
        )
        if not diagnostics:
            return coef, balance, {}
        with torch.no_grad():
            ev = (
                torch.cat(
                    [torch.linalg.eigvalsh(a) for a in g.reshape(-1, 8, 8).split(4096)]
                )
                .reshape(g.shape[:-1])
                .clamp_min(0)
            )
            prob = ev / trace[..., None].clamp_min(1e-9)
            erank = torch.exp(-(prob * prob.clamp_min(1e-12).log()).sum(-1)) * (
                trace > 0
            )
            res = torch.cat(
                [
                    torch.cholesky_solve(ga, La)
                    for ga, La in zip(g.reshape(-1, 8, 8).split(4096), L_flat.split(4096))
                ]
            ).reshape(n, l, 8, 8)
            diag = dict(
                condition=(ev[..., -1] + reg) / (ev[..., 0] + reg),
                effective_rank=erank,
                resolution=res,
            )
        return coef, balance, diag


class Entry(nn.Module):
    def __init__(self):
        super().__init__()
        self.diagnostics = True
        self.image = Evidence()
        self.spec = nn.Linear(32, 128)
        self.kernel = nn.Linear(64, 16 * 64 + 64)
        self.route = nn.Linear(32, 8, bias=False)
        self.exchange = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 64))
        self.read = nn.Sequential(nn.Linear(512, 128), nn.LayerNorm(128))

    def forward(self, x, q, layouts):
        x = x.float().masked_fill(~q, 0)
        rows, orders = zip(*(ordered(tuple(layout), x.device) for layout in layouts))
        z = torch.stack(rows)
        ix = torch.stack(orders)[:, None, :, None].expand_as(x)
        x, q = x.gather(2, ix), q.gather(2, ix)
        a, wa = self.spec(z).float().chunk(2, -1)
        with torch.autocast(
            "cuda",
            dtype=torch.bfloat16,
            enabled=getattr(self, "mixed", False),
            cache_enabled=False,
        ):
            b, wb = self.image(x, q).chunk(2, -1)
        gate = (wb - wa).sigmoid() * q.float().mean((1, 3))[..., None]
        kernel = self.kernel(a + gate * (b - a))
        h = (
            torch.einsum(
                "nlbp,nbpd->nlbd", x, kernel[..., :1024].unflatten(-1, (16, 64))
            )
            + kernel[:, None, :, 1024:]
        )
        legal = q.any(-1)
        avg = (h * legal[..., None]).sum(2, True) / legal.sum(2, True)[
            ..., None
        ].clamp_min(1)
        h = h + self.exchange(avg)
        c, loss, diag = ridge(self.route(z), h, legal, diagnostics=self.diagnostics)
        return self.read(c.flatten(2)), legal.any(2), loss, diag

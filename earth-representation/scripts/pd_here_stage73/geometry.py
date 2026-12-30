"""Separable area integrals in metres, in the common centre frame."""

import torch
import torch.nn.functional as F


def overlap(n, p, m, s, device, shift=0.0, origin=0.0):
    x = (torch.arange(n, device=device) - n / 2) * p + shift + origin
    y = (torch.arange(m, device=device)[:, None] - m / 2) * s
    return (torch.minimum(x + p, y + s) - torch.maximum(x, y)).clamp_min(0) / s


def grid(a, b, rs=False):
    size = max(
        a.pitch,
        b.pitch,
        *a.band_native_m,
        *b.band_native_m,
        60 if "gamma0" in (a.unit, b.unit) else 0,
        16 * a.pitch if rs else 0,
    )
    return max(1, int(min(a.n * a.pitch, b.n * b.pitch) / size)), size


def integrate(v, m, s, shift=(0, 0), channels=slice(None), device="cpu", quality=None):
    x = v.x[channels].to(device)
    q = (v.q if quality is None else quality)[channels].to(device).float()
    u, w = [overlap(v.n, v.pitch, m, s, device, d) for d in shift]
    den = u @ q @ w.T
    return (u @ torch.where(q.bool(), x, 0.0) @ w.T) / den.clamp_min(1e-7), den


def project(r, v, m, s):
    # Asymmetric integer padding for odd rasters.
    origin = ((224 - v.n) / 2 - (224 - v.n) // 2) * v.pitch
    a = overlap(14, v.pitch * 16, m, s, r.device, origin=origin)
    return (a @ r.reshape(14, 14, -1).permute(2, 0, 1) @ a.T).permute(1, 2, 0)


def noise(x, q):
    # 2x2 Haar diagonal details cancel constant and linear ramps. Unit L2 norm.
    h = (x[..., 1:, 1:] - x[..., :-1, 1:] - x[..., 1:, :-1] + x[..., :-1, :-1]) * 0.5
    valid = F.avg_pool2d(q.float(), 2, 1) == 1
    med = h.abs().masked_fill(~valid, float("nan")).flatten(1).nanmedian(1).values
    return (
        (med / 0.67448975).square().nan_to_num(nan=1e9).clamp_min(1e-12)[:, None, None]
    )


def relation(left, right, k=7):
    x, p = left
    y, q = right
    w = torch.minimum(p, q)
    w = w * (w >= 0.8)

    def total(z):
        return F.avg_pool2d(z, k, 1, divisor_override=1)

    n = total(w).clamp_min(1e-8)

    def avg(z):
        return total(w * z) / n

    x = x - x.mean((-1, -2), keepdim=True)
    y = y - y.mean((-1, -2), keepdim=True)
    mx, my = avg(x), avg(y)
    vx = (avg(x * x) - mx.square()).clamp_min(0)
    vy = (avg(y * y) - my.square()).clamp_min(0)
    rho = ((avg(x * y) - mx * my) / (vx * vy).sqrt().clamp_min(1e-10)).clamp(-1, 1)

    def lag(z):
        # Window-centred horizontal and vertical neighbour covariance.
        top = z[..., :-1, :-1]
        right = z[..., :-1, 1:]
        bottom = z[..., 1:, :-1]
        wh = w[..., :-1, :-1] * w[..., :-1, 1:]
        wv = w[..., :-1, :-1] * w[..., 1:, :-1]

        def pool(t):
            return F.avg_pool2d(t, k - 1, 1)

        def corr(b, h):
            n = pool(h).clamp_min(1e-8)
            u = pool(top * h) / n
            v = pool(b * h) / n
            var = (pool(top.square() * h) / n - u.square()).clamp_min(0) * (
                pool(b.square() * h) / n - v.square()
            ).clamp_min(0)
            return (
                (pool(top * b * h) / n - u * v) / var.sqrt().clamp_min(1e-10)
            ).clamp(-1, 1)

        return ((corr(right, wh) + corr(bottom, wv)) * 0.5).clamp(0, 0.95)

    c = lag(x) * lag(y)
    ne = n.square() / total(w * w).clamp_min(1e-8) * (1 - c) / (1 + c)
    sx, sy = vx / noise(x, p >= 0.8), vy / noise(y, q >= 0.8)
    valid = (n >= 0.8 * k * k) & (ne >= 16) & (sx > 3) & (sy > 3)
    return rho, valid, ne, sx, sy

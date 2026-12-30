from functools import lru_cache
import torch


@lru_cache(128)
def overlap(src, dst, device):
    """Axis-aligned metric grids in a common local CRS. Rows are destination cells."""

    def axis(a, b, u, v):
        x = torch.arange(src.n, device=device, dtype=torch.float64) * u + a
        y = torch.arange(dst.n, device=device, dtype=torch.float64)[:, None] * v + b
        return (torch.minimum(x + u, y + v) - torch.maximum(x, y)).clamp_min(0)

    return torch.kron(
        axis(src.y, dst.y, src.dy, dst.dy), axis(src.x, dst.x, src.dx, dst.dx)
    ).float()


def project(h, coverage, src, dst):
    with torch.autocast(h.device.type, enabled=False):
        if src == dst:
            return h.float().masked_fill(coverage == 0, 0), coverage.float()
        a = overlap(src, dst, h.device)
        m = a * coverage.float().transpose(1, 2)
        z = m.sum(-1, True)
        return m @ h.float() / z.clamp_min(1e-12), (z / (dst.dx * dst.dy)).clamp(0, 1)

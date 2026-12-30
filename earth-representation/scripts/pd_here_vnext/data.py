import torch
import numpy as np
from dataclasses import replace
from .contracts import Observation, Grid


def read_pair(root, row, s2, l8, device):
    with np.load(root / row["cache"]) as z:
        dx, dy = map(float, z["spacing_xy_m"])

        def view(k, b, id):
            x = torch.tensor(z[k], device=device, dtype=torch.float32)[None]
            qa = (
                torch.tensor(
                    np.unpackbits(z[k + "_qa"], axis=-1),
                    device=device,
                    dtype=torch.bool,
                )[None]
                & x.isfinite()
            )
            assert x.shape == qa.shape == (1, len(b), 224, 224)
            return Observation(
                x.masked_fill(~qa, 0), qa, b, Grid(14, 16 * dx, 16 * dy), row[id]
            )

        return view("s2", s2, "s2_id"), view("source", l8, "other_id")


def hide(obs, mask):
    q = obs.qa & ~mask
    return replace(obs, x=obs.x.masked_fill(~q, 0), qa=q)


def crop(obs, i, j, n, factor=1):
    # Box low-pass then decimation. Reject partially invalid footprints before resampling.
    if min(i, j) < 0 or factor < 1 or n % factor or max(i, j) + n > obs.x.size(-1):
        raise ValueError("bad crop")
    g = obs.grid
    if n // factor % 16:
        raise ValueError("state grid must be integral")
    q = obs.qa[..., i : i + n, j : j + n]
    x = obs.x[..., i : i + n, j : j + n].masked_fill(~q, 0)
    pool = lambda a: torch.nn.functional.avg_pool2d(a.float(), factor, factor)
    qa = pool(q) == 1
    grid = Grid(
        n // factor,
        g.dx * factor,
        g.dy * factor,
        g.x + j * g.dx / 16,
        g.y + i * g.dy / 16,
    )
    return replace(
        obs,
        x=pool(x).masked_fill(~qa, 0),
        qa=qa,
        grid=replace(grid, n=n // factor // 16),
    )


def pack(x):
    return (
        x.unfold(2, 4, 4)
        .unfold(3, 4, 4)
        .permute(0, 2, 3, 1, 4, 5)
        .reshape(x.size(0), -1, x.size(1), 16)
    )


def labels(obs, mask, side):
    q = obs.qa & mask
    avg = lambda a: (
        torch.nn.functional.adaptive_avg_pool2d(a.float(), side)
        .flatten(2)
        .transpose(1, 2)
    )
    w = avg(q)
    return avg(obs.x.masked_fill(~q, 0)) / w.clamp_min(1e-8), w >= 0.5

"""All masking, metric intersections and discrete solve plans are data operations."""

from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache

import numpy as np
import torch
from pd_here_vnext.data import pack
from pd_here_vnext.measurement import Band

from .coordinates import DOMAINS, displacement, point
from .data import evidence
from .entry import plan


def grid(v):
    return v.pitch, v.offset + ((224 - v.n) % 2) * v.pitch / 2


@lru_cache(2048)
def overlap(src, dst, size):
    # Fractions of each destination interval. Separability is exact for aligned rectangles.
    u = np.arange(size + 1, dtype=np.float64) - size / 2
    a = u * src[0] * (224 // size) + src[1]
    b = u * dst[0] * (224 // size) + dst[1]
    return torch.from_numpy(
        (
            (
                np.minimum(b[1:, None], a[None, 1:])
                - np.maximum(b[:-1, None], a[None, :-1])
            ).clip(0)
            / np.diff(b)[:, None]
        ).astype("f")
    )


def time_weight(a, b):
    if not a.date or not b.date:
        return 0.0
    dt = (
        datetime.fromisoformat(b.date[:10]) - datetime.fromisoformat(a.date[:10])
    ).days
    gap = max(0.0, dt - a.window, -dt - b.window)
    return np.exp(-0.5 * (gap / 7) ** 2)


def transfer(t, device):
    if isinstance(t, tuple):
        return tuple(transfer(a, device) for a in t)
    if isinstance(t, torch.Tensor):
        return t.to(device, non_blocking=True)
    return t


def pin(t):
    if isinstance(t, tuple):
        return tuple(pin(a) for a in t)
    return t.pin_memory() if isinstance(t, torch.Tensor) else t


@dataclass
class Batch:
    rows: list
    layouts: list
    arrays: tuple
    paired: bool

    def upload(self):
        return Batch(
            self.rows, self.layouts, transfer(self.arrays, "cuda"), self.paired
        )


def prepare(views, paired, seed, pinned=False):
    from encoder_v4.data import Physics

    rows = [evidence(v) for v in views]
    n = len(rows)
    b = max(len(v.bands) for v in rows)
    x = torch.zeros(n, b, 224, 224)
    target = torch.zeros(n, b, 195)
    qa = torch.zeros_like(x, dtype=torch.bool)
    visible = torch.zeros_like(qa)
    layouts = []
    units = []
    gen = torch.Generator().manual_seed(seed)
    for i, v in enumerate(rows):
        l = (224 - v.n) // 2
        s = slice(l, l + v.n)
        k = len(v.bands)
        layouts.append(v.bands + (Band(Physics()),) * (b - k))
        units.append(DOMAINS.index(v.unit))
        p, m = point(v)
        target[i, :k] = torch.from_numpy(np.c_[p, m])
        x[i, :k, s, s] = torch.where(v.q, v.x, 0.0)
        qa[i, :k, s, s] = v.q
        size = min(16, max(1, v.n // 4))
        side = (v.n + size - 1) // size
        keep = torch.randperm(side**2, generator=gen).reshape(side, side) < max(
            1, round(side**2 / 4)
        )
        keep = keep.repeat_interleave(size, 0).repeat_interleave(size, 1)[: v.n, : v.n]
        bands = torch.randperm(k, generator=gen) < int(
            torch.randint(1, k + 1, (), generator=gen)
        )
        visible[i, :k, s, s] = v.q & bands[:, None, None] & keep
    pitch = torch.tensor([v.pitch for v in rows], dtype=torch.float)
    student = plan(pack(visible), layouts)
    teacher = plan(pack(qa), layouts)
    relations = []
    if paired:
        half = n // 2
        for mismatch in (0, 1):
            ids = [((i + half) % n) ^ mismatch for i in range(n)]
            pairs = [(a, rows[j]) for a, j in zip(rows, ids)]
            coarse = [max([a, b], key=lambda t: t.pitch) for a, b in pairs]
            relations.append(
                (
                    torch.tensor(ids),
                    torch.tensor(
                        np.stack([displacement(a, b)[0] for a, b in pairs]),
                        dtype=torch.float,
                    ),
                    torch.tensor(
                        [time_weight(a, b) for a, b in pairs], dtype=torch.float
                    ),
                    torch.stack([overlap(grid(a), grid(b), 224) for a, b in pairs]),
                    *(
                        torch.stack(
                            [
                                overlap(grid(pair[side]), grid(c), 14)
                                for pair, c in zip(pairs, coarse)
                            ]
                        )
                        for side in (0, 1)
                    ),
                )
            )
    arrays = (
        x,
        qa,
        visible,
        target,
        torch.tensor(units),
        pitch,
        student,
        teacher,
        tuple(relations),
    )
    return Batch(rows, layouts, pin(arrays) if pinned else arrays, paired)

"""Three exclusive 75% masks and complete independent-QA pairs."""

from dataclasses import dataclass
from threading import Lock
from typing import ClassVar

import numpy as np
import torch
from pd_here_stage65.batch import grid, overlap, time_weight, transfer
from pd_here_vnext.measurement import Band

from pd_here_stage70.data import evidence

from .coordinates import DOMAINS, point, spectral_group
from .entry import plan


def _tree(fn, t):
    return fn(t) if torch.is_tensor(t) else tuple(_tree(fn, x) for x in t)


class Pinned:
    """Bounded reusable slabs. A DMA fence must retire before the next writer."""

    free: ClassVar[list] = []
    lock = Lock()
    event = None

    def __init__(self, tree):
        def size(t):
            return (
                ((t.numel() * t.element_size() + 255) // 256) * 256
                if torch.is_tensor(t)
                else sum(map(size, t))
            )

        n = size(tree)
        with self.lock:
            i = next(
                (
                    i
                    for i, (buf, e) in enumerate(self.free)
                    if buf.numel() >= n and (e is None or e.query())
                ),
                None,
            )
            self.buf = None if i is None else self.free.pop(i)[0]
        if self.buf is None:
            self.buf = torch.empty(
                max(n, 112 << 20), dtype=torch.uint8, pin_memory=True
            )
        pos = 0
        buf = self.buf

        def copy(t):
            nonlocal pos
            dst = buf[pos : pos + t.numel() * t.element_size()].view(t.dtype).view_as(t)
            pos += size(t)
            return dst.copy_(t)

        self.arrays = _tree(copy, tree)

    def __del__(self):
        if getattr(self, "buf", None) is not None:
            with self.lock:
                if len(self.free) < 16:
                    self.free.append((self.buf, self.event))


@dataclass
class Batch:
    rows: list
    layouts: list
    arrays: tuple
    paired: bool
    lease: Pinned | None = None

    def upload(self):
        if self.lease and self.lease.event is not None:
            torch.cuda.current_stream().wait_event(self.lease.event)
        out = transfer(self.arrays, "cuda")
        if self.lease:
            self.lease.event = torch.cuda.current_stream().record_event()
        return Batch(self.rows, self.layouts, out, self.paired)


MODES = ("shared_spatial", "group_async", "contig_spectral")


def hide(q, layout, gen):
    from pd_here_vnext.measurement import phys

    valid = q.any((-1, -2)).nonzero().flatten().tolist()
    mode = int(torch.randint(3, (), generator=gen))
    if len(valid) < 2:
        mode = 0
    if mode == 2:

        def wavelength(i):
            a = phys(layout[i]).center
            return (a.summary[0] if a.summary else 0) * {
                "nm": 0.001,
                "m": 1e6,
                "cm": 1e4,
            }.get(a.unit, 1)

        order = sorted(valid, key=wavelength)
        n = min(
            len(order) - 1,
            int(0.75 * len(order) + float(torch.rand((), generator=gen))),
        )
        start = int(torch.randint(len(order) - n + 1, (), generator=gen))
        m = q.clone()
        m[order[start : start + n]] = False
        return m, mode
    groups = spectral_group(layout)
    if len({groups[i] for i in valid}) < 2:
        mode = 0
    ids = torch.tensor(groups if mode else [0] * len(layout))
    mass = q.view(len(q), 7, 32, 7, 32).sum((2, 4)).flatten(1)
    keep = torch.zeros(len(q), 49, dtype=torch.bool)
    # Reserve one common hidden block for the JEPA target; randomize each group's context.
    cells = mass.sum(0).nonzero().flatten()
    if len(cells) < 2:
        raise ValueError("spatial support too small")
    anchor = cells[int(torch.randint(len(cells), (), generator=gen))]
    for g in ids.unique():
        use = ids == g
        w = mass[use].sum(0)
        choices = (w > 0).nonzero().flatten()
        if not len(choices):
            continue
        if len(choices) > 1:
            choices = choices[choices != anchor]
        order = choices[torch.randperm(len(choices), generator=gen)]
        n = int((w[order].cumsum(0) - w.sum() * 0.25).abs().argmin()) + 1
        mask = torch.zeros(49, dtype=torch.bool)
        mask[order[:n]] = True
        keep[use] = mask
    return q & keep.view(-1, 7, 7).repeat_interleave(32, 1).repeat_interleave(
        32, 2
    ), mode


def prepare(views, paired, seed, pinned=False, cache=None):
    from encoder_v4.data import Physics

    if cache is None:
        cache = {}
    rows = []
    for v in views:
        key = ("view", id(v))
        if key not in cache:
            row = evidence(v)
            p, m = point(row)
            cache[key] = (row, torch.from_numpy(np.c_[p, m]).float())
        rows.append(cache[key][0])
    n = len(rows)
    b = max(len(v.bands) for v in rows)
    x = torch.zeros(n, b, 224, 224)
    target = torch.zeros(n, b, 195)
    qa = torch.zeros_like(x, dtype=torch.bool)
    visible = torch.zeros_like(qa)
    identity = torch.full((n,), -1, dtype=torch.long)
    layouts = []
    units = []
    gen = torch.Generator().manual_seed(seed)
    for i, v in enumerate(rows):
        l = (224 - v.n) // 2
        s = slice(l, l + v.n)
        k = len(v.bands)
        layouts.append(v.bands + (Band(Physics()),) * (b - k))
        units.append(DOMAINS.index(v.unit))
        target[i, :k] = cache["view", id(views[i])][1]
        x[i, :k, s, s] = torch.where(v.q, v.x, 0.0)
        qa[i, :k, s, s] = v.q

        if paired:
            visible[i] = qa[i]
        else:
            visible[i, :k], identity[i] = hide(qa[i, :k], v.bands, gen)
        from .coordinates import H

        native = torch.tensor(v.band_native_m, dtype=torch.float)
        target[i, :k, 64:128] += (
            torch.from_numpy(H[2]) * (native / v.native).log()[:, None]
        )
    pitch = torch.tensor([v.pitch for v in rows], dtype=torch.float)
    student = plan(visible, layouts)
    teacher = plan(qa, layouts, cache, [id(v) for v in views])
    relations = []
    if paired:
        half = n // 2
        for mismatch in (0, 1):
            ids = [((i + half) % n) ^ mismatch for i in range(n)]
            pairs = [(a, rows[j]) for a, j in zip(rows, ids)]
            coarse = [
                max(
                    a.pitch,
                    b.pitch,
                    max(a.band_native_m) / 16,
                    max(b.band_native_m) / 16,
                )
                for a, b in pairs
            ]

            # Direct pixel-to-common-footprint integration, including partial cells.
            def pixel_weights(v, c):
                return overlap(grid(v), (c, 0.0), 224).reshape(14, 16, 224).mean(1)

            relations.append(
                (
                    torch.tensor(ids),
                    torch.tensor(coarse, dtype=torch.float),
                    torch.tensor(
                        [time_weight(a, b_view) for a, b_view in pairs],
                        dtype=torch.float,
                    ),
                    torch.stack(
                        [
                            overlap(grid(a), (c, 0.0), 14)
                            for (a, _), c in zip(pairs, coarse, strict=True)
                        ]
                    ),
                    torch.stack(
                        [
                            pixel_weights(v, c)
                            for (_, v), c in zip(pairs, coarse, strict=True)
                        ]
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
        identity,
        student,
        teacher,
        tuple(relations),
    )
    lease = Pinned(arrays) if pinned else None
    return Batch(rows, layouts, lease.arrays if lease else arrays, paired, lease)

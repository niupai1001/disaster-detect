"""Prepare exact native QA and sparse readout maps off the GPU."""

import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from eo73_batched.support import grid
from pd_here_stage68.data import evidence
from pd_here_stage72.batch import _is_exact_rgb, _wavelength_um
from pd_here_stage73.batch import peers, sample
from pd_here_stage73.entry import metadata as physical_meta
from pd_here_stage73.geometry import grid as physical_grid
from pd_here_stage73c import pool_for, sample_view
from pd_here_stage73d.descriptor import query_comparability
from pd_here_stage73e.objective import _dt_vec
from pd_here_stage74.geometry import structure


def prepare(views, seed, full=False):
    """Stage 73C views without its unused CPU median/MAD and spectral basis."""
    rng = random.Random(seed)
    width = max(len(v.bands) for v in views)
    layouts = []
    xs = []
    qs = []
    drops = []
    holes = []
    for v in views:
        x, q = evidence(v).packed()
        n = len(v.bands)
        pad = width - n
        layouts.append(tuple(v.bands) + (v.bands[-1],) * pad)
        xs.append(F.pad(x, (0, 0, 0, pad)) if pad else x)
        qs.append(F.pad(q, (0, 0, 0, pad)) if pad else q)
        if full:
            continue
        avail = q.any((0, 1, 3)).nonzero().flatten().tolist()
        keep, masked = sample_view(v.bands, avail, rng)
        hole = torch.zeros(196, dtype=torch.bool)
        if masked:
            hole[rng.sample(range(196), 98)] = True
        hole = (
            hole.view(14, 14)
            .repeat_interleave(4, 0)
            .repeat_interleave(4, 1)
            .reshape(1, -1, 1, 1)
        )
        alive = (q & ~hole).any((0, 1, 3)).tolist()
        effective = [j for j in keep if alive[j]]
        if _is_exact_rgb([_wavelength_um(v.bands[j]) for j in effective]):
            keep.remove(effective[-1])
        drop = torch.ones(width, dtype=torch.bool)
        drop[keep] = False
        drops.append(drop)
        holes.append(hole)
    x = torch.cat(xs)
    q = torch.cat(qs)
    visible = (
        q if full else q & ~torch.stack(drops)[:, None, :, None] & ~torch.cat(holes)
    )
    return SimpleNamespace(
        x=x,
        q=q,
        visible=visible,
        views=views,
        layouts=layouts,
        meta_c=physical_meta(layouts, "cpu"),
    )


@lru_cache(2048)
def comparable(src, dst, dates):
    return query_comparability(src, dst, dates, "cpu")


def metadata(b, dst=None):
    target = b if dst is None else dst
    b.dt = torch.stack(
        [_dt_vec(a, v) for a, v in zip(b.views, target.views, strict=True)]
    )
    b.comp = torch.stack(
        [
            comparable(tuple(a), tuple(v), bool(t[1]))
            for a, v, t in zip(b.layouts, target.layouts, b.dt, strict=True)
        ]
    )
    b.available = b.q.any((1, 3))
    b.n_active = int(
        ((b.q & ~b.visible).any((1, 3)) & ~b.meta_c[..., 13].bool()).any(1).sum()
    )
    b.n_hidden = int((b.q & ~b.visible).flatten(1).any(1).sum())
    return b


def move(b, device):
    shared = b.visible is b.q
    for key in ("x", "q", "visible", "dt", "comp", "available", "meta_c"):
        if key == "visible" and shared:
            b.visible = b.q
        elif hasattr(b, key):
            setattr(b, key, getattr(b, key).to(device, non_blocking=True))
    return b


def stable(c, a, b):
    # Same shift and contrast screen as Stage 74, computed on the actual intersection.
    if c.size < 16:
        return False
    size = int(min(a.n * a.pitch, b.n * b.pitch) / c.key[-1] + 1e-7)
    support = torch.zeros(size * size, dtype=torch.bool)
    support[c.ids] = True

    def edge(v, side):
        image = torch.zeros(size * size)
        image[c.ids] = c.read(v.x, side, True).mean(1)
        return structure(image.view(1, size, size), support.view(size, size))

    ea, eb = edge(a, 0), edge(b, 1)
    common = (ea > 0.25) & (eb > 0.25) & (ea < 4 * eb) & (eb < 4 * ea)
    sims = F.conv2d(ea[None, None], eb[None, None], padding=1)[0, 0]
    if sims[1, 1] < 0.95 * sims.max() or common.sum() < 16:
        return False
    return common.flatten()[c.ids]


class Records:
    """One sparse matrix per native level. Reuse rows for bands with identical QA."""

    def __init__(self, level):
        self.level = level
        self.parts = defaultdict(list)
        self.count = 0

    def add(self, c, i, bands, y, keep=None):
        valid = torch.ones(c.size, dtype=torch.bool) if keep is None else keep
        for level in [2] if self.level < 0 else [self.level]:
            side = 56 >> level
            for endpoint in range(1 if self.level < 0 else 2):
                row, col, mass = (
                    c.mapping if getattr(c, "cached", False) else c._mapping
                )(side, endpoint, False)
                key = (level, endpoint)
                self.parts[key].append((row + self.count, col + i * side**2, mass))
        for band in bands:
            ids = valid.nonzero().flatten()
            self.parts["id"].append(
                torch.stack(
                    [
                        ids + self.count,
                        torch.full_like(ids, i),
                        torch.full_like(ids, band),
                    ],
                    1,
                )
            )
            self.parts["geo"].append(c.geo[ids])
            self.parts["weight"].append(c.weight[ids])
            if y is not None:
                self.parts["y"].append(y[ids, band])
        self.count += c.size

    def finish(self):
        for key, items in self.parts.items():
            self.parts[key] = (
                tuple(torch.cat(col) for col in zip(*items))
                if isinstance(key, tuple)
                else torch.cat(items)
            )
        return self

    def move(self, device):
        for key, values in self.parts.items():
            self.parts[key] = (
                tuple(v.to(device, non_blocking=True) for v in values)
                if isinstance(key, tuple)
                else values.to(device, non_blocking=True)
            )

    def read(self, x, level, endpoint=0):
        row, col, mass = self.parts[level, endpoint]
        v = x.float().flatten(0, 1).index_select(0, col)
        return v.new_zeros(self.count, v.size(-1)).index_add_(0, row, v * mass[:, None])


def paired(rows, key, latent):
    directions = []
    for a, b in rows:
        for src, dst in ((a, b), (b, a)):
            if (
                dst.unit != "dn"
                and src.date
                and dst.date
                and src.q.any()
                and dst.q.any()
            ):
                directions.append((src, dst))
    if not directions:
        return None
    from .split import SENSORS

    names = sorted({s for pair in SENSORS.values() for s in pair})
    left = {id(a) for a, _ in rows}
    sensors = [
        tuple(names.index(s) for s in SENSORS[key][:: 1 if id(a) in left else -1])
        for a, _ in directions
    ]
    views, targets = zip(*directions)
    src = prepare(list(views), 0, full=True)
    if len(directions) == 2 * len(rows):
        # All sources are also targets in the reverse direction.
        order = torch.arange(len(views)) ^ 1
        dst = SimpleNamespace(
            views=targets,
            layouts=[src.layouts[k] for k in order],
            meta_c=src.meta_c[order],
            reverse=True,
        )
    else:
        dst = prepare(list(targets), 0, full=True)
    for j, side in enumerate((src, dst)):
        side.ids = torch.tensor([16 * ab[j] for ab in sensors])[:, None] + torch.arange(
            len(side.layouts[0])
        )
    metadata(src, dst)
    dst.available = (
        src.available[order] if getattr(dst, "reverse", False) else dst.q.any((1, 3))
    )
    records = {k: Records(k) for k in (-1, 2, 3)}
    for i, (a, b) in enumerate(directions):
        aq = a.q.any(0)
        step = physical_grid(a, b, True)[1]
        buckets = defaultdict(list)
        for j, q in enumerate(b.q):
            buckets[q.numpy().tobytes()].append(j)
        for bands in buckets.values():
            c = grid(True, a, b, aq, b.q[bands[0]], step)
            if c.size:
                records[-1].add(c, i, bands, c.read(b.x, 1, True))
        if (
            not latent
            or abs(float(src.dt[i, 0]) * 365.2425) > 7.001
            or max(a.window, b.window) > 7
        ):
            continue
        for lv in (2, 3):
            step = max(a.pitch, b.pitch) * (4 << lv)
            c = grid(True, a, b, aq, b.q.any(0), step)
            keep = stable(c, a, b)
            if keep is not False and keep.any():
                records[lv].add(c, i, [0], None, keep)
    return SimpleNamespace(
        src=src,
        dst=dst,
        key=key,
        records={lv: r.finish() for lv, r in records.items() if r.count},
    )


def build(p, i, key, ids, latent):
    views = sample(p, i, 30)
    if key:
        views.extend(
            peers(p, key, (ids[-1] + 1 + j) % len(p.pool[key]))[1] for j in range(4)
        )
    b = metadata(
        prepare(
            views,
            73000 + i,
        )
    )
    pair = (
        paired([peers(p, key, j) for j in ids], key, latent)
        if key and key != "gold" and i % 4 == 0 and i >= 5 * 109
        else None
    )
    return b, pair


def batches(p, steps, cursor, workers=2, latent=False):
    from copy import deepcopy

    future_cursor = deepcopy(cursor)
    pending = []
    with ThreadPoolExecutor(max_workers=workers) as pool:

        def collect(future):
            job, index, group, expected = future
            if group and cursor.draw(index, group, 8) != expected:
                raise RuntimeError("Prefetch cursor drift")
            b, pair = job.result()
            if pair:
                move_pair(pair)
            return move(b, "cuda"), pair

        for i in steps:
            key = pool_for(p, i)
            index = i
            ids = future_cursor.draw(index, key, 8)
            pending.append(
                (
                    pool.submit(build, p, i, key, ids, latent and i >= 5 * 109),
                    index,
                    key,
                    ids,
                )
            )
            if len(pending) >= max(4, 2 * workers + 1):
                yield collect(pending.pop(0))
        for f in pending:
            yield collect(f)


def move_pair(pair):
    move(pair.src, "cuda")
    if getattr(pair.dst, "reverse", False):
        pair.dst.order = torch.arange(len(pair.src.x), device="cuda") ^ 1
        pair.dst.available = pair.src.available[pair.dst.order]
        pair.dst.meta_c = pair.src.meta_c[pair.dst.order]
    else:
        move(pair.dst, "cuda")
    for rec in pair.records.values():
        rec.move("cuda")

import datetime as dt
import hashlib
import math
import random
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import torch
from pd_here_stage65.panel import (
    DEST,
    FAST,
    GOLD,
    OUT,
    SSL,
    SYNC,
    OpticalCache,
    lines,
    read,
)
from pd_here_stage68.data import evidence, pair, preload, single
from pd_here_stage72.batch import _is_exact_rgb, _wavelength_um

from . import SHA
from .entry import metadata, prepare_entry
from .geometry import grid, integrate, overlap


def panel():
    path = DEST / "panel.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    m = read(path)
    opt = OpticalCache()
    domains = {r["id"]: r["domain"] for r in opt.tr}
    return SimpleNamespace(
        opt=opt,
        components={
            r["id"]: r.get("spatial_component_id")
            for r in lines(SYNC / "manifest.jsonl")
            if r["sar_split"] == "TRAIN_SAR"
        },
        ssl=read(SSL / "meta.json")["records"],
        single={i: domains[i] for i in m["optical"]},
        pool=m["pairs"],
        fast=read(FAST / "meta.json")["records"],
        gold=read(GOLD / "meta.json")["records"],
        pairs=read(OUT / "stage6_preflight/pairs_frozen_v2_ready.json")["families"],
    )


def peers(p, k, i):
    res = getattr(p, "resident", None)
    if res is not None and (k, i) in res:
        return res[(k, i)]
    return pair(p, k, p.pool[k][i])


def sample(p, step, count):
    ep, j = divmod(step, 109)
    ids = sorted(p.single)
    random.Random(7300 + ep).shuffle(ids)
    res = getattr(p, "resident", None)
    chosen = ids[j * len(ids) // 109 : (j + 1) * len(ids) // 109][:count]
    if res is not None:
        return [res[("single", i)][0] for i in chosen]
    return [single(p, i) for i in chosen]


def ensure_preloaded(p):
    """Load all immutable single + paired views into host RAM once (~10s on 128GB RAM, zero disk I/O later)."""
    if getattr(p, "resident", None) is None:
        preload(p, stats=False)
    return p


def calibration(p):
    xs = []
    for j in range(16):
        v = peers(p, "s2_landsat", j)[0]
        xs.append(v.x[v.q][::128])
    return float(torch.cat(xs).median().clamp(0.035, 0.15))


def prepare(views, seed, device="cuda", full=False, view_sampler=None):
    rng = random.Random(seed)
    width = max(len(v.bands) for v in views)
    layouts = []
    xs = []
    qs = []
    drops = []
    holes = []
    for v in views:
        observed = evidence(v)
        if v.unit == "gamma0":
            assert torch.equal(observed.x, v.x.asinh()), (
                "expected exactly one asinh of raw linear gamma0"
            )
        x, q = observed.packed()
        n = len(v.bands)
        pad = width - n
        layouts.append(tuple(v.bands) + (v.bands[-1],) * pad)
        xs.append(torch.nn.functional.pad(x, (0, 0, 0, pad)))
        qs.append(torch.nn.functional.pad(q, (0, 0, 0, pad)))
        avail = q.any((0, 1, 3)).nonzero().flatten().tolist()
        keep = avail.copy()
        hole = torch.zeros(196, dtype=torch.bool)
        if not full and view_sampler is not None:
            keep, masked = view_sampler(v.bands, avail, rng)
            if masked:
                hole[rng.sample(range(196), 98)] = True
        elif not full and rng.random() >= 0.25:
            hole[rng.sample(range(196), 98)] = True
            m = len(keep)
            size = (
                min(m, rng.choice((3, 4)))
                if rng.random() < 0.2
                else m - rng.randint(0, int(0.4 * m))
            )
            keep = rng.sample(keep, size)
        if _is_exact_rgb([_wavelength_um(v.bands[j]) for j in keep]):
            rest = sorted(set(avail) - set(keep))
            if rest:
                keep.append(rest[0])
            else:
                keep.pop()
        drop = torch.ones(width, dtype=torch.bool)
        drop[keep] = False
        alive = (
            q
            & ~hole.reshape(14, 14)
            .repeat_interleave(4, 0)
            .repeat_interleave(4, 1)
            .reshape(1, -1, 1, 1)
        ).any((0, 1, 3))
        effective = [j for j in keep if alive[j]]
        if _is_exact_rgb([_wavelength_um(v.bands[j]) for j in effective]):
            drop[effective[-1]] = True
        drops.append(drop)
        holes.append(
            hole.reshape(14, 14)
            .repeat_interleave(4, 0)
            .repeat_interleave(4, 1)
            .flatten()
        )
    x = torch.cat(xs)
    q = torch.cat(qs)
    drop = torch.stack(drops)[:, None, :, None]
    hole = torch.stack(holes)[:, :, None, None]
    visible = q & ~drop & ~hole
    entry_prep = prepare_entry(layouts, x, visible)
    full_dn_stats = prepare_entry(layouts, x, q)[5:] if not full else entry_prep[5:]
    meta_c = entry_prep[0]
    has_dn = bool(entry_prep[4])
    if device != "cpu":
        x = x.to(device, non_blocking=True)
        q = q.to(device, non_blocking=True)
        drop = drop.to(device, non_blocking=True)
        hole = hole.to(device, non_blocking=True)
        visible = visible.to(device, non_blocking=True)
        entry_prep = tuple(
            t.to(device, non_blocking=True) if torch.is_tensor(t) else t
            for t in entry_prep
        )
        full_dn_stats = tuple(t.to(device, non_blocking=True) for t in full_dn_stats)
        meta_c = entry_prep[0]
    return SimpleNamespace(
        x=x,
        q=q,
        visible=visible,
        drop=drop,
        hole=hole,
        layouts=layouts,
        views=views,
        entry_prep=entry_prep,
        full_dn_stats=full_dn_stats,
        meta_c=meta_c,
        has_dn=has_dn,
        resp_targets=None,
    )


def _cpu_time_features(a, b):
    def day(v):
        return dt.date.fromisoformat(v.date[:10]) if v.date else None

    x, y = day(a), day(b)
    phase = 2 * math.pi * y.timetuple().tm_yday / 365.25 if y else 0.0
    return torch.tensor(
        [
            (y - x).days / 365.25 if x and y else 0.0,
            math.sin(phase),
            math.cos(phase) if y else 0.0,
            b.window / 30.0,
            not x,
            not y,
            not b.window,
        ],
        dtype=torch.float32,
    )


def _cpu_target(y, v, s):
    if v.unit == "gamma0":
        return y.asinh()
    if v.unit == "lst":
        return (y - 300) / 20
    if v.unit == "dn":
        raise ValueError("DN absolute supervision")
    return (y / s).asinh()


def _cpu_resp_item(src_idx, a, b, s_refl, hidden=None):
    m, s = grid(a, b, True)
    y, q = integrate(b, m, s, device="cpu")
    origin = ((224 - a.n) / 2 - (224 - a.n) // 2) * a.pitch
    proj_a = overlap(14, a.pitch * 16, m, s, "cpu", origin=origin)
    c = metadata([b.bands], "cpu")[0]
    tf = _cpu_time_features(a, b)
    ok = q >= 0.8
    if hidden is not None:
        _, coverage = integrate(b, m, s, device="cpu", quality=hidden)
        ok = ok & (coverage >= 0.5 * q)
    else:
        _, source = integrate(a, m, s, device="cpu")
        ok = ok & (source.amax(0) >= 0.8)
    goal = _cpu_target(y, b, s_refl)
    return (src_idx, proj_a, goal, ok, c, tf)


def _pin(t):
    return t.pin_memory() if torch.is_tensor(t) and torch.cuda.is_available() else t


def _to_dev_bundle(b, device):
    b.x = b.x.to(device, non_blocking=True)
    b.q = b.q.to(device, non_blocking=True)
    b.visible = b.visible.to(device, non_blocking=True)
    b.drop = b.drop.to(device, non_blocking=True)
    b.hole = b.hole.to(device, non_blocking=True)
    b.entry_prep = tuple(
        t.to(device, non_blocking=True) if torch.is_tensor(t) else t
        for t in b.entry_prep
    )
    b.full_dn_stats = tuple(t.to(device, non_blocking=True) for t in b.full_dn_stats)
    b.meta_c = b.entry_prep[0]
    if b.resp_targets is not None:
        b.resp_targets = {
            m: (
                grp[0],
                grp[1].to(device, non_blocking=True),
                grp[2].to(device, non_blocking=True),
                grp[3].to(device, non_blocking=True),
                grp[4].to(device, non_blocking=True),
                grp[5].to(device, non_blocking=True),
            )
            for m, grp in b.resp_targets.items()
        }
    return b


def _pack_resp_groups(items):
    """Group precomputed response targets by spatial grid size m for ONE vectorized GPU call per m!"""
    buckets = {}
    for it in items:
        m = int(it[1].size(0))
        buckets.setdefault(m, []).append(it)
    packed = {}
    for m, grp in buckets.items():
        idxs = [it[0] for it in grp]
        b_max = max(it[2].size(0) for it in grp)
        proj_a = torch.stack([it[1] for it in grp])  # [G, m, 14]
        goal = torch.zeros((len(grp), b_max, m, m), dtype=torch.float32)
        ok = torch.zeros((len(grp), b_max, m, m), dtype=torch.bool)
        c_meta = torch.zeros((len(grp), b_max, 20), dtype=torch.float32)
        tf = torch.stack([it[5] for it in grp])  # [G, 7]
        for gi, it in enumerate(grp):
            nb = it[2].size(0)
            goal[gi, :nb] = it[2]
            ok[gi, :nb] = it[3]
            c_meta[gi, :nb] = it[4]
        packed[m] = (idxs, proj_a, goal, ok, c_meta, tf)
    return packed


def build_step_cpu(
    p,
    i,
    count,
    key,
    pairs,
    s_refl,
    no_anchor=False,
    pin=True,
    indices=None,
    view_sampler=None,
):
    """Build complete CPU batch + precomputed response targets for step i (exact math, thread-safe)."""
    rows = sample(p, i, count)
    paired = None
    if key:
        ids = (
            indices
            if indices is not None
            else [(i // 16 * pairs + j) % len(p.pool[key]) for j in range(pairs)]
        )
        data = [peers(p, key, k) for k in ids]
        paired = key, data, [site(p, key, k) for k in ids]
        rows.extend(
            peers(p, key, (ids[-1] + j + 1) % len(p.pool[key]))[1] for j in range(4)
        )
    b = prepare(rows, 73000 + i, device="cpu", full=False, view_sampler=view_sampler)
    hidden = b.q & ~b.visible
    active = hidden.flatten(1).any(1).tolist()
    self_items = []
    for idx_v, v in enumerate(b.views):
        if v.unit != "dn" and active[idx_v]:
            start = (224 - v.n) // 2
            h = (
                hidden[idx_v]
                .view(56, 56, -1, 4, 4)
                .permute(2, 0, 3, 1, 4)
                .reshape(-1, 224, 224)[
                    : len(v.bands), start : start + v.n, start : start + v.n
                ]
            )
            self_items.append(_cpu_resp_item(idx_v, v, v, s_refl, hidden=h))
    b.resp_targets = _pack_resp_groups(self_items)

    pair_pkg = None
    if paired is not None:
        key_, rows_, ids_ = paired
        left, right = map(list, zip(*rows_))
        near = key_ != "s2_hls" and all(
            a.date
            and bb.date
            and abs(
                (
                    dt.date.fromisoformat(a.date[:10])
                    - dt.date.fromisoformat(bb.date[:10])
                ).days
            )
            <= 7
            for a, bb in rows_
        )
        anchor = near and not no_anchor
        if right[0].unit == "dn":
            left, right = right, left
        both = left[0].unit != "dn"
        pb = prepare(
            left + right if both or anchor else left,
            73000 + i + 1,
            device="cpu",
            full=True,
        )
        p_items = [
            _cpu_resp_item(idx_p, a, bb, s_refl)
            for idx_p, (a, bb) in enumerate(zip(left, right))
        ]
        if both:
            p_items.extend(
                _cpu_resp_item(len(left) + idx_p, bb, a, s_refl)
                for idx_p, (a, bb) in enumerate(zip(left, right))
            )
        pb.resp_targets = _pack_resp_groups(p_items)
        pair_pkg = SimpleNamespace(
            batch=pb,
            step_id=i,
            left=left,
            right=right,
            ids=ids_,
            anchor=anchor,
            both=both,
        )

    if pin and torch.cuda.is_available():
        for obj in (b, pair_pkg.batch if pair_pkg is not None else None):
            if obj is None:
                continue
            obj.x = _pin(obj.x)
            obj.q = _pin(obj.q)
            obj.visible = _pin(obj.visible)
            obj.drop = _pin(obj.drop)
            obj.hole = _pin(obj.hole)
            obj.entry_prep = tuple(_pin(t) for t in obj.entry_prep)
            obj.full_dn_stats = tuple(_pin(t) for t in obj.full_dn_stats)
            if obj.resp_targets is not None:
                obj.resp_targets = {
                    m: (
                        grp[0],
                        _pin(grp[1]),
                        _pin(grp[2]),
                        _pin(grp[3]),
                        _pin(grp[4]),
                        _pin(grp[5]),
                    )
                    for m, grp in obj.resp_targets.items()
                }
    return SimpleNamespace(single=b, pair=pair_pkg)


def move_step_to_device(pkg, device="cuda"):
    _to_dev_bundle(pkg.single, device)
    if pkg.pair is not None:
        _to_dev_bundle(pkg.pair.batch, device)
    return pkg


class StepPrefetcher:
    """Deterministic multi-threaded CPU prefetcher (exact step order, zero RNG drift)."""

    def __init__(
        self,
        p,
        steps_spec,
        s_refl,
        count=30,
        pairs=8,
        no_anchor=False,
        workers=4,
        ahead=6,
    ):
        self.p = p
        self.spec = list(steps_spec)
        self.s_refl = float(s_refl)
        self.count = count
        self.pairs = pairs
        self.no_anchor = no_anchor
        self.workers = workers
        self.ahead = ahead
        self._pool = None
        self._futures = {}
        self._cursor = 0

    def __enter__(self):
        self._pool = ThreadPoolExecutor(max_workers=self.workers)
        self._fill()
        return self

    def _fill(self):
        while self._cursor < len(self.spec) and len(self._futures) < self.ahead:
            i, k = self.spec[self._cursor]
            self._futures[i] = self._pool.submit(
                build_step_cpu,
                self.p,
                i,
                self.count,
                k,
                self.pairs,
                self.s_refl,
                self.no_anchor,
                True,
            )
            self._cursor += 1

    def get(self, i, device="cuda"):
        fut = self._futures.pop(i)
        pkg = fut.result()
        self._fill()
        return move_step_to_device(pkg, device)

    def __exit__(self, exc_type, exc, tb):
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None


def site(p, k, i):
    row = p.pool[k][i]
    idx = row["i"]
    if k == "gold":
        meta = p.gold[idx]
    elif k.startswith("sync"):
        meta = {"spatial_component_id": p.components.get(row["id"])}
    elif k == "ssl_sar":
        meta = p.ssl[idx[0]]
    elif k in p.pairs and isinstance(idx, int):
        meta = p.pairs[k][idx]
    else:
        meta = row
    groups = {
        (field, str(meta[field]))
        for field in (
            "geo_group",
            "spatial_component_id",
            "tile",
            "tile_id",
            "mgrs_tile",
        )
        if meta.get(field) is not None
    }
    groups.add(("coord", round(row["lon"], 3), round(row["lat"], 3)))
    return row["id"], groups

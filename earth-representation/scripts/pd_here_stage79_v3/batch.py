"""One row per student source, arbitrarily many target-band groups (+ optional Cross-JEPA support)."""

import random
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace as NS

import torch
import torch.nn.functional as F

from .data import (
    DEST,
    OUT,
    REFERENCES,
    matched,
    pack_one,
    params,
    read,
    sha,
    visible,
)
from .geometry import eligible, latent
from .physics import physical, natives


def scene(
    views, masks, metadata, stats, device, *, identity=False, cached=None, packed=None
):
    width = max(len(v.bands) for v in views)
    xs = []
    qs = []
    vs = []
    cs = []

    for v, q in zip(views, masks, strict=True):
        n = v.n
        a, b = (
            packed[id(v)]
            if packed is not None
            else (pack_one(v.x, n), pack_one(v.q, n))
        )
        c = b if q is v.q else pack_one(q, n)
        pad = width - len(v.bands)
        if pad:
            a = F.pad(a, (0, 0, 0, pad))
            b = F.pad(b, (0, 0, 0, pad))
            c = F.pad(c, (0, 0, 0, pad))
        xs.append(a)
        qs.append(b)
        vs.append(c)
        sc = params(v, q, stats)
        cs.append(sc + [[0.0, 1.0, 0.0]] * pad)

    return NS(
        x=torch.cat(xs).to(device),
        qa=torch.cat(qs).to(device),
        vis=torch.cat(vs).to(device),
        scale=torch.tensor(cs, dtype=torch.float32, device=device),
        raw=cached
        if cached is not None
        else physical(views, metadata, device, identity=identity),
    )


def _transfer_scene(s, device):
    s.x = s.x.to(device, non_blocking=True)
    s.qa = s.qa.to(device, non_blocking=True)
    s.vis = s.vis.to(device, non_blocking=True)
    s.scale = s.scale.to(device, non_blocking=True)

    s.raw = tuple(t.to(device, non_blocking=True) for t in s.raw)
    return s


def transfer(b, device="cuda"):
    if b.x.device.type == str(device):
        return b
    _transfer_scene(b, device)
    if hasattr(b, "xpair"):
        if hasattr(b.xpair, "full"):
            from .contrast20 import move_pair
        else:
            from .xjepa import move_pair
        move_pair(b.xpair, device)
    if hasattr(b, "own"):
        b.own, b.fold = b.own.to(device), b.fold.to(device)
    if hasattr(b, "paired"):
        b.paired = transfer(b.paired, device)
    if hasattr(b, "drop"):
        b.hole = b.hole.to(device)
        b.drop = b.drop.to(device)
    t = b.cross
    if t is not None:
        t.cell_ids = t.cell_ids.to(device)
        t.idx = t.idx.to(device, non_blocking=True)
        t.source = t.source.to(device, non_blocking=True)
        t.group = t.group.to(device, non_blocking=True)
        t.weight = t.weight.to(device, non_blocking=True)
        t.y = t.y.to(device, non_blocking=True)
        t.scale = t.scale.to(device, non_blocking=True)
        t.raw = tuple(x.to(device, non_blocking=True) for x in t.raw)
        t.mapping = [
            tuple(x.to(device, non_blocking=True) for x in m) for m in t.mapping
        ]
        t.dir_idx = t.dir_idx.to(device, non_blocking=True)
    lat = getattr(b, "latent", None)
    if lat is not None:
        _transfer_scene(lat.dst_scene, device)
        lat.src = lat.src.to(device)
        lat.registered = lat.registered.to(device)
        lat.maps = [tuple(x.to(device) for x in row) for row in lat.maps]
    return b


def bundle(
    d,
    rows,
    stats,
    seed=0,
    device="cuda",
    cross=True,
    cross_latent=False,
    pair_rows=None,
    training_pair=False,
):
    ids = [r[0] for r in rows]
    views = [d.get(i) for i in ids]
    masks, holes, drops = zip(*(visible(v, i, seed) for v, i in zip(views, ids)))
    identity = getattr(d, "use_ids", False)
    static = d.static(ids, device) if hasattr(d, "static") and not identity else None
    b = scene(
        views,
        masks,
        [d.obs[i] for i in ids],
        stats,
        device,
        identity=identity,
        cached=static,
        packed=getattr(d, "packed", None),
    )
    b.ids = ids
    b.hole = torch.cat([pack_one(h[None], v.n) for h, v in zip(holes, views)]).to(
        device
    )
    b.drop = torch.stack([F.pad(t, (0, b.x.size(2) - len(t))) for t in drops]).to(
        device
    )[:, None, :, None]
    b.cross = None
    b.matched = set()
    b.loaded = set()
    if not cross:
        return b
    if pair_rows is not None:
        if not pair_rows:
            raise ValueError("Unbalanced stream batch")
        if getattr(d, "contrast", False):
            from .contrast20 import pack

            b.xpair = pack(d, pair_rows, device)
            return b
        if getattr(d, "xjepa", False):
            from .xjepa import make_pair

            b.xpair = make_pair(d, pair_rows, device)
            return b
        b.paired = bundle(
            d, pair_rows, stats, None, device, True, cross_latent, training_pair=True
        )
        if len(set(a for a, _ in b.paired.loaded)) != len(pair_rows):
            raise ValueError("Empty or duplicate pair source")
        supported = b.paired.matched | set(
            getattr(getattr(b.paired, "latent", None), "keys", ())
        )
        if len({a for a, _ in supported}) != len(pair_rows):
            raise ValueError("Pair source has no usable supervision")
        return b
    own = []
    groups = []
    labels = []
    scales = []
    targets = []
    metadata = []
    index = []
    mappings = [[] for _ in range(3)]
    cell_ids = []
    masses = []
    values = []
    offset = 0
    owner = []
    cells = {}
    dir_keys = {}
    dir_ix = []
    b.latent = None
    latent_rows = []
    for i, (a, edges) in enumerate(rows):
        for dest, g in edges:
            if seed is not None or training_pair:
                from .geometry import protected

                x, y = d.obs[a], d.obs[dest]
                if (
                    protected(x["payload"], y["payload"])
                    or getattr(d, "exclude", False)
                    and not eligible(x, y, True)
                ):
                    continue
                if hasattr(d, "original") and (dest, g) not in {
                    (b0, k) for a0, b0, k in d.m["eligible"][x["site_id"]] if a0 == a
                }:
                    raise ValueError("Unregistered training pair")
            v = d.get(dest)
            b.loaded.add((a, dest))
            v_scales = None
            v_meta = d.obs[dest]
            if cross_latent:
                # Full effective source support (views[i].q) for cross-observation learning.
                maps = list(latent(views[i], v, views[i].q))
                if any(len(row[0]) for row in maps):
                    latent_rows.append((i, dest, v, maps))
            if v.unit == "dn":
                continue  # no reference in physical units
            src = views[i]
            if training_pair and hasattr(d, "site_fold"):
                # One intersection per pair, independent of the supervised channel.
                src = replace(src, q=src.q.all(0).expand_as(src.q))
                v = replace(v, q=v.q.all(0).expand_as(v.q))
            for j, c, y in matched(src, v, src.q, g):
                b.matched.add((a, dest))
                if v_scales is None:
                    v_scales = params(v, v.q, stats)
                if c not in cells:
                    if training_pair and hasattr(d, "site_fold"):
                        own.append(
                            F.pad(
                                c.read(src.x, 0, True),
                                (0, b.x.shape[2] - len(src.bands)),
                            )
                        )
                    cells[c] = offset
                    for lv, side in enumerate((28, 14, 7)):
                        rr, col, w = c._mapping(side, 0, False)
                        mappings[lv].append((rr + offset, col + i * side**2, w))
                    offset += c.size
                owner.append(torch.arange(c.size) + cells[c])
                index.append(torch.full((c.size,), len(groups), dtype=torch.long))
                groups.append([i, j])
                labels.append((a, dest, j, v.unit))
                did = dir_keys.setdefault((i, dest), len(dir_keys))
                dir_ix.append(did)
                scales.append(v_scales[j])
                targets.append(
                    replace(
                        v,
                        x=v.x[j : j + 1],
                        q=v.q[j : j + 1],
                        bands=(v.bands[j],),
                        native_bands=(v.band_native_m[j],),
                        **(
                            {"band_names": (v.band_names[j],)}
                            if hasattr(v, "band_names")
                            else {}
                        ),
                    )
                )
                metadata.append(
                    dict(v_meta, _band=j, _count=len(v.bands), _native=natives(v)[j])
                )
                cell_ids.append(
                    torch.nonzero(
                        c.remap.diff(prepend=c.remap.new_tensor([-1]))
                    ).flatten()
                )
                masses.append(c.weight)
                values.append(y)

    def cat(l):
        return torch.cat(l).to(device)

    if latent_rows:
        maps = []
        for lv, side in enumerate((14, 7)):
            chunks = []
            off = 0
            for did, (i, dest, v, data) in enumerate(latent_rows):
                ids, w, r, c, z = data[lv]
                chunks.append(
                    (
                        r + off,
                        c + i * side**2,
                        z,
                        ids + did * side**2,
                        w,
                        torch.full_like(ids, did),
                    )
                )
                off += len(ids)
            maps.append(tuple(cat(parts) for parts in zip(*chunks)))
        views_z = [r[2] for r in latent_rows]
        b.latent = NS(
            dst_scene=scene(
                views_z,
                [v.q for v in views_z],
                [d.obs[r[1]] for r in latent_rows],
                stats,
                device,
                identity=identity,
            ),
            registered=torch.arange(max(len(v.bands) for v in views_z), device=device)[
                None
            ]
            < torch.tensor([len(v.bands) for v in views_z], device=device)[:, None],
            maps=maps,
            src=torch.tensor([r[0] for r in latent_rows], device=device),
            keys=[(rows[ii][0], dest) for ii, dest, _, _ in latent_rows],
        )
    if groups:
        b.cross = NS(
            idx=torch.tensor(groups, device=device),
            labels=labels,
            dir_idx=torch.tensor(dir_ix, dtype=torch.long, device=device),
            n_dirs=len(dir_keys),
            source=cat(owner),
            group=cat(index),
            weight=cat(masses),
            cell_ids=cat(cell_ids),
            y=cat(values),
            count=offset,
            scale=torch.tensor(scales, dtype=torch.float32, device=device),
            raw=physical(targets, metadata, device, identity=identity),
            mapping=[tuple(cat(parts) for parts in zip(*m)) for m in mappings],
        )
    if own:
        b.own = cat(own)
        b.fold = torch.tensor(
            [d.site_fold[d.obs[k]["site_id"]] for k in ids], device=device
        )
    return b


def prefetch_batches(
    d,
    rows,
    stats,
    step_list,
    bs=20,
    cross_fn=None,
    cross_latent_fn=None,
    workers=6,
    pair_rows=None,
    device="cuda",
):
    """Single-stream low-RAM async CPU batch prefetch (strictly identical to `bundle`)."""
    ahead = max(4, workers + 1)

    def make(step_seed, row_idx):
        use_cross = True if cross_fn is None else bool(cross_fn(step_seed))
        use_lat = (
            False
            if cross_latent_fn is None
            else (use_cross and bool(cross_latent_fn(step_seed)))
        )
        return bundle(
            d,
            rows[row_idx * bs : (row_idx + 1) * bs],
            stats,
            step_seed,
            device="cpu",
            cross=use_cross,
            cross_latent=use_lat,
            pair_rows=pair_rows[step_seed]
            if use_cross and pair_rows is not None
            else None,
        )

    if workers <= 0:
        for step_seed, row_idx in step_list:
            yield step_seed, transfer(make(step_seed, row_idx), device)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        q = deque()
        for step_seed, row_idx in step_list:
            q.append((step_seed, pool.submit(make, step_seed, row_idx)))
            if len(q) >= ahead:
                s, fut = q.popleft()
                yield s, transfer(fut.result(), device)
        while q:
            s, fut = q.popleft()
            yield s, transfer(fut.result(), device)


def frozen():
    f = read(DEST / "availability.json")
    if f.get("version") != 20 or f["manifest"] != sha(OUT / "manifest.json"):
        raise ValueError("Availability check belongs to another split")
    return REFERENCES, set(f["empty"])


def allrows(d, bad, epoch=None):
    m = d.m
    sites = m["train"][:]
    if epoch is not None:
        random.Random(7900 + epoch).shuffle(sites)
    for s in sites:
        options = defaultdict(list)
        for a, b, g in m["eligible"][s]:
            if a not in bad and b not in bad:
                options[a].append((b, g))
        valid = [i for i in m["by"][s] if i not in bad]
        if epoch is None:
            for a in options or valid[:1]:
                yield a, options[a]
        else:
            choices = list(options) or valid
            random.Random("source:" + s).shuffle(choices)
            a = choices[epoch % len(choices)]
            es = options[a][:]
            random.Random(f"{epoch}:{s}").shuffle(es)
            yield (
                a,
                [
                    (y, g)
                    for y, g in es
                    if eligible(d.obs[a], d.obs[y], getattr(d, "exclude", False))
                ][:2],
            )

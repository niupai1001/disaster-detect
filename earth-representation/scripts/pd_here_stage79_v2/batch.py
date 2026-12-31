"""One row per student source, arbitrarily many target-band groups (+ optional Cross-JEPA support)."""

from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS
from dataclasses import replace
import random
import torch
import torch.nn.functional as F
from .data import (
    visible,
    params,
    params_both,
    pack_one,
    matched,
    Support,
    read,
    OUT,
    sha,
)
from .physics import physical


def scene(views, masks, metadata, stats, device):
    width = max(len(v.bands) for v in views)
    xs = []
    qs = []
    vs = []
    cs = []
    ls = []
    for v, q in zip(views, masks, strict=True):
        n = v.n
        a = pack_one(v.x, n)
        b = pack_one(v.q, n)
        c = b if q is v.q else pack_one(q, n)
        pad = width - len(v.bands)
        if pad:
            a = F.pad(a, (0, 0, 0, pad))
            b = F.pad(b, (0, 0, 0, pad))
            c = F.pad(c, (0, 0, 0, pad))
        xs.append(a)
        qs.append(b)
        vs.append(c)
        sc, lsc = params_both(v, q, stats)
        cs.append(sc + [[0.0, 1.0, 1.0, 1.0]] * pad)
        ls.append(lsc + [[0.0, 1.0]] * pad)
    return NS(
        x=torch.cat(xs).to(device),
        qa=torch.cat(qs).to(device),
        vis=torch.cat(vs).to(device),
        scale=torch.tensor(cs, dtype=torch.float32, device=device),
        lin_scale=torch.tensor(ls, dtype=torch.float32, device=device),
        raw=physical(views, metadata, device),
    )


def _transfer_scene(s, device):
    s.x = s.x.to(device, non_blocking=True)
    s.qa = s.qa.to(device, non_blocking=True)
    s.vis = s.vis.to(device, non_blocking=True)
    s.scale = s.scale.to(device, non_blocking=True)
    s.lin_scale = s.lin_scale.to(device, non_blocking=True)
    s.raw = tuple(t.to(device, non_blocking=True) for t in s.raw)
    return s


def transfer(b, device="cuda"):
    if b.x.device.type == str(device):
        return b
    _transfer_scene(b, device)
    t = b.cross
    if t is not None:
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
        lat = getattr(t, "latent", None)
        if lat is not None:
            _transfer_scene(lat.dst_scene, device)
            lat.dir_src = lat.dir_src.to(device, non_blocking=True)
            lat.dir_dst = lat.dir_dst.to(device, non_blocking=True)
            lat.group = lat.group.to(device, non_blocking=True)
            lat.weight = lat.weight.to(device, non_blocking=True)
            lat.group_dst_band = lat.group_dst_band.to(device, non_blocking=True)
            lat.src_map = [
                tuple(x.to(device, non_blocking=True) for x in m) for m in lat.src_map
            ]
            lat.dst_map = [
                tuple(x.to(device, non_blocking=True) for x in m) for m in lat.dst_map
            ]
    return b


def bundle(d, rows, stats, seed=0, device="cuda", cross=True, cross_latent=False):
    ids = [r[0] for r in rows]
    views = [d.get(i) for i in ids]
    masks = [visible(v, i, seed) for v, i in zip(views, ids)]
    b = scene(views, masks, [d.obs[i] for i in ids], stats, device)
    b.ids = ids
    b.cross = None
    b.matched = set()
    b.loaded = set()
    if not cross:
        return b
    groups = []
    labels = []
    scales = []
    targets = []
    metadata = []
    index = []
    mappings = [[] for _ in range(3)]
    masses = []
    values = []
    offset = 0
    owner = []
    cells = {}
    dir_keys = {}
    dir_ix = []
    # Optional Cross-JEPA observation-level latent alignment structures
    dst_id_map = {}
    dst_views = []
    dst_metas = []
    dir_info = {}  # dir_id -> (src_i, dst_k, v, grid, set_of_cells)
    group_dst_band = []

    for i, (a, edges) in enumerate(rows):
        for dest, g in edges:
            v = d.get(dest)
            b.loaded.add((a, dest))
            v_scales = None
            v_meta = d.obs[dest]
            for j, c, y in matched(views[i], v, masks[i], g):
                b.matched.add((a, dest))
                if v_scales is None:
                    v_scales = params(v, v.q, stats)
                if c not in cells:
                    cells[c] = offset
                    for lv, side in enumerate((28, 14, 7)):
                        rr, col, w = c._mapping(side, 0, False)
                        mappings[lv].append((rr + offset, col + i * side**2, w))
                    offset += c.size
                owner.append(torch.arange(c.size) + cells[c])
                index.append(torch.full((c.size,), len(groups), dtype=torch.long))
                groups.append([i, j])
                labels.append((a, dest, j, v.unit))
                did = dir_keys.setdefault((a, dest), len(dir_keys))
                dir_ix.append(did)
                scales.append(v_scales[j])
                targets.append(
                    replace(v, bands=(v.bands[j],), native_bands=(v.band_native_m[j],))
                )
                metadata.append(v_meta)
                masses.append(c.weight)
                values.append(y)
                if cross_latent:
                    if dest not in dst_id_map:
                        dst_id_map[dest] = len(dst_views)
                        dst_views.append(v)
                        dst_metas.append(v_meta)
                    dk = dst_id_map[dest]
                    group_dst_band.append([dk, j])
                    if did not in dir_info:
                        dir_info[did] = (i, dk, v, g, [c])
                    elif c not in dir_info[did][4]:
                        dir_info[did][4].append(c)
    if groups:

        def cat(l):
            return torch.cat(l).to(device)

        latent_obj = None
        if cross_latent and dir_info:
            lat_src_maps = [[], []]
            lat_dst_maps = [[], []]
            lat_groups = []
            lat_weights = []
            dir_src = []
            dir_dst = []
            lat_offset = 0
            for did in range(len(dir_keys)):
                src_i, dk, v, g, c_list = dir_info[did]
                dir_src.append(src_i)
                dir_dst.append(dk)
                if len(c_list) == 1:
                    c_lat = c_list[0]
                else:
                    step = max(
                        float(g),
                        *views[src_i].band_native_m,
                        *v.band_native_m,
                        views[src_i].pitch,
                        v.pitch,
                    )
                    c_lat = Support(
                        views[src_i],
                        v,
                        views[src_i].q.any(0),
                        v.q.any(0),
                        masks[src_i].any(0),
                        step,
                    )
                    if not c_lat.size:
                        c_lat = c_list[0]
                for lv_i, side in enumerate((14, 7)):
                    rs, cs, ws = c_lat._mapping(side, 0, False)
                    rt, ct, wt = c_lat._mapping(side, 1, False)
                    lat_src_maps[lv_i].append((rs + lat_offset, cs + src_i * side**2, ws))
                    lat_dst_maps[lv_i].append((rt + lat_offset, ct + dk * side**2, wt))
                lat_groups.append(torch.full((c_lat.size,), did, dtype=torch.long))
                lat_weights.append(c_lat.weight)
                lat_offset += c_lat.size
            latent_obj = NS(
                dst_scene=scene(
                    dst_views, [v.q for v in dst_views], dst_metas, stats, device
                ),
                dir_src=torch.tensor(dir_src, dtype=torch.long, device=device),
                dir_dst=torch.tensor(dir_dst, dtype=torch.long, device=device),
                group=cat(lat_groups),
                weight=cat(lat_weights),
                count=lat_offset,
                group_dst_band=torch.tensor(
                    group_dst_band, dtype=torch.long, device=device
                ),
                src_map=[tuple(cat(parts) for parts in zip(*m)) for m in lat_src_maps],
                dst_map=[tuple(cat(parts) for parts in zip(*m)) for m in lat_dst_maps],
            )

        b.cross = NS(
            idx=torch.tensor(groups, device=device),
            labels=labels,
            dir_idx=torch.tensor(dir_ix, dtype=torch.long, device=device),
            n_dirs=len(dir_keys),
            source=cat(owner),
            group=cat(index),
            weight=cat(masses),
            y=cat(values),
            count=offset,
            scale=torch.tensor(scales, dtype=torch.float32, device=device),
            raw=physical(targets, metadata, device),
            mapping=[tuple(cat(parts) for parts in zip(*m)) for m in mappings],
            latent=latent_obj,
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
    workers=4,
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
    f = read(OUT / "stats.json")
    assert f["manifest"] == sha(OUT / "manifest.json") and not f["empty_sites"]
    assert all("empty support" in v for v in f["failures"].values())
    return f["stats"], set(f["failures"])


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
            yield a, es[:2]

"""One masked student source per group, reused by all its observation queries."""

from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import torch
from pd_here_stage75.batch import Records, grid, metadata, move, physical_grid, stable
from pd_here_stage75.batch import prepare as original_prepare


def prepare(views, seed, full=False):
    b = original_prepare(views, seed, full=full)
    if not full:
        # A three-channel subset of an unidentified VHR layout cannot be certified non-RGB.
        for k, v in enumerate(views):
            n = int(b.visible[k].any((0, 2)).sum())
            if not n or (n == 3 and not v.bands[0].physics.center.summary):
                b.visible[k] = b.q[k]
                b.visible[k, ::2] = False
    return b


def pack(data, rows, seed, latent=True, full=False):
    views = [
        data.get(i, seed % 2 if data.obs[i]["payload"] == "ASTER_VNIR_TIR" else 0)
        for i, _ in rows
    ]
    b = prepare(views, seed, full=full)
    b.available = b.visible.any((1, 3))
    b.source_ids = [i for i, _ in rows]
    targets = [(i, a, t, r) for i, (a, ts) in enumerate(rows) for t, r in ts]
    if not targets:
        return b, None
    idx = torch.tensor([i for i, *_ in targets])
    src = SimpleNamespace(
        views=[views[i] for i, *_ in targets],
        layouts=[b.layouts[i] for i, *_ in targets],
        q=b.q[idx],
        visible=b.visible[idx],
        meta_c=b.meta_c[idx],
    )
    dst = prepare([data.get(t) for _, _, t, _ in targets], 0, full=True)
    metadata(src, dst)
    src.available = src.visible.any((1, 3))
    dst.available = dst.q.any((1, 3))
    for j, v in enumerate((src, dst)):
        v.ids = torch.tensor(
            [data.names.index(data.obs[z[j + 1]]["payload"]) * 16 for z in targets]
        )[:, None] + torch.arange(len(v.layouts[0]))
    records = {k: Records(k) for k in (-1, 2, 3)}
    uncertain = []
    for i, (a, v) in enumerate(zip(src.views, dst.views, strict=True)):
        _, source, goal, rid = targets[i]
        g = data.by_site[data.obs[source]["site_id"]]
        edge = g["edges"][rid]
        r = data.rel[rid]
        assert (
            edge[-1] == "replay"
            and edge[3][int(r["obs_a"] != source)]
            and {source, goal} == {r["obs_a"], r["obs_b"]}
        )
        assert v.unit != "dn" and a.date and v.date
        days = abs(float(src.dt[i, 0]) * 365.2425)
        uncertain.append(a.unit != v.unit or days >= 29.999)
        aq = a.q.any(0)
        step = physical_grid(a, v, True)[1]
        buckets = defaultdict(list)
        for j, q in enumerate(v.q):
            buckets[q.numpy().tobytes()].append(j)
        for bands in buckets.values():
            c = grid(True, a, v, aq, v.q[bands[0]], step)
            if c.size:
                records[-1].add(c, i, bands, c.read(v.x, 1, True))
        if latent and days <= 7.001 and max(a.window, v.window) <= 7:
            for lv in (2, 3):
                if not edge[lv + 2]:
                    continue
                c = grid(True, a, v, aq, v.q.any(0), max(a.pitch, v.pitch) * (4 << lv))
                keep = stable(c, a, v)
                if keep is not False and keep.any():
                    records[lv].add(c, i, [0], None, keep)
    src.q = src.visible = torch.empty(0)
    return b, SimpleNamespace(
        src=src,
        dst=dst,
        targets=targets,
        index=idx,
        uncertain=torch.tensor(uncertain),
        records={k: r.finish() for k, r in records.items() if r.count},
    )


def transfer(pkg, device="cuda"):
    b, pair = pkg
    move(b, device)
    if pair:
        for v in (pair.src, pair.dst):
            move(v, device)
        pair.index = pair.index.to(device)
        pair.uncertain = pair.uncertain.to(device)
        for rec in pair.records.values():
            rec.move(device)
    return b, pair


def batches(data, plan, epoch, workers, bs=20, start=0, end=None, latent=True):
    with ThreadPoolExecutor(workers) as pool:
        queue = deque()
        for i in range(start, end if end is not None else len(plan) // bs):
            queue.append(
                pool.submit(
                    pack,
                    data,
                    plan[i * bs : (i + 1) * bs],
                    epoch * 10000 + i + 76000,
                    latent,
                )
            )
            if len(queue) >= 2 * workers + 1:
                yield transfer(queue.popleft().result())
        while queue:
            yield transfer(queue.popleft().result())

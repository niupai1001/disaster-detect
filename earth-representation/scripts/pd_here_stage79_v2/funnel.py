"""Full edge census: one fixed masked realization per training source."""

from collections import defaultdict, Counter
import torch
from .data import Inputs, OUT, save, sha
from .batch import allrows, frozen, bundle
from .model import Model, cross_loss, means
from .split_rules import protected


def setup(input_mode="dual", backbone="swin_base", cross_f_weight=0.0):
    torch.manual_seed(73)
    return (
        Model(
            True,
            input_mode=input_mode,
            backbone=backbone,
            cross_f_weight=cross_f_weight,
        )
        .cuda()
        .eval()
    )


def checksums():
    from pathlib import Path

    return {
        f: sha(Path(__file__).parent / f)
        for f in (
            "model.py",
            "physics.py",
            "batch.py",
            "data.py",
            "split_rules.py",
            "funnel.py",
        )
    }


@torch.no_grad()
def census():
    d = Inputs()
    m = d.m
    stats, bad = frozen()
    net = setup()
    assert torch.cuda.device_count() == 1
    report = defaultdict(lambda: [0] * 6)

    def label(a, b):
        return d.obs[a]["payload"] + "->" + d.obs[b]["payload"]

    for s in m["train"]:
        for a, b, ok, g, reason in m["edges"].get(s, []):
            report[label(a, b)][0] += 1
            if ok and not protected(*label(a, b).split("->")):
                assert [a, b, g] in m["eligible"][s]
        for a, b, g in m["eligible"][s]:
            assert not protected(*label(a, b).split("->"))
            report[label(a, b)][1] += 1
    rows = list(allrows(d, bad))
    maxerr = 0.0
    sources = 0
    for start in range(0, len(rows), 8):
        pack = rows[start : start + 8]
        b = bundle(d, pack, stats, 0)
        for a, y in b.loaded:
            report[label(a, y)][2] += 1
        for a, y in b.matched:
            report[label(a, y)][3] += 1
        t = b.cross
        if t is None:
            continue
        levels, src = net.encoder(b)
        bg, loc = net.cross(b, levels, src)
        u, v, active = cross_loss(t, bg, loc)
        assert torch.isfinite(u + v).all()
        maxerr = max(maxerr, float((means(t, loc) / t.scale[:, 3]).abs().max()))
        accepted = {(a, y) for a, y, *_ in t.labels}
        local = {(a, y) for (a, y, *_), good in zip(t.labels, active.tolist()) if good}
        for a, y in accepted:
            report[label(a, y)][4] += 1
        for a, y in local:
            report[label(a, y)][5] += 1
        sources += len(pack)
        if start % 800 == 0:
            print(start, len(rows), maxerr, flush=True)
    for v in report.values():
        assert v == sorted(v, reverse=True)
    obj = dict(
        audit=m["audit"],
        stats_sha=sha(OUT / "stats.json"),
        code=checksums(),
        columns=["indexed", "eligible", "loaded", "matched", "loss", "local"],
        by_direction=report,
        total=list(map(sum, zip(*report.values()))),
        max_scaled_center_error=maxerr,
        masked_seed=0,
        rows=len(rows),
        updates=0,
    )
    save(OUT / "funnel.json", obj)
    print(obj["total"], maxerr)

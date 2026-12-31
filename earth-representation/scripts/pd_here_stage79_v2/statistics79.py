"""Train-only robust statistics. Deterministic stratified pixel samples."""

import numpy as np
from collections import defaultdict, Counter
from .data import Inputs, OUT, keys, robust, visible, matched, sha, save


def collect():
    d = Inputs()
    m = d.m
    samples = defaultdict(list)
    bg = defaultdict(list)
    loc = defaultdict(list)
    failures = {}
    empty = []
    loaded = 0
    for n, s in enumerate(m["train"]):
        views = {}
        for i in m["by"][s]:
            try:
                v = d.get(i)
            except Exception as e:
                failures[i] = repr(e)
                continue
            views[i] = v
            loaded += 1
            if v.unit == "dn":
                continue
            for j, b in enumerate(v.bands):
                x = v.x[j].numpy()[v.q[j].numpy()]
                if len(x):
                    t = x[np.linspace(0, len(x) - 1, min(256, len(x)), dtype=int)]
                    for k in keys(b):
                        samples[k].append(t)
        if not views:
            empty.append(s)
        # One real visible-support target per ordered source and target measurement type
        # per site, preventing long time series from dominating the scale.
        used = set()
        for a, b, g in m["eligible"][s]:
            if a not in views or b not in views:
                continue
            token = (d.obs[a]["payload"], d.obs[b]["payload"])
            if token in used:
                continue
            for j, c, y in matched(views[a], views[b], visible(views[a], a, 0), g):
                used.add(token)
                mu = (y * c.weight).sum() / c.weight.sum()
                for k in keys(views[b].bands[j]):
                    bg[k].append(float(mu))
                    if len(y) > 1:
                        loc[k].append((y - mu).numpy())
        if n % 500 == 499:
            print(n + 1, loaded, len(failures), flush=True)
    table = {}
    support = {}
    for k, xs in sorted(samples.items(), key=lambda kv: kv[0].count("|")):
        root = k.split("|")[0]
        parent = k.rsplit("|", 1)[0]
        vals = np.concatenate(xs)
        c, z = robust(vals)
        if root in ("reflectance", "gamma0"):
            c = 0.0
            z = (
                table[root][1]
                if root in table
                else max(float(np.quantile(np.abs(vals), 0.75)), 1e-6)
            )
        elif k != root and len(xs) < 32:
            c, z = table[parent][:2]

        def scale(values, slot):
            if len(values) < 16 and k != root:
                return table[parent][slot]
            return (
                max(
                    0.01 * z, robust(values if slot == 2 else np.concatenate(values))[1]
                )
                if len(values)
                else z
            )

        table[k] = [c, z, scale(bg[k], 2), scale(loc[k], 3)]
        support[k] = [len(xs), len(bg[k]), len(loc[k])]
    report = dict(
        manifest=sha(OUT / "manifest.json"),
        stats=table,
        support=support,
        loaded=loaded,
        failures=failures,
        empty_sites=empty,
    )
    save(OUT / "stats.json", report)
    print(
        {k: v for k, v in table.items() if "|" not in k},
        len(empty),
        Counter(failures.values()).most_common(5),
    )

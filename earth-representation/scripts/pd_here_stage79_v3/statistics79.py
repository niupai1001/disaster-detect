"""Locked train-only medians and scaled MADs. No fitting on evaluation data."""

from collections import defaultdict
import numpy as np
from .data import Inputs, OUT, DEST, keys, read, save, sha


def collect():
    d = Inputs(cache_size=128)
    m = d.m
    old = read(OUT / "stats.json")
    assert old["manifest"] == sha(OUT / "manifest.json")
    assert len(set(m["train"])) == 3000 and not set(m["train"]).intersection(
        m["h1"] + m["fit"]
    )
    samples = defaultdict(list)
    loaded = 0
    for n, site in enumerate(m["train"]):
        for i in m["by"][site]:
            if i in old["failures"]:
                continue
            v = d.get(i)
            loaded += 1
            if v.unit == "dn":
                continue
            for j, band in enumerate(v.bands):
                x = v.x[j].numpy()[v.q[j].numpy()]
                if len(x):
                    z = x[np.linspace(0, len(x) - 1, min(256, len(x)), dtype=int)]
                    assert np.isfinite(z).all()
                    for k in keys(band):
                        samples[k].append(z)
        if n % 500 == 499:
            print(n + 1, loaded, flush=True)
    assert loaded == old["loaded"] and samples.keys() == old["stats"].keys()
    table = {}
    for k, arr in samples.items():
        x = np.concatenate(arr).astype("d")
        c = float(np.median(x))
        s = max(1.4826 * float(np.median(np.abs(x - c))), 1e-6)
        table[k] = [c, s, *old["stats"][k][2:]]
    out = DEST / "stats_v3.json"
    report = dict(
        old,
        stats=table,
        base=sha(OUT / "stats.json"),
        method="median, 1.4826 MAD floor 1e-6, up to 256 valid equispaced samples per training view-band",
        train_sites=3000,
    )
    if out.exists():
        assert read(out) == report
    else:
        save(out, report)
    print(sha(out), {k: t for k, t in table.items() if "|" not in k})

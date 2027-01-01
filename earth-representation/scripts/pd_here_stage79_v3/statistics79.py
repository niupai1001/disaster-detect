"""Freeze availability only. No pixel statistics enter the measurement contract."""

from .data import DEST, OUT, Inputs, save, sha


def collect():
    DEST.mkdir(parents=True, exist_ok=True)
    d = Inputs(cache_size=128)
    m = d.m
    if set(m["train"]) & set(m["fit"] + m["h1"]):
        raise ValueError("Training site intersects evaluation")
    bad = []
    grid = {}
    for site in m["train"]:
        ids = m["by"][site]
        empty = []
        for i in ids:
            try:
                v = d.get(i)
                grid[i] = [int(v.n), float(v.q.any(0).sum()) / 224**2]
            except ValueError as exc:
                if "empty support" not in str(exc):
                    raise
                empty.append(i)
        if len(empty) == len(ids):
            raise ValueError(f"No available observation for {site}")
        bad.extend(empty)
    save(
        DEST / "availability.json",
        {
            "version": 16,
            "manifest": sha(OUT / "manifest.json"),
            "empty": sorted(bad),
            "grid": grid,
        },
    )

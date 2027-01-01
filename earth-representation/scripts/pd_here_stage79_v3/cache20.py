"""Publish immutable lookup tables before starting CPU prefetch threads."""

from types import MappingProxyType

import torch
from torch.nn.utils.rnn import pad_sequence

from .data import pack_one
from .physics import physical
from .support19 import support


def preheat(d, grid, edges):
    train = set(d.m["train"])
    views = {}
    raw = {}
    packed = {}
    for k in sorted(grid):
        if d.obs[k]["site_id"] not in train:
            continue
        x = d.get(k)
        views[k] = x
        raw[k] = tuple(t[0] for t in physical([x], [d.obs[k]], "cpu"))
        packed[id(x)] = (pack_one(x.x, x.n), pack_one(x.q, x.n))
    geometry = {}
    for i, j in sorted(edges):
        a, b = sorted((i, j))
        if (a, b) not in geometry:
            geometry[a, b] = support(views[a], views[b])
            assert geometry[a, b] is not None

    def static(ids, device):
        return tuple(
            (
                torch.stack(list(t))
                if j == 2
                else pad_sequence(list(t), batch_first=True)
            ).to(device)
            for j, t in enumerate(zip(*(raw[k] for k in ids)))
        )

    if hasattr(d, "_v2_cache"):
        d._v2_cache.clear()
    d.static = static
    d.get = MappingProxyType(views).__getitem__
    d.packed = MappingProxyType(packed)
    d.geometry = MappingProxyType(geometry)
    d.edges = frozenset(edges)
    return dict(observations=len(views), arrows=len(edges), geometry=len(geometry))

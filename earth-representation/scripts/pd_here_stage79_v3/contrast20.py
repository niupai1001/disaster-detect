"""Shared region contrast protocol. Queue mutation is explicit, outside forward."""

import math
from collections import Counter
from copy import deepcopy
from types import SimpleNamespace as NS

import torch
import torch.nn.functional as F
from torch import nn

from .batch import _transfer_scene, scene
from .data import REFERENCES
from .geometry import days
from .model import Model, area_read
from .support19 import legal, support
from .xjepa import Joint19


def pack(d, pairs, device="cpu", directed=False):
    ids = []
    maps = []
    dirs = []
    arrows = []
    rel = []
    for i, j in pairs:
        assert legal(d.obs[i], d.obs[j]) and (directed or (i, j) in d.edges)
        a, b = sorted((i, j))
        m = d.geometry[a, b] if hasattr(d, "geometry") else support(d.get(a), d.get(b))
        assert m and m["neff"] >= 4

        def tensor(x, dtype=torch.long):
            return torch.as_tensor(x, dtype=dtype, device=device)

        s = len(ids)
        ids.extend([i, j])
        c = s + int(m["a_coarse"] != (a == i))
        maps.append(
            (
                c,
                m["coarse"],
                m["fine"],
                [
                    tensor(m["ids"]),
                    tensor(m["row"]),
                    tensor(m["col"]),
                    tensor(m["weights"], torch.float),
                    tensor(m["pi"], torch.float),
                ],
            )
        )
        for l, r in [(s, s + 1), (s + 1, s)]:
            x, y = ids[l], ids[r]
            if l != s and (directed or (x, y) not in d.edges):
                continue
            src, dst = d.obs[x], d.obs[y]
            dirs.append(src["payload"] + "->" + dst["payload"])
            arrows.append(
                (
                    l,
                    r,
                    (dst["payload"], m["coarse"] if r == c else m["fine"]),
                    dst["site_id"],
                    dst.get("parent_product") or y,
                    src.get("parent_product") or x,
                )
            )
            rel.append(
                [
                    math.log(d.get(y).pitch / d.get(x).pitch),
                    math.asinh(days(src, dst) / 7.0),
                ]
            )
    vs = [d.get(i) for i in ids]
    full = scene(
        vs,
        [x.q for x in vs],
        [d.obs[i] for i in ids],
        REFERENCES,
        device,
        cached=d.static(ids, device) if hasattr(d, "static") else None,
        packed=getattr(d, "packed", None),
    )
    return NS(
        full=full,
        maps=maps,
        arrows=arrows,
        dirs=dirs,
        coverage=dict(Counter(dirs)),
        rel=torch.tensor(rel, device=device),
    )


def move_pair(b, device):
    _transfer_scene(b.full, device)
    b.rel = b.rel.to(device)
    b.maps = [(c, u, v, [t.to(device) for t in fields]) for c, u, v, fields in b.maps]


class FIFO:
    def __init__(self):
        self.data = {}

    def push(self, items):
        for bucket, site, parent, k in items:
            n = len(k)
            z = k.detach()[:: max(1, n // 4)][:4].clone()
            meta = [(site, parent)] * len(z)
            if bucket in self.data:
                prev, old = self.data[bucket]
                z = torch.cat([prev, z])
                meta = old + meta
            self.data[bucket] = (z[-256:].contiguous(), meta[-256:])

    def negatives(self, bucket, site, parent, src):
        if bucket not in self.data:
            return None
        z, meta = self.data[bucket]
        ix = [
            i for i, (s, p) in enumerate(meta) if s != site and p not in (parent, src)
        ]
        return z[ix] if ix else None

    def restore(self, state, device):
        self.data = {k: (x.to(device), m) for k, (x, m) in state.items()}


def contrast(q, k, bank, pi):
    scores = q @ k.T
    n = len(q)
    pos = scores.diagonal()
    intra = (scores / 0.1).masked_fill(
        torch.eye(n, dtype=torch.bool, device=q.device), -torch.inf
    )
    neg = intra.logsumexp(-1)
    if bank is not None:
        remote = (q @ bank.T / 0.1).logsumexp(-1) + math.log((n - 1) / len(bank))
        neg = torch.logaddexp(neg, remote) - math.log(2)
    return pi @ F.softplus(neg - pos / 0.1)


class Projection(nn.Module):
    def __init__(self, widths):
        super().__init__()
        self.input = nn.ModuleList(nn.Linear(w, 256) for w in widths)
        self.out = nn.Linear(256, 256)

    def forward(self, x, level):
        return self.out(F.gelu(self.input[level](x.float())))


class Head(nn.Module):
    def __init__(self, widths, route):
        super().__init__()
        self.g = Projection(widths)
        if route == "route_a":
            self.psi = nn.Sequential(
                nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 128)
            )
            self.phi = nn.Sequential(
                nn.Linear(258, 128), nn.SiLU(), nn.Linear(128, 256)
            )
            self.out = nn.Linear(256, 256, bias=False)

    def mod(self, d, qa, b, swap):
        mask = qa.any((1, 3))
        p = (self.psi(d * 0.125) * mask[..., None]).sum(1) / mask.sum(
            1, keepdim=True
        ).clamp_min(1)
        a = p[[i[0] for i in b.arrows]]
        t = p[[i[1] for i in b.arrows]]
        rel = b.rel
        if swap is not None:
            t, rel = t[swap], rel[swap]
        return 1 + self.phi(torch.cat((a, t - a, rel), -1)).tanh()


class Joint20(Joint19):
    def __init__(self, route, pretrained=True):
        Model.__init__(self, pretrained, "phys", "base", "single")
        assert route in ("route_a", "route_b", "u")
        self.route = route
        self.cross_latent = None
        with torch.random.fork_rng(devices=[]):
            self.predictor = Head(self.encoder.widths, route)
        self.g_ema = (
            deepcopy(self.predictor.g).requires_grad_(False)
            if route == "route_a"
            else None
        )
        self.queue = FIFO()
        self.pending = []

    @torch.no_grad()
    def advance(self, momentum):
        self.queue.push(self.pending)
        self.pending = []
        if self.g_ema is not None:
            torch._foreach_lerp_(
                list(self.g_ema.parameters()),
                list(self.predictor.g.parameters()),
                momentum,
            )

    def pair_loss(self, b, accel=None, diagnostic=None, swap=None):
        if accel:
            h, d = self.encoder.tokens(b.full, True)
            levels = accel.student_backbone(h, slot=1)
        else:
            levels, d = self.encoder(b.full, True)
        if self.g_ema is not None:
            with torch.no_grad():
                teacher = (
                    accel.teacher_backbone(self.teacher.tokens(b.full, True)[0])
                    if accel
                    else self.teacher(b.full, True)[0]
                )
            mod = self.predictor.mod(d, b.full.qa, b, swap)

        def project(z, g):
            out = {}
            for c, u, v, (ids, row, col, w, pi) in b.maps:
                out[c] = (g(z[u][c, ids], u), pi)
                f = c ^ 1
                out[f] = (g(area_read(z[v][f : f + 1], (row, col, w), len(ids)), v), pi)
            return out

        src = project(levels, self.predictor.g)
        dst = src if self.g_ema is None else project(teacher, self.g_ema)
        terms = []
        self.pending = []
        for n, (i, j, bucket, site, parent, other) in enumerate(b.arrows):
            q, pi = src[i]
            if self.g_ema is not None:
                q = self.predictor.out(F.gelu(q) * mod[n])
            q = F.normalize(q, dim=-1)
            k = F.normalize(dst[j][0], dim=-1)
            bank = self.queue.negatives(bucket, site, parent, other)
            loss = contrast(q, k, bank, pi)
            terms.append(loss)
            self.pending.append((bucket, site, parent, k.detach()))
            if diagnostic is not None:
                diagnostic.append((q, k, bank, pi))
        return torch.stack(terms) + sum(h[0, 0, 0] * 0 for h in levels)

"""Stage 73C. Sampling and training-only response changes, no new inference heads."""

import math
import random
from copy import deepcopy
from functools import lru_cache
from itertools import product

import torch
import torch.nn.functional as F
from pd_here_stage68.data import Band
from pd_here_stage72.batch import _is_exact_rgb, _wavelength_um
from pd_here_stage73.batch import StepPrefetcher, build_step_cpu
from pd_here_stage73.entry import metadata, physical
from pd_here_stage73.geometry import grid, integrate, project, relation
from pd_here_stage73.objective import (
    _batched_response_groups,
    read,
    robust,
    time_features,
)
from pd_here_stage73b import QUALIFIED_RHO_K, Predictor73B


def optical_layouts(p):
    return {
        tuple(
            Band(b, "dn" if domain.endswith("_dn") else "reflectance")
            for b in p.opt.bands[key]
        )
        for key, domain in p.single.items()
    }


class Predictor73C(Predictor73B):
    def __init__(self, p, entry_ref, decouple, enable_rho, **kwargs):
        # Reserve the same RNG draws before initializing all shared heads.
        super().__init__(enable_rho=True, **kwargs)
        if not enable_rho:
            self.rho = None
            self.enable_rho = False
        if entry_ref == "fixed":
            codes = sorted(
                {
                    tuple(physical(b)[:12])
                    for row in optical_layouts(p)
                    for b in row
                    if any(physical(b)[:12])
                }
            )
            for enc in (self.encoder, self.teacher):
                enc.config["entry_ref"] = "fixed"
                enc.entry.enable_fixed()
                enc.entry.e0.copy_(torch.tensor(codes, dtype=torch.float64).mean(0))
        self.cursor = Cursor(p)
        self.decouple = decouple
        self.recipe = (
            entry_ref,
            decouple,
            enable_rho,
            self.enable_y,
            kwargs.get("enable_reinject", False),
        )


@lru_cache(512)
def wavelengths(bands):
    return tuple(map(_wavelength_um, bands))


def sample_view(bands, avail, rng):
    wl = wavelengths(tuple(bands))

    def rgb(ids):
        return _is_exact_rgb([wl[j] for j in ids])

    m = len(avail)
    masked = rng.random() >= 0.25
    keep = list(avail)
    if masked:
        sparse = rng.random() < 0.2
        if sparse and m >= 4:
            n = min(m - 1, rng.choice((3, 4)))
            nir = [j for j in avail if 0.76 <= wl[j] <= 0.95]
            other = [j for j in avail if j not in nir]
            with_nir = bool(nir) and (len(other) < n or rng.random() < 0.5)
            for _ in range(32):
                if with_nir:
                    first = rng.choice(nir)
                    keep = [first] + rng.sample([j for j in avail if j != first], n - 1)
                else:
                    keep = rng.sample(other, n)
                if not rgb(keep):
                    break
            if rgb(keep) and nir:
                keep[-1] = rng.choice(nir)
            masked = rng.random() < 0.5
        else:
            keep = rng.sample(avail, m - rng.randint(0, int(0.4 * m)))
    if rgb(keep):
        rest = sorted(set(avail) - set(keep))
        if rest:
            keep.append(rest[0])
        else:
            keep.pop()
        masked = True
    return keep, masked


@lru_cache(128)
def permutation(key, n, epoch):
    ids = list(range(n))
    random.Random(f"73c:{key}:{epoch}").shuffle(ids)
    return ids


def pool_for(p, i):
    keys = sorted(p.pool)
    if i % 2:
        return None
    return keys[(i // 4 + (4 if i % 4 else 0)) % len(keys)]


class Cursor:
    """A second stream for warmup/extra solo rows cannot consume supervised rows."""

    def __init__(self, p):
        self.sizes = {k: len(v) for k, v in p.pool.items()}
        self.counts = {}
        self.seen = {k: set() for k in p.pool}

    def draw(self, i, key, n):
        if key is None:
            return None
        supervised = i >= 545 and i % 4 == 0
        stream = key if supervised else "extra:" + key
        start = self.counts.get(stream, 0)
        size = self.sizes[key]
        ids = [
            permutation(stream, size, j // size)[j % size]
            for j in range(start, start + n)
        ]
        self.counts[stream] = start + n
        if supervised:
            self.seen[key].update(ids)
        return ids

    def coverage(self):
        return {
            k: {
                "unique": len(rows),
                "size": self.sizes[k],
                "fraction": len(rows) / self.sizes[k],
            }
            for k, rows in self.seen.items()
        }


class Prefetch(StepPrefetcher):
    def __init__(self, *args, cursor, decouple, **kwargs):
        super().__init__(*args, **kwargs)
        self.live = cursor
        self.future = deepcopy(cursor)
        self.pending = {}
        self.sampler = sample_view if decouple else None

    def get(self, i, device="cuda"):
        pkg = super().get(i, device)
        k, ids = self.pending.pop(i)
        if self.live.draw(i, k, self.pairs) != ids:
            raise RuntimeError("prefetch order drift")
        return pkg

    def _fill(self):
        while self._cursor < len(self.spec) and len(self._futures) < self.ahead:
            i, k = self.spec[self._cursor]
            ids = self.future.draw(i, k, self.pairs)
            self.pending[i] = (k, ids)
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
                ids,
                self.sampler,
            )
            self._cursor += 1


def rho_pairs(ia, ib, step, row):
    pairs = list(product(ia, ib))
    if not pairs:
        return []
    # Eight stratified positions per revisit, rotate across every Cartesian pair.
    n = len(pairs)
    order = permutation("rho", n, 0)
    offset = (step // 32 + row) * 8
    return [pairs[order[(offset + j) % n]] for j in range(min(n, 8))]


def _local_rho_pair(net: Predictor73B, r_i, a, b, vis_bands, k: int, step, row):
    m, s = grid(a, b)
    if m < max(10, k):
        return None
    ia = vis_bands.nonzero().flatten().tolist()
    if not ia:
        return None
    ib = b.q.flatten(1).any(1).nonzero().flatten().tolist()
    pairs = rho_pairs(ia, ib, step, row)
    if not pairs:
        return None
    u, v = map(list, zip(*pairs))
    rho, ok, *_ = relation(
        integrate(a, m, s, channels=u, device=r_i.device),
        integrate(b, m, s, channels=v, device=r_i.device),
        k=k,
    )
    if not ok.any():
        return None
    c = torch.cat(
        (
            metadata([a.bands], r_i.device)[0, u],
            metadata([b.bands], r_i.device)[0, v],
            time_features(a, b, r_i).expand(len(u), -1),
            r_i.new_full((len(u), 1), math.log(k * s)),
        ),
        -1,
    )
    z = F.avg_pool2d(project(r_i, a, m, s).permute(2, 0, 1), k, 1).permute(1, 2, 0)
    return robust(read(z, net.rho(c)).tanh().movedim(-1, 0), rho, ok)


def response_and_rho_full(net: Predictor73B, pair_pkg, pool_key: str | None = None):
    """Stage 73 Section 3-4 target response y_b + optional qualified-pool local relation rho_ab."""
    pb = pair_pkg.batch
    levels, enc_r, _ = net.encoder.pyramid(
        pb.x, pb.visible, pb.layouts, depth=4, prepared=pb.entry_prep, aux=False
    )
    if net.use_encoder_r:
        rs = enc_r.float()
    else:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=net.encoder.amp):
            rs = net.response_field(levels).float()
    loss_y = _batched_response_groups(net, rs, pb.resp_targets)

    loss_rho = None
    if net.rho is not None and pool_key in QUALIFIED_RHO_K:
        k = QUALIFIED_RHO_K[pool_key]
        terms = []
        n_left = len(pair_pkg.left)
        for i, (a, b) in enumerate(zip(pair_pkg.left, pair_pkg.right)):
            t_ab = _local_rho_pair(
                net, rs[i], a, b, pb.visible[i].any((0, 2)), k, pair_pkg.step_id, i
            )
            if t_ab is not None:
                terms.append(t_ab)
            if pair_pkg.both:
                t_ba = _local_rho_pair(
                    net,
                    rs[n_left + i],
                    b,
                    a,
                    pb.visible[n_left + i].any((0, 2)),
                    k,
                    pair_pkg.step_id,
                    i + 8,
                )
                if t_ba is not None:
                    terms.append(t_ba)
        if terms:
            loss_rho = torch.stack(terms).mean()
    return loss_y, loss_rho

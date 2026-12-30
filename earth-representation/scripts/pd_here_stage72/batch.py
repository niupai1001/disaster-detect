"""Stage 72 batching: Pure 8x8 MAE masking + non-contiguous 3-4 band spectral subsets (exact RGB held out) + async paired masks."""

from __future__ import annotations

import numpy as np
import torch
from pd_here_stage65.batch import grid, overlap, time_weight
from pd_here_stage70.batch import Batch, Pinned
from pd_here_stage70.coordinates import DOMAINS, H, point, spectral_group
from pd_here_stage70.data import evidence
from pd_here_stage70.entry import plan
from pd_here_vnext.measurement import Band, phys

MODES = ("shared_spatial", "group_async", "spectral_drop")


def _wavelength_um(band) -> float:
    a = phys(band).center
    return (a.summary[0] if a.summary else 0.0) * {
        "nm": 0.001,
        "m": 1e6,
        "cm": 1e4,
    }.get(a.unit, 1.0)


from itertools import combinations


def _is_exact_rgb(wls: list[float]) -> bool:
    """True iff a 3-band subset is optical RGB (Blue 0.44-0.52, Green 0.52-0.60, Red 0.60-0.70 um)."""
    if len(wls) != 3:
        return False
    s = sorted(wls)
    return (0.44 <= s[0] <= 0.52) and (0.52 <= s[1] <= 0.60) and (0.60 <= s[2] <= 0.70)


def _is_contiguous_pos(pos: tuple[int, ...]) -> bool:
    return len(pos) > 0 and (pos[-1] - pos[0] + 1 == len(pos))


def hide(q: torch.Tensor, layout, gen: torch.Generator):
    """Pure 8x8 MAE spatial masking (NO 32x32 anchor) + exact-enumerated contiguous & non-contiguous 3-4 band spectral masking (RGB strictly held out)."""
    valid = q.any((-1, -2)).nonzero().flatten().tolist()
    mode = int(torch.randint(3, (), generator=gen))
    if len(valid) < 2:
        mode = 0

    if mode == 2:
        order = sorted(valid, key=lambda i: _wavelength_um(layout[i]))
        wls_ord = [_wavelength_um(layout[i]) for i in order]
        n_ord = len(order)

        # 50% strictly non-contiguous 3-4 band subset when sensor has >=5 valid bands (exact RGB strictly excluded!)
        use_noncontig = n_ord >= 5 and float(torch.rand((), generator=gen)) < 0.5
        if use_noncontig:
            k_keep = 3 if float(torch.rand((), generator=gen)) < 0.5 else 4
            k_keep = min(k_keep, n_ord - 1)
            if n_ord <= 16:
                legal_combos = [
                    comb
                    for comb in combinations(range(n_ord), k_keep)
                    if (not _is_contiguous_pos(comb))
                    and (not _is_exact_rgb([wls_ord[j] for j in comb]))
                ]
                if legal_combos:
                    pick = legal_combos[int(torch.randint(len(legal_combos), (), generator=gen))]
                    m = torch.zeros_like(q)
                    for j in pick:
                        m[order[j]] = q[order[j]]
                    return m, mode
            else:
                for _ in range(64):
                    comb = tuple(sorted(torch.randperm(n_ord, generator=gen)[:k_keep].tolist()))
                    if (not _is_contiguous_pos(comb)) and (not _is_exact_rgb([wls_ord[j] for j in comb])):
                        m = torch.zeros_like(q)
                        for j in comb:
                            m[order[j]] = q[order[j]]
                        return m, mode

        # Contiguous spectral drop (~75% contiguous bands hidden, >=1 kept), enumerating all non-RGB starts!
        n_drop = min(
            n_ord - 1,
            int(0.75 * n_ord + float(torch.rand((), generator=gen))),
        )
        legal_starts = [
            st
            for st in range(n_ord - n_drop + 1)
            if not _is_exact_rgb([wls_ord[j] for j in range(n_ord) if not (st <= j < st + n_drop)])
        ]
        if not legal_starts and n_drop > 1:
            n_drop -= 1
            legal_starts = [
                st
                for st in range(n_ord - n_drop + 1)
                if not _is_exact_rgb([wls_ord[j] for j in range(n_ord) if not (st <= j < st + n_drop)])
            ]
        if legal_starts:
            start = legal_starts[int(torch.randint(len(legal_starts), (), generator=gen))]
            m = q.clone()
            m[order[start : start + n_drop]] = False
            return m, mode
        # Extreme edge case (e.g., 4-band sensor where only non-RGB subset is single band): keep 1 non-RGB band
        m = torch.zeros_like(q)
        keep_j = int(torch.randint(n_ord, (), generator=gen))
        m[order[keep_j]] = q[order[keep_j]]
        return m, mode

    # Pure 8x8 MAE spatial masking (28x28 grid = 784 cells, ZERO 32x32 anchor!)
    groups = spectral_group(layout)
    if len({groups[i] for i in valid}) < 2:
        mode = 0
    ids = torch.tensor(groups if mode else [0] * len(layout))
    gside = 28
    block = 8
    ncell = gside * gside
    mass = q.view(len(q), gside, block, gside, block).sum((2, 4)).flatten(1)
    keep = torch.zeros(len(q), ncell, dtype=torch.bool)
    for grp in ids.unique():
        use = ids == grp
        w = mass[use].sum(0)
        choices = (w > 0).nonzero().flatten()
        if not len(choices):
            continue
        order = choices[torch.randperm(len(choices), generator=gen)]
        n_keep = int((w[order].cumsum(0) - w.sum() * 0.25).abs().argmin()) + 1
        mask = torch.zeros(ncell, dtype=torch.bool)
        mask[order[:n_keep]] = True
        keep[use] = mask
    return q & keep.view(-1, gside, gside).repeat_interleave(block, 1).repeat_interleave(block, 2), mode


def hide_paired_student(q_view: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """50% spatial 16x16 block mask for paired student source encoding (computed asynchronously on CPU!)."""
    valid_14 = q_view.any(0).view(14, 16, 14, 16).any((1, 3))  # [14, 14]
    keep_14 = (torch.rand((14, 14), generator=gen) > 0.50) & valid_14
    v_idx = valid_14.flatten().nonzero(as_tuple=False).flatten()
    if v_idx.numel() > 0 and keep_14.sum() < min(4, v_idx.numel()):
        pick = v_idx[: min(4, v_idx.numel())]
        flat = keep_14.flatten()
        flat[pick] = True
        keep_14 = flat.view(14, 14)
    keep_px = keep_14[None].repeat_interleave(16, dim=1).repeat_interleave(16, dim=2)
    return q_view & keep_px


def prepare(views, paired: bool, seed: int, pinned: bool = False, cache=None):
    from encoder_v4.data import Physics

    if cache is None:
        cache = {}
    rows = []
    for v in views:
        key = ("view", id(v))
        if key not in cache:
            row = evidence(v)
            p, m = point(row)
            cache[key] = (row, torch.from_numpy(np.c_[p, m]).float())
        rows.append(cache[key][0])
    n = len(rows)
    b = max(len(v.bands) for v in rows)
    x = torch.zeros(n, b, 224, 224)
    target = torch.zeros(n, b, 195)
    qa = torch.zeros_like(x, dtype=torch.bool)
    visible = torch.zeros_like(qa)
    identity = torch.full((n,), -1, dtype=torch.long)
    layouts = []
    units = []
    gen = torch.Generator().manual_seed(seed)
    for i, v in enumerate(rows):
        l = (224 - v.n) // 2
        s = slice(l, l + v.n)
        k = len(v.bands)
        layouts.append(v.bands + (Band(Physics()),) * (b - k))
        units.append(DOMAINS.index(v.unit))
        target[i, :k] = cache["view", id(views[i])][1]
        x[i, :k, s, s] = torch.where(v.q, v.x, 0.0)
        qa[i, :k, s, s] = v.q

        if paired:
            # Async CPU paired student mask -> eliminates Stage 71 GPU->CPU->GPU sync stall!
            visible[i, :k] = hide_paired_student(qa[i, :k], gen)
        else:
            visible[i, :k], identity[i] = hide(qa[i, :k], v.bands, gen)

        native = torch.tensor(v.band_native_m, dtype=torch.float)
        target[i, :k, 64:128] += (
            torch.from_numpy(H[2]) * (native / v.native).log()[:, None]
        )

    pitch = torch.tensor([v.pitch for v in rows], dtype=torch.float)
    student = plan(visible, layouts)
    teacher = plan(qa, layouts, cache, [id(v) for v in views])
    relations = []
    if paired:
        half = n // 2
        for mismatch in (0, 1):
            ids = [((i + half) % n) ^ mismatch for i in range(n)]
            pairs = [(a, rows[j]) for a, j in zip(rows, ids)]
            coarse = [
                max(
                    a.pitch,
                    b_v.pitch,
                    max(a.band_native_m) / 16,
                    max(b_v.band_native_m) / 16,
                )
                for a, b_v in pairs
            ]

            def pixel_weights(v, c):
                return overlap(grid(v), (c, 0.0), 224).reshape(14, 16, 224).mean(1)

            relations.append(
                (
                    torch.tensor(ids),
                    torch.tensor(coarse, dtype=torch.float),
                    torch.tensor(
                        [time_weight(a, b_view) for a, b_view in pairs],
                        dtype=torch.float,
                    ),
                    torch.stack(
                        [
                            overlap(grid(a), (c, 0.0), 14)
                            for (a, _), c in zip(pairs, coarse, strict=True)
                        ]
                    ),
                    torch.stack(
                        [
                            pixel_weights(v, c)
                            for (_, v), c in zip(pairs, coarse, strict=True)
                        ]
                    ),
                )
            )
    arrays = (
        x,
        qa,
        visible,
        target,
        torch.tensor(units),
        pitch,
        identity,
        student,
        teacher,
        tuple(relations),
    )
    lease = Pinned(arrays) if pinned else None
    return Batch(rows, layouts, lease.arrays if lease else arrays, paired, lease)

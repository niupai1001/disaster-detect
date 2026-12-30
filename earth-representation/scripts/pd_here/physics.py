"""Per-call exact node plans and static-packed v2 H2D descriptor (zero learned tensor caching)."""

import math
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from eo_unified_prediction_v1.physics import (
    Descriptor as Base,
)
from eo_unified_prediction_v1.physics import (
    _get_layout_v2_static,
    _parse_utc_calendar_v2,
    _t_v2_features_point,
)
from torch import nn


@lru_cache(4096)
def _t_row_cached(date_s: str, win_val, lc_attr):
    parsed = _parse_utc_calendar_v2(date_s)
    if parsed is None:
        return None
    d_2020, phase, y_days = parsed
    win_days = (
        float(win_val)
        if (win_val is not None and math.isfinite(win_val) and float(win_val) > 0.0)
        else None
    )
    if bool(lc_attr) and win_days is not None:
        return "LIN_COMP"
    return _t_v2_features_point(d_2020, phase, y_days, win_days, lc_attr)


@lru_cache(4096)
def _pack_static_v2(layouts_key, pitch_key, dates_key, windows_key):
    """Pack deterministic static v2 CPU metadata into 2 contiguous H2D buffers (bit-exact)."""
    n = len(layouts_key)
    b = len(layouts_key[0])
    cached_rows = [_get_layout_v2_static(row) for row in layouts_key]
    ke_max = max(r[2].shape[1] for r in cached_rows)
    ks_max = max(r[7].shape[1] for r in cached_rows)

    def _pad_stack(idx: int, max_k: int, last_dim: int | None):
        if all(r[idx].shape[1] == max_k for r in cached_rows):
            return torch.stack([r[idx] for r in cached_rows], dim=0)
        shape = (n, b, max_k, last_dim) if last_dim is not None else (n, b, max_k)
        out_t = torch.zeros(shape, dtype=torch.float32)
        for i_r, r_i in enumerate(cached_rows):
            out_t[i_r, :, : r_i[idx].shape[1]] = r_i[idx]
        return out_t

    flat_f = torch.cat(
        [
            torch.stack([r[0] for r in cached_rows], dim=0),
            torch.stack([r[1] for r in cached_rows], dim=0),
            torch.stack([r[6] for r in cached_rows], dim=0),
            torch.stack([r[11] for r in cached_rows], dim=0),
            torch.stack([r[4] for r in cached_rows], dim=0).unsqueeze(-1),
            torch.stack([r[5] for r in cached_rows], dim=0).unsqueeze(-1),
            torch.stack([r[9] for r in cached_rows], dim=0).unsqueeze(-1),
            torch.stack([r[10] for r in cached_rows], dim=0).unsqueeze(-1),
        ],
        dim=-1,
    )
    floats = [
        flat_f,
        _pad_stack(2, ke_max, 32),
        _pad_stack(3, ke_max, None),
        _pad_stack(7, ks_max, 34),
        _pad_stack(8, ks_max, None),
    ]
    grid_np = np.zeros((n, 2), dtype=np.float32)
    kg_np = np.zeros((n,), dtype=np.float32)
    for i, p_i in enumerate(pitch_key):
        if p_i is None:
            continue
        dx, dy = (
            (float(p_i[0]), float(p_i[1]))
            if isinstance(p_i, tuple)
            else (float(p_i), float(p_i))
        )
        ok_g = False
        if math.isfinite(dx) and dx > 0.0:
            grid_np[i, 0] = math.log1p(dx)
            ok_g = True
        if math.isfinite(dy) and dy > 0.0:
            grid_np[i, 1] = math.log1p(dy)
            ok_g = True
        if ok_g:
            kg_np[i] = 1.0
    floats.extend([torch.from_numpy(grid_np), torch.from_numpy(kg_np)])

    has_t = dates_key is not None
    if has_t:
        t_fix = np.zeros((n, b, 32), dtype=np.float32)
        t_fix[..., 10] = 1.0
        t_node = np.zeros((n, b, 1, 20), dtype=np.float32)
        t_node[..., 10] = 1.0
        kt = np.zeros((n, b), dtype=np.float32)
        ct = np.zeros((n, b), dtype=np.float32)
        for i in range(n):
            d_i = dates_key[i]
            w_i = None if windows_key is None else windows_key[i]
            if d_i is None:
                continue
            lc0 = getattr(layouts_key[i][0], "linear_composite", None)
            if all(getattr(bd, "linear_composite", None) == lc0 for bd in layouts_key[i]):
                res = _t_row_cached(d_i, w_i, lc0)
                if res == "LIN_COMP":
                    return None
                if res is not None:
                    t_fix[i, :] = res[0]
                    t_node[i, :, 0] = res[1]
                    kt[i, :] = 1.0
                    ct[i, :] = float(res[1][11])
            else:
                for j in range(b):
                    res = _t_row_cached(
                        d_i, w_i, getattr(layouts_key[i][j], "linear_composite", None)
                    )
                    if res == "LIN_COMP":
                        return None
                    if res is not None:
                        t_fix[i, j] = res[0]
                        t_node[i, j, 0] = res[1]
                        kt[i, j] = 1.0
                        ct[i, j] = float(res[1][11])
        floats.extend(
            [
                torch.from_numpy(t_fix),
                torch.from_numpy(t_node),
                torch.from_numpy(kt),
                torch.from_numpy(ct),
            ]
        )

    bools = [torch.stack([r[i] for r in cached_rows], dim=0) for i in (12, 13, 14)]
    return (
        has_t,
        torch.cat([t.reshape(-1) for t in floats]),
        tuple(t.numel() for t in floats),
        tuple(t.shape for t in floats),
        torch.cat([t.reshape(-1) for t in bools]),
        tuple(t.numel() for t in bools),
        tuple(t.shape for t in bools),
    )


class FastDescriptor(Base):
    """Bit-exact `Descriptor` wrapper using contiguous static H2D packing (identical `state_dict`)."""

    def __init__(self, original: Base):
        nn.Module.__init__(self)
        self.version = original.version
        self._t_periods = original._t_periods.copy()
        for name, value in original.named_buffers(recurse=False):
            self.register_buffer(
                name, value, persistent=name not in original._non_persistent_buffers_set
            )
        for name, child in original.named_children():
            setattr(self, name, child)

    def forward_v2_detailed(self, layouts, pitch, dates=None, windows=None, mask=None):
        if mask is not None or not layouts or not layouts[0]:
            return super().forward_v2_detailed(
                layouts, pitch, dates=dates, windows=windows, mask=mask
            )
        n = len(layouts)
        b = len(layouts[0])
        if (
            any(len(row) != b for row in layouts)
            or len(pitch) != n
            or (dates is not None and len(dates) != n)
            or (windows is not None and len(windows) != n)
        ):
            return super().forward_v2_detailed(
                layouts, pitch, dates=dates, windows=windows, mask=mask
            )
        try:
            l_key = tuple(tuple(r) for r in layouts)
            p_key = tuple(
                tuple(float(v) for v in p)
                if isinstance(p, (list, tuple, np.ndarray))
                else p
                for p in pitch
            )
            d_key = None if dates is None else tuple(dates)
            w_key = None if windows is None else tuple(windows)
            packed = _pack_static_v2(l_key, p_key, d_key, w_key)
        except TypeError:
            packed = None
        if packed is None:
            return super().forward_v2_detailed(
                layouts, pitch, dates=dates, windows=windows, mask=mask
            )
        has_t, f_pack, f_sizes, f_shapes, b_pack, b_sizes, b_shapes = packed
        dev = self.h_e[0].weight.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            ft = [
                t.view(s)
                for t, s in zip(f_pack.to(dev, non_blocking=True).split(f_sizes), f_shapes)
            ]
            flat_f, e_phi, e_w, s_feat, s_w, grid_raw, kg_raw = ft[:7]
            m_val, _illum_e_dep, same_mech = [
                t.view(s)
                for t, s in zip(b_pack.to(dev, non_blocking=True).split(b_sizes), b_shapes)
            ]
            e_srf, e_fix16, s_fix28, m16, ke_1, ce_1, ks_1, cs_1 = flat_f.split(
                (32, 16, 28, 16, 1, 1, 1, 1), dim=-1
            )
            known_e, conf_e = ke_1.squeeze(-1), ce_1.squeeze(-1)
            known_s, conf_s = ks_1.squeeze(-1), cs_1.squeeze(-1)
            grid = grid_raw[:, None, :].expand(n, b, 2)
            known_grid = kg_raw[:, None].expand(n, b)
            e_srf = e_srf * known_e[..., None]
            e_fix16 = e_fix16 * known_e[..., None]
            s_fix28 = s_fix28 * known_s[..., None]
            if has_t:
                t_fixed, t_node, known_t, conf_t = ft[7:11]
                t_learn = torch.tanh(self.h_t(t_node)).squeeze(2) * known_t[..., None]
            else:
                t_fixed = torch.zeros((n, b, 32), dtype=torch.float32, device=dev)
                t_fixed[..., 10] = 1.0
                known_t = torch.zeros((n, b), dtype=torch.float32, device=dev)
                conf_t = known_t
                t_learn = torch.zeros((n, b, 32), dtype=torch.float32, device=dev)
            m_val = m_val.clone()
            m_val[..., 18] = known_s > 0.0
            same_mech = same_mech | torch.eye(b, dtype=torch.bool, device=dev)[None]
            e_fixed = torch.cat([e_fix16, m16], dim=-1)
            s_fixed = torch.cat(
                [s_fix28, grid / 8.0, known_grid[..., None], conf_s[..., None]], dim=-1
            )
            ke_active = known_e > 0.5
            e_w_safe = torch.where(
                ke_active[..., None],
                e_w,
                F.one_hot(
                    torch.zeros((n, b), dtype=torch.long, device=dev), e_w.size(-1)
                ).float(),
            )
            e_in = torch.cat(
                [
                    e_phi * known_e[:, :, None, None],
                    torch.cat([m16, m_val.float()], dim=-1)[:, :, None, :].expand(
                        -1, -1, e_phi.size(2), -1
                    ),
                ],
                dim=-1,
            )
            e_learn = (torch.tanh(self.h_e(e_in)) * e_w_safe[..., None]).sum(dim=2)
            ks_active = known_s > 0.5
            has_s_or_g = ks_active | (known_grid > 0.5)
            s_w_safe = torch.where(
                ks_active[..., None],
                s_w,
                F.one_hot(
                    torch.zeros((n, b), dtype=torch.long, device=dev), s_w.size(-1)
                ).float(),
            )
            s_extra = torch.cat(
                [
                    grid / 8.0,
                    known_grid[..., None],
                    known_s[..., None],
                    conf_s[..., None],
                    m16,
                ],
                dim=-1,
            )[:, :, None, :].expand(-1, -1, s_feat.size(2), -1)
            s_learn = (
                torch.tanh(
                    self.h_s(torch.cat([s_feat * known_s[:, :, None, None], s_extra], dim=-1))
                )
                * s_w_safe[..., None]
            ).sum(dim=2) * has_s_or_g.float()[..., None]
            flags = torch.stack(
                [known_e, known_s, known_t, conf_e, conf_s, conf_t], dim=-1
            )
            desc = torch.cat(
                [e_fixed, e_learn, s_fixed, s_learn, t_fixed, t_learn, flags, grid],
                dim=-1,
            )
            return {
                "desc": desc,
                "e_srf": e_srf,
                "known_e": ke_active,
                "same_mech": same_mech,
                "known": flags[..., :3],
                "conf": flags[..., 3:6],
            }


def axis_plan(meta, mask=None):
    rows = meta.flatten(0, 1).flatten(1)
    ids = torch.arange(len(rows), device=rows.device)
    if mask is not None:
        return ids, ids
    # Hash complete FP32 rows (not approximate coordinates). CPU bytes avoid a
    # CUDA sort over thousands of columns. Never merge a dynamically masked row.
    table = {}
    indices = []
    inverse = []
    for i, row in enumerate(rows.detach().cpu().numpy()):
        key = row.tobytes()
        if key not in table:
            table[key] = len(indices)
            indices.append(i)
        inverse.append(table[key])
    return ids.new_tensor(indices), ids.new_tensor(inverse)


class Axis(nn.Sequential):
    enabled = False

    def forward(self, x):
        if not self.enabled:
            return super().forward(x)
        first, inv = axis_plan(x)
        self.count = (first.numel(), inv.numel())
        y = super().forward(x.flatten(0, 1).index_select(0, first))
        return y.index_select(0, inv).reshape(*x.shape[:-1], -1)


class Descriptor(Base):
    def __init__(self, original):
        nn.Module.__init__(self)
        self.version = original.version
        self._t_periods = original._t_periods.copy()
        for name, value in original.named_buffers(recurse=False):
            self.register_buffer(
                name, value, persistent=name not in original._non_persistent_buffers_set
            )
        for name in ("h_e", "h_s", "h_t"):
            setattr(self, name, Axis(*getattr(original, name)))

    def forward_v2_detailed(self, layouts, pitch, dates=None, windows=None, mask=None):
        for layer in (self.h_e, self.h_s, self.h_t):
            layer.enabled = mask is None
        return super().forward_v2_detailed(layouts, pitch, dates, windows, mask)

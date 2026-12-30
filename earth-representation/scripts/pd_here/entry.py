"""Content-only bilinear entry and stable ragged batching."""

from collections.abc import Mapping, Sequence
from functools import lru_cache

import torch
import torch.nn.functional as F
from pd_here_stage77.entry import (
    JointObservationEntry,
    patchify4_pad,
    sampling_measure,
)
from torch import nn


class Packed(JointObservationEntry):
    bucket = False
    source_time = True

    def forward(self, x, q, layouts, prepared=None, **kw):
        if not self.source_time:
            kw["dates"] = kw["windows"] = None
        lengths = prepared if self.bucket else None
        if lengths is None or min(lengths) == x.size(2):
            return super().forward(x, q, layouts, **kw)
        parts = []
        ids = []
        traces = []
        for b in sorted(set(lengths)):
            rows = [i for i, n in enumerate(lengths) if n == b]
            opts = {}
            for k, v in kw.items():
                if k in ("pitch", "dates", "windows") and v is not None:
                    v = [v[i] for i in rows]
                elif k == "mask" and v is not None:
                    v = {a: t[rows, :b] for a, t in v.items()}
                elif k == "r_override" and v is not None:
                    v = v[rows, :b]
                opts[k] = v
            parts.append(
                super().forward(
                    x[rows, :, :b],
                    q[rows, :, :b],
                    [layouts[i][:b] for i in rows],
                    **opts,
                )
            )
            ids.extend(rows)
            if self.capture:
                traces.append(self.last_trace)
        inv = torch.tensor(ids, device=x.device).argsort()
        if self.capture:
            self.last_trace = {
                k: torch.cat(
                    [
                        F.pad(t[k], (0, 0, 0, x.size(2) - t[k].size(1)))
                        if k in ("desc", "prefix")
                        else F.pad(t[k], (0, x.size(2) - t[k].size(1)))
                        if k == "r"
                        else t[k]
                        for t in traces
                    ]
                )[inv]
                for k in traces[0]
            }
        return tuple(torch.cat(z)[inv] for z in zip(*parts))


@lru_cache(4096)
def _row_codes_cpu(row: tuple) -> tuple[torch.Tensor, bool]:
    vals = []
    has_dn = False
    for b in row:
        q = getattr(b, "quantity", "reflectance")
        qs = "" if q is None else str(q).strip().lower()
        if qs in ("reflectance", "toa"):
            vals.append(0)
        elif qs == "radiance":
            vals.append(1)
        elif qs in ("lst", "bt", "temperature"):
            vals.append(2)
        elif qs in ("gamma0", "sigma0", "beta0", "backscatter"):
            vals.append(3)
        else:
            vals.append(4)
            has_dn = True
    return torch.tensor(vals, dtype=torch.int8), has_dn


def _layout_codes_cpu(layouts: Sequence[Sequence[object]]) -> tuple[torch.Tensor, bool]:
    rows = []
    has_dn = False
    for row in layouts:
        try:
            rc, dn = _row_codes_cpu(tuple(row))
        except TypeError:
            vals = []
            dn = False
            for b in row:
                q = getattr(b, "quantity", "reflectance")
                qs = "" if q is None else str(q).strip().lower()
                if qs in ("reflectance", "toa"):
                    vals.append(0)
                elif qs == "radiance":
                    vals.append(1)
                elif qs in ("lst", "bt", "temperature"):
                    vals.append(2)
                elif qs in ("gamma0", "sigma0", "beta0", "backscatter"):
                    vals.append(3)
                else:
                    vals.append(4)
                    dn = True
            rc = torch.tensor(vals, dtype=torch.int8)
        rows.append(rc)
        has_dn = has_dn or dn
    return torch.stack(rows, dim=0), has_dn


def plane(raw_x, valid, layouts, s, mask=None):
    """Bit-exact zero-sync single-plane transform for Bilinear (`joint_observation_v2`)."""
    v = valid.bool()
    x_clean = torch.where(v, raw_x.float(), torch.zeros_like(raw_x, dtype=torch.float32))
    v = v & x_clean.isfinite()
    x_clean = torch.where(v, x_clean, torch.zeros_like(x_clean))
    n, b, h, w = x_clean.shape
    codes_cpu, has_dn = _layout_codes_cpu(layouts)
    codes = codes_cpu.to(x_clean.device, non_blocking=True)
    if mask is not None and mask.get("M") is not None:
        keep_m = mask["M"].to(device=x_clean.device, dtype=torch.bool)
        codes = torch.where(keep_m, codes, torch.full_like(codes, 4))
        has_dn = True
    c4 = codes[:, :, None, None]
    out = torch.where(
        c4 == 0,
        (x_clean / 0.04).asinh() - 1.65,
        torch.where(
            c4 == 3,
            10.0 * (x_clean - 0.07),
            torch.where(
                c4 == 2,
                (x_clean - 300.0) / 20.0,
                torch.where(c4 == 1, x_clean.asinh(), x_clean),
            ),
        ),
    )
    if has_dn:
        is_dn = codes == 4
        flat_x = x_clean.flatten(2)
        flat_v = v.flatten(2)
        counts = flat_v.sum(-1)
        dn_mask = is_dn & (counts > 0)
        if dn_mask.any():
            sel_x = flat_x[dn_mask]
            sel_v = flat_v[dn_mask]
            sel_cnt = counts[dn_mask]
            sorted_vals = (
                torch.where(sel_v, sel_x, torch.full_like(sel_x, float("inf")))
                .sort(dim=-1)
                .values
            )
            row_idx = torch.arange(sel_x.size(0), device=x_clean.device)

            def _interp_q(q_frac: float) -> torch.Tensor:
                pos = (sel_cnt - 1).float() * q_frac
                lo = pos.floor().long()
                hi = pos.ceil().long()
                return torch.lerp(
                    sorted_vals[row_idx, lo], sorted_vals[row_idx, hi], pos - lo.float()
                )

            med = _interp_q(0.50)
            scale = (_interp_q(0.75) - _interp_q(0.25)).clamp_min(1e-6)
            out_flat = out.flatten(2)
            out_flat[dn_mask] = ((sel_x - med[:, None]) / scale[:, None]).asinh()
            out = out_flat.view(n, b, h, w)
        v = v & (~(is_dn & (counts == 0))[:, :, None, None])
    return out.masked_fill(~v, 0.0), v


def measure(po, valid):
    # Compute density on the distinct physical supports, retaining all observations.
    e = po["e_srf"]
    same = po["same_mech"]
    known = po["known_e"]
    identical = (
        (torch.cdist(e, e, compute_mode="donot_use_mm_for_euclid_dist") == 0)
        & same
        & valid[:, None, :]
        & valid[:, :, None]
        & known[:, :, None]
        & known[:, None, :]
    )
    first = valid & ~identical.tril(-1).any(-1)
    mass = sampling_measure(e, known, same, first)
    share = (identical.float() @ mass.unsqueeze(-1)).squeeze(-1) / identical.sum(
        -1
    ).clamp_min(1)
    return torch.where(known & valid, share, mass)


class Bilinear(Packed):
    def __init__(self):
        super().__init__()
        del self.fuse_e, self.fuse_s, self.fuse_t, self.mlp_fc1, self.mlp_fc2
        self.value_proj = nn.Linear(16, 16, bias=False)
        nn.init.eye_(self.value_proj.weight)
        self.mask_proj = nn.Linear(16, 16, bias=False)
        nn.init.normal_(self.mask_proj.weight, std=0.02)
        self.direction = nn.Linear(192, 16, bias=False)
        nn.init.normal_(self.direction.weight, std=0.008)
        self.context = nn.Linear(64, 16, bias=False)
        nn.init.zeros_(self.context.weight)
        self.register_buffer(
            "freq", torch.tensor([1.0, 2.0, 4.0, 7.0, 11.0, 17.0, 25.0])
        )
        self.register_buffer(
            "centers", torch.tensor([-0.15, 0.73, -0.58]), persistent=False
        )
        for m in self.scene.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.zeros_(m.bias)
        self.out_proj = nn.Linear(256, 128, bias=False)

    @torch.no_grad()
    def init_swin(self, state):
        super().init_swin(state)
        # Keep the three independent spatial filters, never sum RGB kernels.
        w = self.out_proj.weight.view(128, 16, 16)
        w[:, :3].copy_(state["patch_embed.proj.weight"].flatten(2))
        nn.init.normal_(w[:, 3:], std=float(w[:, :3].std()) * 0.10)

    def _build_prefix(self, phys_out, g_a, scene_ok):
        d = phys_out["desc"][..., :192]
        u = torch.atan2(d[..., 7], d[..., 15] + 1e-12) * (40 / (2 * torch.pi))
        phase = (u[..., None] + 0.36) * self.freq
        pol = d[..., 28:29]
        # Three broad log-wavelength responses feed distinct pretrained filters.
        # Stokes Q conditions active observations without using an input band index.
        logits = -((u[..., None] - self.centers) / 0.26).square()
        # Resolve visible red/blue differences within the broad visible lobe.
        middle = torch.logaddexp(logits[..., 1], -((u + 0.415) / 0.15).square())
        rgb = torch.stack([logits[..., 0], middle, logits[..., 2]], -1).softmax(-1)
        polarized = torch.cat([0.5 + 0.25 * pol, 0.5 - 0.25 * pol, pol * 0], -1)
        rgb = torch.lerp(rgb, polarized, pol.abs().clamp_max(1))
        code = torch.cat([6 * rgb, phase.sin()[..., 1:], phase.cos()[..., 1:], pol], -1)
        code = code + self.direction(d)
        return F.layer_norm(code, (16,)) * (1 + 0.1 * self.context(g_a).tanh()[:, None])

    def forward_grid(
        self,
        raw_x: torch.Tensor,
        valid: torch.Tensor,
        layouts: Sequence[Sequence[object]],
        pitch: Sequence[float | Sequence[float] | None] | None = None,
        dates: Sequence[str | None] | None = None,
        windows: Sequence[float | None] | None = None,
        mask: Mapping[str, torch.Tensor] | None = None,
        r_override: torch.Tensor | None = None,
        spatial_chunk: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
        """Bilinear entry on native [N, B, H, W] grid -> (tokens[N, P, 128], ok[N, P], crop_info)."""
        n, b, _, _ = raw_x.shape
        if not self.source_time:
            dates = windows = None
        if pitch is None:
            pitch = [None] * n

        # 1. Single observation plane in FP32 (mask -> transform -> re-mask).
        with torch.autocast("cuda", enabled=False):
            x, v = plane(raw_x, valid, layouts, self.s, mask=mask)
            phys_out = self.physics.forward_v2_detailed(
                layouts, pitch, dates=dates, windows=windows, mask=mask
            )
            band_valid = v.any((2, 3))
            if r_override is not None:
                r = (
                    r_override.to(device=x.device, dtype=torch.float32)
                    * band_valid.float()
                )
            else:
                r = measure(phys_out, band_valid)

        # 2. Direct full-resolution stride-1 whole-scene CNN -> single g_A [N, 64] per view.
        g_a, scene_ok = self.scene(x, v, r)

        # 3. Signed physical direction and bounded scene modulation.
        with torch.autocast("cuda", enabled=False):
            g_a = F.normalize(g_a.float(), dim=-1, eps=1e-6) * 8
            prefix = self._build_prefix(phys_out, g_a.float(), scene_ok)

        # 4. Patchify 4x4 (with right/bottom invalid pad if needed) and compute patch weights w_{b,p}.
        xp, vp, crop_info = patchify4_pad(x, v)
        p_cnt = xp.size(1)
        w_patch = r[:, None, :] * vp.float().mean(-1)  # [N, P, B]
        legal = w_patch > 0
        ok = legal.any(-1)  # [N, P]

        # Skip empty patches.
        active_idx = ok.nonzero(as_tuple=False)  # [M_tot, 2]
        out_tokens = x.new_zeros((n, p_cnt, 128), dtype=torch.float32)
        if active_idx.numel() > 0:
            row_n = active_idx[:, 0]
            row_p = active_idx[:, 1]
            m_tot = len(active_idx)
            chunk = spatial_chunk if spatial_chunk is not None else self.spatial_chunk
            if chunk is None:
                chunk = max(256, 81920 // max(b, 1))
            if chunk <= 0:
                chunk = m_tot

            act_out = []
            for s in range(0, m_tot, chunk):
                rn = row_n[s : s + chunk]
                rp = row_p[s : s + chunk]
                xp_c = xp[rn, rp]  # [M_c, B, 16]
                vp_c = vp[rn, rp]  # [M_c, B, 16]
                leg_c = legal[rn, rp]  # [M_c, B]
                w_c = w_patch[rn, rp]  # [M_c, B]

                local = self.value_proj(xp_c) + self.mask_proj(
                    (~vp_c).float()
                )  # [M_c, B, 16]
                obs = (
                    prefix[rn, ..., None].to(local.dtype) * local[:, :, None, :]
                ).flatten(2)
                obs = torch.where(leg_c[..., None], obs, torch.zeros_like(obs))

                z = self.band_block(obs, leg_c, w_c)  # [M_c, B, 256]
                w_norm = w_c.float() / w_c.float().sum(dim=-1, keepdim=True).clamp_min(
                    1e-12
                )
                integ = (z.float() * w_norm[..., None]).sum(dim=-2)  # [M_c, 256]
                proj = self.out_proj(integ.to(self.out_proj.weight.dtype))  # [M_c, 128]
                act_out.append(proj.float())

            scattered = torch.cat(act_out, dim=0)
            with torch.autocast("cuda", enabled=False):
                normed = self.norm(scattered)
            out_tokens[row_n, row_p] = normed

        if self.capture:
            self.last_trace = {
                "desc": phys_out["desc"].detach(),
                "g_a": g_a.detach(),
                "scene_ok": scene_ok.detach(),
                "prefix": prefix.detach(),
                "r": r.detach(),
                "ok": ok.detach(),
                "tokens": out_tokens.detach(),
            }
        return out_tokens, ok, crop_info

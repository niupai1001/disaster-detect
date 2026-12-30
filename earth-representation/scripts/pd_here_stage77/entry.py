"""Stage 77 Joint Observation Token & Continuous Measure Aggregation Entry.

Strictly implements `Stage77_联合观测Token与连续聚合_技术实施与测试.md`:
- Single observation value plane per band (clean invisible pixels -> calibrate or visible median/IQR -> re-mask).
- Direct full-resolution stride-1 lightweight CNN on visible single-plane image (shared 1->8 3x3 conv +
  measure-weighted band pooling + per-scene depthwise-separable 8->16->64 CNN + valid global avg pool).
- E/S/T v2 descriptor (32 fixed + 32 learned per axis; explicit Stokes polarization & smooth calendar T).
- 192-d observation prefix (scene vector supplements learned parts only; fixed fields & flags untouched).
- 64-d local 4x4 content (W_x vec(x) + W_v vec(V) + b) -> shared nonlinear 256->256->256 MLP (split first layer,
  mathematically identical to explicit [prefix || local] concat).
- Same-patch cross-band residual self-attention (4 heads x 64d, SoftRMS, log(w) bias, zero-init residuals)
  with exact empty-row short-circuiting and query-chunking for 224-band hyperspectral memory safety.
- Normalized measure integration (sum_b w_{b,p} Z_{b,p} / sum_b w_{b,p}) -> 128-d projection -> Swin patch norm.
- Zero dynamic kernel dictionary, zero hypernetwork, zero grayscale U[0] shortcut, zero 16x manual optical bypass.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch
import torch.nn.functional as F
from eo_unified_prediction_v1.physics import Descriptor
from pd_here_stage72.entry import SoftRMS
from torch import nn

SIGMA = 0.85
EPS = 0.05
NNLS_ITERS = 10


def _unit_codes(layouts: Sequence[Sequence[object]], device: torch.device) -> torch.Tensor:
    """Return int8 unit code [N, B]: 0=reflectance/toa, 1=radiance, 2=lst/bt, 3=gamma0/sar, 4=dn/other."""
    rows = []
    for row in layouts:
        vals = []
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
        rows.append(vals)
    return torch.tensor(rows, dtype=torch.int8, device=device)


def single_observation_plane(
    raw_x: torch.Tensor,
    valid: torch.Tensor,
    layouts: Sequence[Sequence[object]],
    s_refl: torch.Tensor | float = 0.15,
    mask: Mapping[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build single [N, B, H, W] value plane after applying visibility mask V first and last.

    - Calibrated bands reuse Stage 76 single physical transforms (never double-applying asinh on gamma0).
    - Uncalibrated (`dn`/unknown) or M-masked bands fall back to visible-only median & IQR:
      `asinh((x - m_b) / max(d_b, 1e-6))`, without creating extra stat maps or leaking hidden pixels.
    - Empty bands (0 visible pixels) are excluded cleanly (`x = 0`, `valid = False`).
    """
    v = valid.bool()
    # Step 1: clean invisible pixels FIRST so NaN/Inf/extreme hidden values never touch any op.
    x_clean = torch.where(v, raw_x.float(), torch.zeros_like(raw_x, dtype=torch.float32))
    v = v & x_clean.isfinite()
    x_clean = torch.where(v, x_clean, torch.zeros_like(x_clean))

    n, b, h, w = x_clean.shape
    codes = _unit_codes(layouts, x_clean.device)  # [N, B]
    if mask is not None and "M" in mask and mask["M"] is not None:
        keep_m = mask["M"].to(device=x_clean.device, dtype=torch.bool)
        codes = torch.where(keep_m, codes, torch.full_like(codes, 4))

    s_val = float(s_refl.item()) if isinstance(s_refl, torch.Tensor) else float(s_refl)
    c4 = codes[:, :, None, None]
    out = torch.where(
        c4 == 2,
        (x_clean - 300.0) / 20.0,
        torch.where(
            c4 == 3,
            x_clean,  # SAR gamma0 already passed evidence() once (asinh)
            torch.where(c4 == 1, x_clean.asinh(), (x_clean / s_val).asinh()),
        ),
    )

    is_dn = codes == 4
    if is_dn.any():
        flat_x = x_clean.flatten(2)  # [N, B, HW]
        flat_v = v.flatten(2)
        counts = flat_v.sum(-1)  # [N, B]
        dn_mask = is_dn & (counts > 0)
        if dn_mask.any():
            # Vectorized GPU sort for exact linear-interpolated median & IQR (zero Python loop, zero sync!)
            sel_x = flat_x[dn_mask]  # [M_dn, HW]
            sel_v = flat_v[dn_mask]
            sel_cnt = counts[dn_mask]  # [M_dn]
            sorted_vals = torch.where(sel_v, sel_x, torch.full_like(sel_x, float("inf"))).sort(dim=-1).values
            row_idx = torch.arange(sel_x.size(0), device=x_clean.device)

            def _interp_q(q_frac: float) -> torch.Tensor:
                pos = (sel_cnt - 1).float() * q_frac
                lo = pos.floor().long()
                hi = pos.ceil().long()
                frac = pos - lo.float()
                v_lo = sorted_vals[row_idx, lo]
                v_hi = sorted_vals[row_idx, hi]
                return torch.lerp(v_lo, v_hi, frac)

            q25 = _interp_q(0.25)
            med = _interp_q(0.50)
            q75 = _interp_q(0.75)
            iqr = q75 - q25
            scale = iqr.clamp_min(1e-6)
            dn_norm = ((sel_x - med[:, None]) / scale[:, None]).asinh()
            out_flat = out.flatten(2)
            out_flat[dn_mask] = dn_norm
            out = out_flat.view(n, b, h, w)
        # Exclude empty DN bands cleanly
        empty_dn = is_dn & (counts == 0)
        if empty_dn.any():
            v = v & (~empty_dn[:, :, None, None])

    # Step 2: strictly zero all invisible / padded / excluded pixels at the end.
    out = torch.where(v, out, torch.zeros_like(out))
    return out, v


def sampling_measure(
    e_srf: torch.Tensor,
    known_e: torch.Tensor,
    same_mech: torch.Tensor,
    band_valid: torch.Tensor,
    sigma: float = SIGMA,
    eps: float = EPS,
    iters: int = NNLS_ITERS,
) -> torch.Tensor:
    """Compute per-scene positive sampling weights r_b [N, B] from visible fixed metadata only.

    - Comparable known bands (`known_e & band_valid & same_mech`) solve multiplicative NNLS
      on A = K + eps * I (Stage 72 integral_v2 convention).
    - Valid bands with unknown spectral response (`band_valid & ~known_e`) receive unit weight 1.0.
    - Invalid / padded / dropped bands (`~band_valid`) receive strictly 0.0.
    - Different polarizations or mechanisms have K_ij = 0 and never merge.
    """
    n, b = band_valid.shape
    dev = e_srf.device
    active = band_valid.bool()
    known_act = active & known_e.bool()
    r = torch.zeros((n, b), dtype=torch.float32, device=dev)

    if known_act.any():
        e_unit = F.normalize(e_srf.float(), dim=-1, eps=1e-6)
        dist = torch.cdist(e_unit, e_unit, compute_mode="donot_use_mm_for_euclid_dist")
        eye = torch.eye(b, device=dev, dtype=torch.float32)[None]
        pair_ok = (
            known_act[:, :, None]
            & known_act[:, None, :]
            & same_mech.bool()
        )
        k_mat = torch.where(
            pair_ok, (-dist.square() / (2.0 * sigma * sigma)).exp(), torch.zeros_like(dist)
        )
        mf = known_act.float()
        a = k_mat * (mf[:, :, None] * mf[:, None, :]) + eye * ((1.0 - mf) + eps)[:, :, None]
        w = mf / a.sum(dim=-1).clamp_min(1e-8)
        for _ in range(iters):
            aw = torch.bmm(a, w.unsqueeze(-1)).squeeze(-1).clamp_min(1e-8)
            w = (w / aw) * mf
        r = torch.where(known_act, w, r)

    unknown_act = active & (~known_e.bool())
    r = torch.where(unknown_act, torch.ones_like(r), r)
    return r * active.float()


class DirectSceneCNN(nn.Module):
    """Full-resolution stride-1 direct image CNN: shared 1->8 3x3 -> measure-weighted band pool -> 8->16->64."""

    def __init__(self, band_chunk: int = 16):
        super().__init__()
        self.band_chunk = int(band_chunk)
        # First layer receives raw full-resolution single-plane observations [M, 1, H, W] directly.
        self.band_conv = nn.Conv2d(1, 8, kernel_size=3, stride=1, padding=1)
        self.dw1 = nn.Conv2d(8, 8, kernel_size=3, stride=1, padding=1, groups=8)
        self.pw1 = nn.Conv2d(8, 16, kernel_size=1, stride=1)
        self.dw2 = nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1, groups=16)
        self.pw2 = nn.Conv2d(16, 64, kernel_size=1, stride=1)

    def forward(
        self, x: torch.Tensor, valid: torch.Tensor, r: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """x, valid: [N, B, H, W], r: [N, B] -> (g_A [N, 64], scene_ok [N])."""
        n, b, h, w = x.shape
        num = x.new_zeros((n, 8, h, w), dtype=torch.float32)
        den = x.new_zeros((n, 1, h, w), dtype=torch.float32)

        # Process active bands in chunks so 224-band hyperspectral never materializes [N, 224, 8, H, W].
        band_active = (valid.any((2, 3)) & (r > 0))  # [N, B]
        active_coords = band_active.nonzero(as_tuple=False)  # [M, 2]
        if active_coords.numel() > 0:
            step_m = max(1, n * self.band_chunk)
            for s in range(0, len(active_coords), step_m):
                sl = active_coords[s : s + step_m]
                ni, bi = sl[:, 0], sl[:, 1]
                xc = x[ni, bi].unsqueeze(1)  # [M_c, 1, H, W]
                vc = valid[ni, bi].unsqueeze(1)  # [M_c, 1, H, W]
                rc = r[ni, bi].view(-1, 1, 1, 1).float()
                fc = F.gelu(self.band_conv(xc))
                fc = torch.where(vc, fc, torch.zeros_like(fc))
                wt = rc * vc.float()
                num.index_add_(0, ni, fc.float() * wt)
                den.index_add_(0, ni, wt)

        scene_valid = den > 0
        scene_map = torch.where(
            scene_valid, num / den.clamp_min(1e-8), torch.zeros_like(num)
        ).to(x.dtype)

        h1 = F.gelu(self.pw1(self.dw1(scene_map)))
        h1 = torch.where(scene_valid, h1, torch.zeros_like(h1))
        h2 = F.gelu(self.pw2(self.dw2(h1)))
        h2 = torch.where(scene_valid, h2, torch.zeros_like(h2))

        area = scene_valid.float().sum((2, 3))  # [N, 1]
        scene_ok = area[:, 0] > 0
        g_a = (h2.float() * scene_valid.float()).sum((2, 3)) / area.clamp_min(1.0)
        g_a = torch.where(scene_ok[:, None], g_a, torch.zeros_like(g_a))
        return g_a, scene_ok


class BandInteraction(nn.Module):
    """Same-patch cross-band residual self-attention + FFN (Stage 72 InteractionV2, query-chunk safe for 224 bands)."""

    def __init__(self, d: int = 256, heads: int = 4, q_chunk: int = 64):
        super().__init__()
        self.d = d
        self.heads = heads
        self.head_dim = d // heads
        self.q_chunk = int(q_chunk)
        self.norm = SoftRMS(d, floor=1.0)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.out.weight)
        self.ff_norm = SoftRMS(d, floor=1.0)
        self.ff1 = nn.Linear(d, 2 * d, bias=False)
        self.ff2 = nn.Linear(2 * d, d, bias=False)
        nn.init.zeros_(self.ff2.weight)

    def forward(self, h: torch.Tensor, legal: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """h: [M, B, D], legal: [M, B] bool (each row has >=1 True), w: [M, B] float."""
        m, b, d = h.shape
        q, k, v = (
            self.qkv(self.norm(h))
            .reshape(m, b, 3, self.heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        legal_k = legal.view(m, 1, 1, b)
        has_any = legal_k.any(dim=-1, keepdim=True)
        log_w = torch.where(legal, w.float().clamp_min(1e-12).log(), torch.zeros_like(w, dtype=torch.float32))
        bias = log_w.view(m, 1, 1, b).masked_fill(~legal_k, -torch.inf)
        bias = torch.where(has_any, bias, torch.zeros_like(bias))
        bias_t = bias.to(q.dtype)

        if b <= self.q_chunk:
            z = F.scaled_dot_product_attention(q, k, v, attn_mask=bias_t)
        else:
            # Chunk query bands while retaining full K, V over all B bands (never split softmax across K!).
            parts = []
            for s in range(0, b, self.q_chunk):
                qs = q[:, :, s : s + self.q_chunk]
                parts.append(F.scaled_dot_product_attention(qs, k, v, attn_mask=bias_t))
            z = torch.cat(parts, dim=2)

        h = h + self.out(z.transpose(1, 2).reshape(m, b, d))
        h = h + self.ff2(F.gelu(self.ff1(self.ff_norm(h))))
        return torch.where(legal[..., None], h, torch.zeros_like(h))


def unpack_224(t: torch.Tensor) -> torch.Tensor:
    """Lossless inverse of `pd_here_vnext.data.pack`: [N, 3136, B, 16] -> [N, B, 224, 224]."""
    n, p, b, k = t.shape
    side = round(math.sqrt(p))
    assert side * side == p and k == 16
    return (
        t.view(n, side, side, b, 4, 4)
        .permute(0, 3, 1, 4, 2, 5)
        .reshape(n, b, side * 4, side * 4)
    )


def patchify4_pad(
    x: torch.Tensor, valid: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    """Pad right/bottom to multiple of 4 with invalid zeros and unfold to [N, P, B, 16]."""
    n, b, h, w = x.shape
    pad_h = (4 - h % 4) % 4
    pad_w = (4 - w % 4) % 4
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), value=0.0)
        valid = F.pad(valid, (0, pad_w, 0, pad_h), value=False)
    gh, gw = (h + pad_h) // 4, (w + pad_w) // 4
    xp = x.view(n, b, gh, 4, gw, 4).permute(0, 2, 4, 1, 3, 5).reshape(n, gh * gw, b, 16)
    vp = valid.view(n, b, gh, 4, gw, 4).permute(0, 2, 4, 1, 3, 5).reshape(n, gh * gw, b, 16)
    crop_info = {"orig_h": h, "orig_w": w, "pad_h": pad_h, "pad_w": pad_w, "gh": gh, "gw": gw}
    return xp, vp, crop_info


class JointObservationEntry(nn.Module):
    """Stage 77 Joint Observation Token & Continuous Measure Aggregation Entry."""

    def __init__(self, s: float = 0.15, spatial_chunk: int | None = None):
        super().__init__()
        self.register_buffer("s", torch.tensor(float(s)))
        self.spatial_chunk = spatial_chunk
        self.physics = Descriptor(version="v2")
        self.scene = DirectSceneCNN(band_chunk=16)

        # Prefix learned-axis fusion f_d([l_d(32) || g_A(64) || flags(3)]) -> 32.
        self.fuse_e = nn.Sequential(nn.Linear(99, 64), nn.GELU(), nn.Linear(64, 32))
        self.fuse_s = nn.Sequential(nn.Linear(99, 64), nn.GELU(), nn.Linear(64, 32))
        self.fuse_t = nn.Sequential(nn.Linear(99, 64), nn.GELU(), nn.Linear(64, 32))

        # Local 4x4 content projection h_{b,p} = W_x vec(x) + W_v vec(V) + b in R^64.
        # Parameterizing validity defect (1 - V) is algebraically identical to W_v * V + b
        # while preventing all-valid masks (V=1) from injecting a large spatially constant offset at init.
        self.value_proj = nn.Linear(16, 64, bias=True)
        self.mask_proj = nn.Linear(16, 64, bias=False)
        nn.init.normal_(self.value_proj.weight, std=1.0 / math.sqrt(16))
        nn.init.zeros_(self.value_proj.bias)
        nn.init.normal_(self.mask_proj.weight, std=0.02)

        # Shared nonlinear observation MLP Phi_theta: 256 -> 256 -> 256.
        # First layer weights are split across prefix(192) and local(64) for exact equivalence + speed.
        # Balanced block initialization keeps spatial content and physical prefix at matched O(1) scale
        # into GELU so physical conditions gate neurons without drowning spatial variation at ep00.
        self.mlp_fc1 = nn.Linear(256, 256)
        self.mlp_fc2 = nn.Linear(256, 256)
        with torch.no_grad():
            # Typical ||prefix|| ~ 6-8 (192 dims) vs ||local|| ~ 1.0 (64 dims).
            nn.init.normal_(self.mlp_fc1.weight[:, :192], std=0.08)
            nn.init.normal_(self.mlp_fc1.weight[:, 192:], std=1.0 / math.sqrt(64))
            nn.init.zeros_(self.mlp_fc1.bias)
            nn.init.normal_(self.mlp_fc2.weight, std=math.sqrt(2.0 / 256))
            nn.init.zeros_(self.mlp_fc2.bias)

        # Same-patch cross-band self-attention & FFN.
        self.band_block = BandInteraction(d=256, heads=4, q_chunk=64)

        # Continuous normalized measure integration exit 256 -> 128 + Swin patch norm (once).
        self.out_proj = nn.Linear(256, 128)
        nn.init.normal_(self.out_proj.weight, std=1.0 / math.sqrt(256))
        nn.init.zeros_(self.out_proj.bias)
        self.norm = nn.LayerNorm(128)
        self.capture = False
        self.last_trace: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def init_swin(self, state: Mapping[str, torch.Tensor]) -> None:
        """Load ONLY the official Swin-22K patch_embed.norm (no grayscale U[0], no color bypass)."""
        self.norm.load_state_dict(
            {k: state["patch_embed.norm." + k] for k in ("weight", "bias")}
        )

    def _build_prefix(
        self,
        phys_out: dict[str, torch.Tensor],
        g_a: torch.Tensor,
        scene_ok: torch.Tensor,
    ) -> torch.Tensor:
        desc = phys_out["desc"]  # [N, B, 200]
        known = phys_out["known"]  # [N, B, 3]
        conf = phys_out["conf"]  # [N, B, 3]
        n, b, _ = desc.shape
        g_exp = g_a[:, None, :].expand(n, b, -1)
        ok_exp = scene_ok.float()[:, None, None].expand(n, b, 1)

        a_e, l_e = desc[..., 0:32], desc[..., 32:64]
        a_s, l_s = desc[..., 64:96], desc[..., 96:128]
        a_t, l_t = desc[..., 128:160], desc[..., 160:192]

        fe = self.fuse_e(torch.cat([l_e, g_exp, known[..., 0:1], conf[..., 0:1], ok_exp], dim=-1))
        fs = self.fuse_s(torch.cat([l_s, g_exp, known[..., 1:2], conf[..., 1:2], ok_exp], dim=-1))
        ft = self.fuse_t(torch.cat([l_t, g_exp, known[..., 2:3], conf[..., 2:3], ok_exp], dim=-1))

        # Gate T fusion by known_T so unknown/masked dates never get fabricated learned temporal values.
        lt_tilde = (l_t + ft) * known[..., 2:3]
        le_tilde = l_e + fe
        ls_tilde = l_s + fs
        return torch.cat([a_e, le_tilde, a_s, ls_tilde, a_t, lt_tilde], dim=-1)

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
        """Full Stage 77 entry on native [N, B, H, W] grid -> (tokens[N, P, 128], ok[N, P], crop_info)."""
        n, b, _, _ = raw_x.shape
        if pitch is None:
            pitch = [None] * n

        # 1. Single observation plane in FP32 (mask -> transform -> re-mask).
        with torch.autocast("cuda", enabled=False):
            x, v = single_observation_plane(raw_x, valid, layouts, self.s, mask=mask)
            phys_out = self.physics.forward_v2_detailed(
                layouts, pitch, dates=dates, windows=windows, mask=mask
            )
            band_valid = v.any((2, 3))
            if r_override is not None:
                r = r_override.to(device=x.device, dtype=torch.float32) * band_valid.float()
            else:
                r = sampling_measure(
                    phys_out["e_srf"], phys_out["known_e"], phys_out["same_mech"], band_valid
                )

        # 2. Direct full-resolution stride-1 whole-scene CNN -> single g_A [N, 64] per view.
        g_a, scene_ok = self.scene(x, v, r)

        # 3. 192-d observation prefix (scene vector supplements learned parts only).
        with torch.autocast("cuda", enabled=False):
            prefix = self._build_prefix(phys_out, g_a.float(), scene_ok)

        # 4. Patchify 4x4 (with right/bottom invalid pad if needed) and compute patch weights w_{b,p}.
        xp, vp, crop_info = patchify4_pad(x, v)
        p_cnt = xp.size(1)
        w_patch = r[:, None, :] * vp.float().mean(-1)  # [N, P, B]
        legal = w_patch > 0
        ok = legal.any(-1)  # [N, P]

        # Precompute prefix projection of split first MLP layer once per scene [N, B, 256].
        w1_p = self.mlp_fc1.weight[:, :192]
        w1_h = self.mlp_fc1.weight[:, 192:]
        b1 = self.mlp_fc1.bias
        p_proj = F.linear(prefix.to(w1_p.dtype), w1_p)  # [N, B, 256]

        # 5. Compact active patches (skips all masked/padding/empty rows before attention & softmax!).
        active_idx = ok.nonzero(as_tuple=False)  # [M_tot, 2]
        out_tokens = x.new_zeros((n, p_cnt, 128), dtype=torch.float32)
        if active_idx.numel() > 0:
            row_n = active_idx[:, 0]
            row_p = active_idx[:, 1]
            m_tot = len(active_idx)
            chunk = spatial_chunk if spatial_chunk is not None else self.spatial_chunk
            if chunk is None:
                chunk = max(256, 32768 // max(b, 1))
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

                local = self.value_proj(xp_c) + self.mask_proj((~vp_c).float())  # [M_c, B, 64]
                h_proj = F.linear(local, w1_h, b1)  # [M_c, B, 256]
                obs = self.mlp_fc2(F.gelu(p_proj[rn] + h_proj))  # [M_c, B, 256]
                obs = torch.where(leg_c[..., None], obs, torch.zeros_like(obs))

                z = self.band_block(obs, leg_c, w_c)  # [M_c, B, 256]
                w_norm = w_c.float() / w_c.float().sum(dim=-1, keepdim=True).clamp_min(1e-12)
                integ = (z.float() * w_norm[..., None]).sum(dim=-2)  # [M_c, 256]
                proj = self.out_proj(integ.to(self.out_proj.weight.dtype))  # [M_c, 128]
                act_out.append(proj.float())

            scattered = torch.cat(act_out, dim=0)
            with torch.autocast("cuda", enabled=False):
                normed = self.norm(scattered)
            out_tokens[row_n, row_p] = normed

        if self.capture:
            self.last_trace = {
                "g_a": g_a.detach(),
                "scene_ok": scene_ok.detach(),
                "prefix": prefix.detach(),
                "r": r.detach(),
                "ok": ok.detach(),
                "tokens": out_tokens.detach(),
            }
        return out_tokens, ok, crop_info

    def forward(
        self,
        x: torch.Tensor,
        q: torch.Tensor,
        layouts: Sequence[Sequence[object]],
        prepared=None,
        pitch: Sequence[float | Sequence[float] | None] | None = None,
        dates: Sequence[str | None] | None = None,
        windows: Sequence[float | None] | None = None,
        mask: Mapping[str, torch.Tensor] | None = None,
        r_override: torch.Tensor | None = None,
        spatial_chunk: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stage 76-compatible packed [N, 3136, B, 16] interface -> (tokens[N, 3136, 128], ok[N, 3136])."""
        x_grid = unpack_224(x)
        q_grid = unpack_224(q)
        tokens, ok, _ = self.forward_grid(
            x_grid,
            q_grid,
            layouts,
            pitch=pitch,
            dates=dates,
            windows=windows,
            mask=mask,
            r_override=r_override,
            spatial_chunk=spatial_chunk,
        )
        return tokens, ok

"""Unified Frozen Multi-Scale Linear Readout (GPU-resident native-resolution exact acceleration).

Mathematical equivalence:
  Because 1x1 linear projection commutes with bilinear upsampling:
    W @ concat([F0, Up(F1), Up(F2), Up(F3)]) + b == W0(F0) + Up(W1(F1)) + Up(W2(F2)) + Up(W3(F3)) + b.
  Keeping features at native resolutions (56^2, 28^2, 14^2, 7^2) shrinks memory 8x (12 MB -> 1.5 MB/img),
  allowing the entire dataset to stay resident in RTX 5090 VRAM with zero PCIe thrashing and GPU-side bincount CMs.
"""

from __future__ import annotations

import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .stats import metric_from_cm

LEVEL_DIMS = (128, 256, 512, 1024)


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def extract_pyramid_native(
    encode_fn,
    images: torch.Tensor,
    bands,
    dx: float,
    dy: float,
    batch_size: int = 32,
    qa: torch.Tensor | None = None,
) -> list[torch.Tensor]:
    """Extract frozen 4-level LN-normalized pyramid at NATIVE resolutions in FP16 on CPU (~1.5 MB/img)."""
    n = len(images)
    per_lv: list[list[torch.Tensor]] = [[], [], [], []]
    for start in range(0, n, batch_size):
        x_b = images[start : start + batch_size]
        qa_b = qa[start : start + batch_size] if qa is not None else None
        if x_b.shape[-2:] != (224, 224):
            x_in = F.interpolate(x_b.float(), size=(224, 224), mode="bilinear", align_corners=False)
            if qa_b is not None:
                qa_in = (
                    F.interpolate(qa_b.float(), size=(224, 224), mode="nearest").bool()
                    if qa_b.ndim == 4
                    else F.interpolate(qa_b[:, None].float(), size=(224, 224), mode="nearest")[:, 0].bool()
                )
                if qa_in.ndim == 3:
                    qa_in = qa_in[:, None].expand(-1, x_in.shape[1], -1, -1)
            else:
                qa_in = None
        else:
            x_in = x_b.float()
            qa_in = qa_b
            if qa_in is not None and qa_in.ndim == 3:
                qa_in = qa_in[:, None].expand(-1, x_in.shape[1], -1, -1)

        levels = encode_fn(x_in, bands, dx, dy, qa_in)  # list of 4 [B, L, C]
        for idx, lv in enumerate(levels):
            b_sz, l_tok, c_dim = lv.shape
            side = round(math.sqrt(l_tok))
            lv_n = F.layer_norm(lv.float(), (c_dim,))
            m = lv_n.transpose(1, 2).reshape(b_sz, c_dim, side, side).half().cpu()
            per_lv[idx].append(m)
    return [torch.cat(chunks, dim=0) for chunks in per_lv]


class NativeMultiScaleLinearHead(nn.Module):
    """Exact native-resolution multi-scale 1x1 linear readout (identical to concat-upsample 1x1 Conv)."""

    def __init__(self, dims: tuple[int, ...], num_classes: int, mult: int = 1):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv2d(d * mult, num_classes, kernel_size=1, bias=(i == 0))
            for i, d in enumerate(dims)
        ])

    def forward(self, feats: list[torch.Tensor], target_hw: tuple[int, int]) -> torch.Tensor:
        base_hw = feats[0].shape[-2:]
        out = self.convs[0](feats[0])
        for conv, f in zip(self.convs[1:], feats[1:], strict=True):
            lg = conv(f)
            if lg.shape[-2:] != base_hw:
                lg = F.interpolate(lg, size=base_hw, mode="bilinear", align_corners=False)
            out = out + lg
        if out.shape[-2:] != target_hw:
            out = F.interpolate(out, size=target_hw, mode="bilinear", align_corners=False)
        return out


def _prep_level_batch(
    post_lvs: list[torch.Tensor],
    pre_lvs: list[torch.Tensor] | None,
    ix: torch.Tensor,
    mode: str,
    device: torch.device,
) -> list[torch.Tensor]:
    out = []
    ix_a = ix.to(post_lvs[0].device) if ix.device != post_lvs[0].device else ix
    ix_b = (
        (ix.to(pre_lvs[0].device) if ix.device != pre_lvs[0].device else ix)
        if pre_lvs is not None
        else None
    )
    for k, fp in enumerate(post_lvs):
        a = fp[ix_a].to(device, dtype=torch.float32, non_blocking=True)
        if mode == "post_only":
            out.append(a)
        elif mode == "repeat_post":
            out.append(torch.cat([a, a, torch.zeros_like(a)], dim=1))
        elif mode == "real_bitemp":
            assert pre_lvs is not None and ix_b is not None
            b = pre_lvs[k][ix_b].to(device, dtype=torch.float32, non_blocking=True)
            out.append(torch.cat([a, b, a - b], dim=1))
        else:
            raise ValueError(f"Unknown bitemp_mode: {mode}")
    return out


def _try_pin_gpu(lvs: list[torch.Tensor], device: torch.device, max_bytes: int = 14 * 1024**3) -> list[torch.Tensor]:
    """Keep FP16 native pyramid tensors directly in GPU VRAM if within budget (zero PCIe transfer!)."""
    total = sum(t.numel() * t.element_size() for t in lvs)
    free_mem = torch.cuda.mem_get_info(device)[0] if device.type == "cuda" else 0
    if device.type == "cuda" and total < min(max_bytes, int(free_mem * 0.72)):
        return [t.to(device) for t in lvs]
    return lvs


@torch.no_grad()
def _eval_split_gpu(
    heads: list[NativeMultiScaleLinearHead],
    feat_a: list[torch.Tensor],
    feat_b: list[torch.Tensor] | None,
    masks: torch.Tensor,
    unit_idx: torch.Tensor,
    n_units: int,
    num_classes: int,
    ignore_index: int,
    bitemp_mode: str,
    batch_size: int,
    device: torch.device,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Evaluate all seed heads in ONE pass using vectorized GPU bincount -> [S, C, C] & [S, U, C, C]."""
    for h in heads:
        h.eval()
    s_cnt = len(heads)
    cc = num_classes * num_classes
    unit_cms_gpu = torch.zeros((s_cnt, n_units * cc), dtype=torch.int64, device=device)
    target_hw = tuple(masks.shape[-2:])
    n = len(masks)

    for start in range(0, n, batch_size):
        ix = torch.arange(start, min(start + batch_size, n), device=feat_a[0].device)
        fin = _prep_level_batch(feat_a, feat_b, ix, bitemp_mode, device)
        y = masks[start : start + batch_size].to(device, dtype=torch.int64, non_blocking=True)
        u = unit_idx[start : start + batch_size].to(device, dtype=torch.int64, non_blocking=True)
        valid = (y != ignore_index) & (y >= 0) & (y < num_classes)
        u_exp = u[:, None, None].expand_as(y)[valid]
        y_v = y[valid]
        base_offset = u_exp * cc + y_v * num_classes
        for s_i, h in enumerate(heads):
            pred = h(fin, target_hw).argmax(dim=1)[valid]
            flat_idx = base_offset + pred
            unit_cms_gpu[s_i] += torch.bincount(flat_idx, minlength=n_units * cc)

    unit_cms_np = unit_cms_gpu.view(s_cnt, n_units, num_classes, num_classes).cpu().numpy()
    total_cms = [unit_cms_np[s_i].sum(axis=0) for s_i in range(s_cnt)]
    per_seed_unit_cms = [unit_cms_np[s_i] for s_i in range(s_cnt)]
    return total_cms, per_seed_unit_cms


def train_eval_linear_readout(
    tr_feat: list[torch.Tensor],
    tr_mask: torch.Tensor,
    va_feat: list[torch.Tensor],
    va_mask: torch.Tensor,
    te_feat: list[torch.Tensor],
    te_mask: torch.Tensor,
    va_units: list[str],
    te_units: list[str],
    num_classes: int,
    ignore_index: int,
    metric_kind: str,
    seeds: tuple[int, ...] = (73, 173, 273),
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 1e-2,
    weight_decay: float = 1e-4,
    tr_feat_pre: list[torch.Tensor] | None = None,
    va_feat_pre: list[torch.Tensor] | None = None,
    te_feat_pre: list[torch.Tensor] | None = None,
    bitemp_mode: str = "post_only",
) -> dict:
    """Train all paired seeds concurrently on GPU-resident native pyramid features."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dims = tuple(f.shape[1] for f in tr_feat)
    mult = 1 if bitemp_mode == "post_only" else 3
    target_hw = tuple(tr_mask.shape[-2:])

    # Pin native FP16 pyramid tensors in GPU VRAM when memory allows (zero PCIe bottleneck!)
    tr_a = _try_pin_gpu(tr_feat, device)
    tr_b = _try_pin_gpu(tr_feat_pre, device) if tr_feat_pre is not None else None
    va_a = _try_pin_gpu(va_feat, device)
    va_b = _try_pin_gpu(va_feat_pre, device) if va_feat_pre is not None else None
    te_a = _try_pin_gpu(te_feat, device)
    te_b = _try_pin_gpu(te_feat_pre, device) if te_feat_pre is not None else None
    tr_m_gpu = tr_mask.to(device, dtype=torch.long) if tr_a[0].is_cuda else tr_mask

    va_uniq = sorted(set(va_units))
    te_uniq = sorted(set(te_units))
    va_u_map = {u: i for i, u in enumerate(va_uniq)}
    te_u_map = {u: i for i, u in enumerate(te_uniq)}
    va_u_idx = torch.tensor([va_u_map[u] for u in va_units], dtype=torch.int64)
    te_u_idx = torch.tensor([te_u_map[u] for u in te_units], dtype=torch.int64)

    # Initialize S independent heads & optimizers with exact paired seeds
    heads: list[NativeMultiScaleLinearHead] = []
    opts = []
    scheds = []
    gens = []
    for seed in seeds:
        _seed_all(seed)
        h = NativeMultiScaleLinearHead(dims, num_classes, mult=mult).to(device)
        opt = torch.optim.AdamW(h.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
        g = torch.Generator(device="cpu").manual_seed(seed)
        heads.append(h)
        opts.append(opt)
        scheds.append(sched)
        gens.append(g)

    best_vals = [-1.0] * len(seeds)
    best_sds: list[dict | None] = [None] * len(seeds)
    n_tr = len(tr_mask)

    for ep in range(epochs):
        for h in heads:
            h.train()
        # Shared batch shuffle per epoch (each seed still has its own independent initialization)
        perm_cpu = torch.randperm(n_tr, generator=gens[0])
        perm_dev = perm_cpu.to(tr_a[0].device)
        for s in range(0, n_tr, batch_size):
            ix = perm_dev[s : s + batch_size]
            fin = _prep_level_batch(tr_a, tr_b, ix, bitemp_mode, device)
            y = (
                tr_m_gpu[ix]
                if tr_m_gpu.is_cuda
                else tr_mask[perm_cpu[s : s + batch_size]].to(device, dtype=torch.long)
            )
            for h, opt in zip(heads, opts, strict=True):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(h(fin, target_hw), y, ignore_index=ignore_index)
                loss.backward()
                opt.step()
        for sched in scheds:
            sched.step()

        if (ep + 1) % 5 == 0 or (ep + 1) == epochs:
            va_cms, _ = _eval_split_gpu(
                heads, va_a, va_b, va_mask, va_u_idx, len(va_uniq),
                num_classes, ignore_index, bitemp_mode, batch_size, device,
            )
            for s_i, cm in enumerate(va_cms):
                v_score = metric_from_cm(cm, metric_kind)
                if v_score > best_vals[s_i]:
                    best_vals[s_i] = v_score
                    best_sds[s_i] = {k: v.detach().cpu().clone() for k, v in heads[s_i].state_dict().items()}

    for s_i, h in enumerate(heads):
        assert best_sds[s_i] is not None
        h.load_state_dict({k: v.to(device) for k, v in best_sds[s_i].items()})

    va_cms, va_u_arr = _eval_split_gpu(
        heads, va_a, va_b, va_mask, va_u_idx, len(va_uniq),
        num_classes, ignore_index, bitemp_mode, batch_size, device,
    )
    te_cms, te_u_arr = _eval_split_gpu(
        heads, te_a, te_b, te_mask, te_u_idx, len(te_uniq),
        num_classes, ignore_index, bitemp_mode, batch_size, device,
    )

    val_scores = [round(metric_from_cm(cm, metric_kind), 4) for cm in va_cms]
    test_scores = [round(metric_from_cm(cm, metric_kind), 4) for cm in te_cms]
    test_f1s = [round(metric_from_cm(cm, "fg_f1"), 4) for cm in te_cms] if num_classes == 2 else []

    val_unit_cms = {u: [va_u_arr[s_i][u_i].tolist() for s_i in range(len(seeds))] for u_i, u in enumerate(va_uniq)}
    test_unit_cms = {u: [te_u_arr[s_i][u_i].tolist() for s_i in range(len(seeds))] for u_i, u in enumerate(te_uniq)}

    out = {
        "metric": metric_kind,
        "seeds": list(seeds),
        "val_scores": val_scores,
        "val_mean": round(float(np.mean(val_scores)), 4),
        "val_sd": round(float(np.std(val_scores, ddof=1)) if len(val_scores) > 1 else 0.0, 4),
        "test_scores": test_scores,
        "test_mean": round(float(np.mean(test_scores)), 4),
        "test_sd": round(float(np.std(test_scores, ddof=1)) if len(test_scores) > 1 else 0.0, 4),
        "n_val_units": len(va_uniq),
        "n_test_units": len(te_uniq),
        "val_unit_cms": val_unit_cms,
        "test_unit_cms": test_unit_cms,
    }
    if test_f1s:
        out["test_f1_scores"] = test_f1s
        out["test_f1_mean"] = round(float(np.mean(test_f1s)), 4)
    return out

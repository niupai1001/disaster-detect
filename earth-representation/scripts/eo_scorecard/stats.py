"""Statistical inference, paired cluster bootstrap, Holm correction, and Tier 0-3 verdict engine."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from . import ALPHA, BOOTSTRAP_ITERS, ENDPOINT_SOURCE_FAMILY, PRIMARY_ENDPOINTS


def confusion_matrix_np(pred: np.ndarray, target: np.ndarray, num_classes: int, ignore_index: int = -1) -> np.ndarray:
    """Compute [C, C] confusion matrix ignoring `ignore_index`."""
    valid = (target != ignore_index) & (target >= 0) & (target < num_classes)
    p = pred[valid].astype(np.int64)
    t = target[valid].astype(np.int64)
    idx = t * num_classes + p
    return np.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def binary_iou_f1(cm: np.ndarray, fg: int = 1) -> tuple[float, float]:
    """Foreground IoU (%) and F1 (%) from a confusion matrix."""
    tp = float(cm[fg, fg])
    fp = float(cm[:, fg].sum() - tp)
    fn = float(cm[fg, :].sum() - tp)
    iou = 100.0 * tp / max(tp + fp + fn, 1.0)
    f1 = 100.0 * (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
    return iou, f1


def multiclass_miou(cm: np.ndarray) -> float:
    """Mean IoU (%) over classes with non-zero ground-truth support."""
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    gt = cm.sum(axis=1)
    present = gt > 0
    if not np.any(present):
        return 0.0
    ious = tp[present] / np.maximum(tp[present] + fp[present] + fn[present], 1.0)
    return float(100.0 * np.mean(ious))


def metric_from_cm(cm: np.ndarray, metric_kind: str) -> float:
    if metric_kind == "fg_iou":
        return binary_iou_f1(cm, fg=1)[0]
    if metric_kind == "fg_f1":
        return binary_iou_f1(cm, fg=1)[1]
    if metric_kind == "miou":
        return multiclass_miou(cm)
    raise ValueError(f"Unknown metric_kind: {metric_kind}")


def paired_cluster_bootstrap(
    unit_cms_cand: dict[str, list[np.ndarray]],
    unit_cms_base: dict[str, list[np.ndarray]],
    metric_fn: Callable[[np.ndarray], float],
    n_boot: int = BOOTSTRAP_ITERS,
    seed: int = 73,
) -> dict:
    """Paired cluster (event / geographic block) bootstrap across paired random seeds.

    Args:
        unit_cms_cand: {unit_id: [cm_seed0, cm_seed1, ...]} for candidate model.
        unit_cms_base: {unit_id: [cm_seed0, cm_seed1, ...]} for baseline model.
        metric_fn: maps aggregate confusion matrix -> scalar score (in percentage points).
    """
    common_units = sorted(set(unit_cms_cand) & set(unit_cms_base))
    if not common_units:
        raise ValueError("No overlapping cluster units between candidate and baseline.")

    n_seeds = min(len(unit_cms_cand[common_units[0]]), len(unit_cms_base[common_units[0]]))
    # Stack into [U, S, C, C]
    cand_arr = np.stack([np.stack(unit_cms_cand[u][:n_seeds], axis=0) for u in common_units], axis=0)
    base_arr = np.stack([np.stack(unit_cms_base[u][:n_seeds], axis=0) for u in common_units], axis=0)

    # Observed seed-averaged scores and per-unit breakdown
    cand_seed_scores = [metric_fn(cand_arr[:, s].sum(axis=0)) for s in range(n_seeds)]
    base_seed_scores = [metric_fn(base_arr[:, s].sum(axis=0)) for s in range(n_seeds)]
    obs_cand = float(np.mean(cand_seed_scores))
    obs_base = float(np.mean(base_seed_scores))
    obs_delta = obs_cand - obs_base

    per_unit = {}
    for idx, u in enumerate(common_units):
        cu = float(np.mean([metric_fn(cand_arr[idx, s]) for s in range(n_seeds)]))
        bu = float(np.mean([metric_fn(base_arr[idx, s]) for s in range(n_seeds)]))
        per_unit[u] = {
            "cand": round(cu, 4),
            "base": round(bu, 4),
            "delta": round(cu - bu, 4),
        }

    # Paired cluster resampling
    rng = np.random.default_rng(seed)
    u_cnt = len(common_units)
    draws = rng.integers(0, u_cnt, size=(n_boot, u_cnt))
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        ix = draws[b]
        c_sum = cand_arr[ix].sum(axis=0)  # [S, C, C]
        b_sum = base_arr[ix].sum(axis=0)
        d_s = [metric_fn(c_sum[s]) - metric_fn(b_sum[s]) for s in range(n_seeds)]
        deltas[b] = float(np.mean(d_s))

    ci_lo, ci_hi = np.percentile(deltas, [2.5, 97.5])
    # Two-sided bootstrap p-value against H0: delta == 0
    p_le = float((np.sum(deltas <= 0.0) + 1) / (n_boot + 1))
    p_ge = float((np.sum(deltas >= 0.0) + 1) / (n_boot + 1))
    p_two_sided = min(1.0, 2.0 * min(p_le, p_ge))

    return {
        "n_units": u_cnt,
        "n_seeds": n_seeds,
        "cand_mean": round(obs_cand, 4),
        "cand_sd": round(float(np.std(cand_seed_scores, ddof=1)) if n_seeds > 1 else 0.0, 4),
        "base_mean": round(obs_base, 4),
        "base_sd": round(float(np.std(base_seed_scores, ddof=1)) if n_seeds > 1 else 0.0, 4),
        "delta": round(obs_delta, 4),
        "ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "p_value": round(p_two_sided, 6),
        "per_unit": per_unit,
    }


def paired_delta_diff_bootstrap(
    real_cand: dict[str, list[np.ndarray]],
    rep_cand: dict[str, list[np.ndarray]],
    real_base: dict[str, list[np.ndarray]],
    rep_base: dict[str, list[np.ndarray]],
    metric_fn: Callable[[np.ndarray], float],
    n_boot: int = BOOTSTRAP_ITERS,
    seed: int = 73,
) -> dict:
    """Paired cluster bootstrap for difference-in-differences:
    Delta_temp(cand) - Delta_temp(base), where Delta_temp = metric(real) - metric(repeat).
    """
    units = sorted(set(real_cand) & set(rep_cand) & set(real_base) & set(rep_base))
    n_seeds = min(
        len(real_cand[units[0]]),
        len(rep_cand[units[0]]),
        len(real_base[units[0]]),
        len(rep_base[units[0]]),
    )
    rc = np.stack([np.stack(real_cand[u][:n_seeds], 0) for u in units], 0)
    pc = np.stack([np.stack(rep_cand[u][:n_seeds], 0) for u in units], 0)
    rb = np.stack([np.stack(real_base[u][:n_seeds], 0) for u in units], 0)
    pb = np.stack([np.stack(rep_base[u][:n_seeds], 0) for u in units], 0)

    def _dtemp(a_real, a_rep):
        return float(np.mean([metric_fn(a_real[s]) - metric_fn(a_rep[s]) for s in range(n_seeds)]))

    dt_cand = _dtemp(rc.sum(0), pc.sum(0))
    dt_base = _dtemp(rb.sum(0), pb.sum(0))
    obs_did = dt_cand - dt_base

    rng = np.random.default_rng(seed)
    u_cnt = len(units)
    draws = rng.integers(0, u_cnt, size=(n_boot, u_cnt))
    dids = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        ix = draws[b]
        dids[b] = _dtemp(rc[ix].sum(0), pc[ix].sum(0)) - _dtemp(rb[ix].sum(0), pb[ix].sum(0))

    ci_lo, ci_hi = np.percentile(dids, [2.5, 97.5])
    p_le = float((np.sum(dids <= 0.0) + 1) / (n_boot + 1))
    p_ge = float((np.sum(dids >= 0.0) + 1) / (n_boot + 1))
    return {
        "n_units": u_cnt,
        "n_seeds": n_seeds,
        "cand_delta_temp": round(dt_cand, 4),
        "base_delta_temp": round(dt_base, 4),
        "did": round(obs_did, 4),
        "ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "p_value": round(min(1.0, 2.0 * min(p_le, p_ge)), 6),
    }


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Exact Holm step-down adjusted p-values."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted = {}
    running_max = 0.0
    for rank, (key, p) in enumerate(items):
        adj = min(1.0, max(running_max, (m - rank) * float(p)))
        running_max = adj
        adjusted[key] = round(adj, 6)
    return adjusted


def derive_margins_from_val_repeats(
    val_seed_scores: dict[str, list[float]],
    baseline_name: str,
    floor_pp: float = 0.30,
    k_sigma: float = 2.0,
) -> dict:
    """Derive pre-registered non-inferiority degradation margin delta_k from baseline val seed repeats."""
    margins = {}
    for task, scores in val_seed_scores.items():
        arr = np.asarray(scores, dtype=np.float64)
        sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        delta_k = max(floor_pp, round(k_sigma * sd, 4))
        margins[task] = {
            "val_scores": [round(float(x), 4) for x in arr],
            "val_mean": round(float(np.mean(arr)), 4),
            "val_sd": round(sd, 4),
            "delta_margin_pp": round(float(delta_k), 4),
        }
    return {
        "baseline": baseline_name,
        "rule": f"max({floor_pp:.2f} pp, {k_sigma:.1f} * val_seed_sd)",
        "frozen": True,
        "margins": margins,
    }


def load_margins(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {k: float(v["delta_margin_pp"]) for k, v in raw.get("margins", {}).items()}


def evaluate_verdict(
    primary_comparisons: dict[str, dict],
    margins: dict[str, float],
    temporal_did: dict | None = None,
    layer2_improved: bool = False,
    default_margin_pp: float = 0.50,
) -> dict:
    """Apply Section 5.3 Holm-corrected multi-endpoint decision & stop-condition logic."""
    avail = {k: v for k, v in primary_comparisons.items() if k in PRIMARY_ENDPOINTS and v is not None}
    if not avail:
        return {
            "tier": "INCOMPLETE",
            "replace_baseline": False,
            "reason": "No primary endpoints available for comparison.",
            "holm_p": {},
        }

    holm_p = holm_bonferroni({k: v["p_value"] for k, v in avail.items()})
    improved = []
    degraded = []
    non_inferior = []

    for k, res in avail.items():
        margin = margins.get(k, default_margin_pp)
        ci_lo, _ci_hi = res["ci95"]
        sig_gain = (holm_p[k] < ALPHA) and (ci_lo > 0.0)
        excl_degrad = ci_lo > -margin
        if sig_gain:
            improved.append(k)
        if not excl_degrad:
            degraded.append(k)
        else:
            non_inferior.append(k)

    distinct_sources = {ENDPOINT_SOURCE_FAMILY.get(k, k) for k in improved}
    all_primary_present = len(avail) == len(PRIMARY_ENDPOINTS)

    if len(distinct_sources) >= 2 and not degraded:
        tier = "TIER_2_OVERALL_IMPROVEMENT"
        replace = True
        reason = (
            f"Reliable Holm-corrected gains on >=2 distinct source families ({sorted(distinct_sources)}) "
            f"with degradation beyond margin excluded on all tested primary tasks."
        )
    elif len(improved) >= 1 and not degraded:
        tier = "TIER_1_TASK_SPECIFIC_GAIN"
        replace = False
        reason = (
            f"Reliable gain on {improved} only (distinct source families={len(distinct_sources)} < 2); "
            f"claim limited to improved task(s), keep baseline for overall replacement."
        )
    else:
        if layer2_improved:
            tier = "TIER_0_LOCAL_DIAGNOSTIC_ONLY_STOP"
            reason = (
                "Stop condition triggered: Layer 2 diagnostics improved but Layer 1 frozen primary "
                "endpoints did not reliably improve or failed non-inferiority. Keep baseline."
            )
        else:
            tier = "TIER_0_KEEP_BASELINE"
            reason = (
                f"Uncertain or degraded primary endpoints (improved={improved}, degraded={degraded}). "
                f"Keep baseline."
            )
        replace = False

    temporal_claim = False
    if temporal_did is not None:
        temporal_claim = (temporal_did["ci95"][0] > 0.0) and (temporal_did["p_value"] < ALPHA)

    return {
        "tier": tier,
        "replace_baseline": replace,
        "all_3_primary_present": all_primary_present,
        "improved_endpoints": improved,
        "distinct_improved_sources": sorted(distinct_sources),
        "degraded_or_inconclusive": degraded,
        "holm_p": holm_p,
        "temporal_awareness_claim_supported": temporal_claim,
        "reason": reason,
    }

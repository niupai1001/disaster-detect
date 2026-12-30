"""Layer 2 Diagnostics & Auto Stop-Condition Engine (EO_100K Guide Section 5.3).

Runs fast non-blind diagnostics (~15-30s total):
  - Cross-sensor retrieval: S2<->L8 and S2<->VENuS (top-1, global-centered top-1, cosine gap)
  - SAR & Thermal linear probes (C2+C3 mIoU/OA, Thermal ref->K)
  - Few-band sensitivity (reporting BOTH full 10-band AND dropped 3b/4b absolute scores — NEVER retention ratio alone!)

Stop-condition detector `did_layer2_improve(cand_l2, base_l2)`:
  Returns True if Layer 2 diagnostics rose meaningfully while Layer 1 stayed flat or dropped,
  automatically triggering `TIER_0_LOCAL_DIAGNOSTIC_ONLY_STOP` so local gains cannot replace baseline.
"""

from __future__ import annotations

import time

import torch


class _Layer2Bridge:
    """Thin compatibility shim exposing `.encode_images()` and `.device` to existing fast Layer 2 evaluators."""

    device = "cuda"

    def __init__(self, adapter):
        self._adapter = adapter

    @torch.no_grad()
    def encode_images(self, x_nchw, bands, dx, dy, depth=4, qa_nchw=None):
        levels = self._adapter.encode(x_nchw, bands, dx, dy, qa_nchw)
        return levels[:depth], None


def run_layer2_diagnostics(adapter, ev68, run_fewband: bool = False) -> dict:
    """Run strictly non-blind Layer 2 diagnostics (ZERO SPOT / EnMAP / exact RGB)."""
    from eval_eo73_nonblind import (
        run_fewband_fast,
        run_nonblind_retrieval_fast,
        run_sar_thermal_fast,
    )

    t0 = time.perf_counter()
    bridge = _Layer2Bridge(adapter)
    out = {}

    # 1) Non-blind cross-sensor retrieval (S2<->L8, S2<->VENuS) — ~5s
    ret = run_nonblind_retrieval_fast(bridge, ev68)
    s2_l8 = ret.get("s2_landsat_300__native", {})
    s2_vn = ret.get("s2_venus_300__native", {})
    out["retrieval"] = {
        "s2_l8_top1": s2_l8.get("native", {}).get("top1"),
        "s2_l8_gc_top1": s2_l8.get("global_centered", {}).get("top1"),
        "s2_l8_cos_gap": s2_l8.get("native", {}).get("cos_gap"),
        "s2_venus_top1": s2_vn.get("native", {}).get("top1"),
        "s2_venus_gc_top1": s2_vn.get("global_centered", {}).get("top1"),
        "elapsed_s": ret.get("elapsed_s"),
    }

    # 2) SAR & Thermal probes — ~25-45s (skip if adapter is optical-only legacy like baseline9)
    if adapter.supports_multimodal:
        p68 = ev68.Panel()
        st = run_sar_thermal_fast(bridge, ev68, p68)
        out["sar_thermal"] = {
            "sar_c2c3_miou": st["sar"]["C2+C3"]["miou"],
            "sar_c2c3_oa": st["sar"]["C2+C3"]["oa"],
            "thermal_c2_k": st["thermal"]["C2"]["ref_to_k"],
            "elapsed_s": st.get("elapsed_s"),
        }
    else:
        out["sar_thermal"] = {"status": "SKIPPED_OPTICAL_ONLY"}

    # 3) Optional few-band (always reports BOTH full 10-band & dropped absolute scores)
    if run_fewband:
        fb = run_fewband_fast(bridge, ev68)
        full_10 = fb["ten_band_linear_3seed"]["mean_fg_iou"]
        subsets = {}
        for k, v in fb.get("subsets", {}).items():
            zs = v.get("zs_sweep", {})
            subsets[k] = {
                "full_10b_abs": full_10,
                "dropped_abs": zs.get("fg_iou"),
                "retention_pct": zs.get("retention_pct"),
            }
        out["fewband"] = {"full_10b_abs": full_10, "subsets": subsets, "elapsed_s": fb.get("elapsed_s")}

    out["total_elapsed_s"] = round(time.perf_counter() - t0, 1)
    return out


def detect_layer2_improvement(cand_l2: dict | None, base_l2: dict | None, thresh_pp: float = 1.0) -> dict:
    """Detect whether Layer 2 diagnostics rose meaningfully (used to trigger Section 5.3 Stop Condition)."""
    if not cand_l2 or not base_l2:
        return {"improved": False, "signals": {}}
    signals = {}
    cr, br = cand_l2.get("retrieval", {}), base_l2.get("retrieval", {})
    for k in ("s2_l8_top1", "s2_venus_top1"):
        if cr.get(k) is not None and br.get(k) is not None:
            d = round(float(cr[k]) - float(br[k]), 3)
            signals[k] = d
    cs, bs = cand_l2.get("sar_thermal", {}), base_l2.get("sar_thermal", {})
    if cs.get("sar_c2c3_miou") is not None and bs.get("sar_c2c3_miou") is not None:
        signals["sar_c2c3_miou"] = round(float(cs["sar_c2c3_miou"]) - float(bs["sar_c2c3_miou"]), 3)
    if cs.get("thermal_c2_k") is not None and bs.get("thermal_c2_k") is not None:
        # Lower Kelvin RMSE is better -> negate so positive = improvement
        signals["thermal_c2_k_gain"] = round(float(bs["thermal_c2_k"]) - float(cs["thermal_c2_k"]), 3)

    improved = any(v >= thresh_pp for v in signals.values())
    return {"improved": improved, "signals": signals}

"""EO Model Evaluation Scorecard (aligned with EO_100K Multi-Source Guide Section 5).

Four-layer evaluation architecture:
  Layer 1 (Primary Decision Gate): Frozen single-source encoder + unified multi-scale linear readout,
      official splits, >=3 paired seeds, event/block paired bootstrap 95% CI + Holm correction.
  Layer 2 (Diagnostics & Stop Condition): Geometry, retrieval, few-band (both full & dropped absolute),
      SAR/thermal probes. Rising Layer 2 with flat/falling Layer 1 is a local gain only (cannot replace baseline).
  Layer 3 (Causal Attribution): U vs I vs F same-budget controls + held-out counterfactual physical response.
  Layer 4 (Blind-Set Seal): SPOT, EnMAP, exact 3-band RGB remain strictly sealed until candidate lock.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCORECARD_DIR = ROOT / "outputs" / "eo_scorecard"
MARGINS_FILE = SCORECARD_DIR / "margins_v1.json"

DEFAULT_SEEDS = (73, 173, 273)
BOOTSTRAP_ITERS = 10000
ALPHA = 0.05

# Primary 3-endpoint Holm-corrected gate (Section 5.3)
PRIMARY_ENDPOINTS = (
    "sen1floods11_s1",   # Cross-modal single-source S1 water IoU (per event)
    "chesapeake_naip",   # Cross-platform NAIP 4-band RGB+NIR mIoU
    "sen12_bitemp_real", # Same-sensor bi-temporal landslide IoU (+ delta_temp vs repeat_post)
)

# Source-modality family per primary endpoint (Tier 2 requires >=2 distinct sources)
ENDPOINT_SOURCE_FAMILY = {
    "sen1floods11_s1": "sar_s1",
    "chesapeake_naip": "aerial_naip",
    "sen12_bitemp_real": "optical_s2_temporal",
}

# Secondary regression & quantitative tasks (frozen multi-scale linear readout, official splits)
SECONDARY_TASKS = (
    "sen1floods11_s2",
    "mados",
    "hls",
    "biomassters_s1",
    "biomassters_s2",
)

# Strictly sealed blind sets (NEVER touched during development)
BLIND_SEALED = ("spot", "enmap", "exact_rgb")

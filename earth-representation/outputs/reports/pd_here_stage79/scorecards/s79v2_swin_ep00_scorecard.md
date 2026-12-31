# EO Evaluation Scorecard — `s79v2_swin_ep00`

- **Checkpoint**: `outputs\pd_here_s60\stage79_v2\s79v2_swin_r0_3k4k\ema_ep00.pt` (`sha256: e65094acbbb2...`)
- **Protocol**: Frozen single-source encoder + unified native-resolution multi-scale linear readout, official splits, seeds `[73, 173, 273]`
- **Total Runtime**: `512.9s` | **Blind sets**: SPOT, EnMAP, exact 3-band RGB strictly sealed.

## Layer 1: Frozen Multi-Scale Linear Readout (Official Splits)

| Task | Status | Metric | Val (Mean ± SD) | Test (Mean ± SD) | Units |
|---|---|---|---:|---:|---:|
| sen12 (post_only) | OK | fg_iou | 6.18 ± 1.21 | 4.87 ± 1.13 | 13 events |
| sen12 (repeat_post) | OK | fg_iou | 9.83 ± 1.04 | 8.68 ± 1.04 | 13 events |
| sen12 (real_bitemp) | OK | fg_iou | 8.66 ± 0.96 | 7.08 ± 1.63 | 13 events |
| **sen12 Δ_temp (real - repeat)** | OK | Δ IoU | -1.17 | -1.60 | 13 events |
| sen1floods11_s1 | OK | fg_iou | 51.32 ± 0.64 | 53.16 ± 4.46 | 10 |
| chesapeake_naip | OK | miou | 58.31 ± 0.08 | 58.02 ± 0.11 | 119 |
| sen1floods11_s2 | OK | fg_iou | 50.58 ± 0.98 | 61.79 ± 0.77 | 10 |
| mados | OK | miou | 50.62 ± 0.52 | 43.81 ± 0.51 | 728 |
| hls | OK | fg_iou | 55.41 ± 0.29 | 51.83 ± 0.14 | 264 |
| biomassters | `MISSING_DATA` | - | - | - | - |

## Layer 2: Non-Blind Diagnostics (Stop-Condition Guard Only)

- **Retrieval**: S2↔L8 `top1=12.0` (`gc=14.83`), S2↔VENµS `top1=74.33` (`gc=77.5`)
- **SAR / Thermal**: `SAR C2+C3 mIoU=38.13`, `Thermal C2=8.0 K`

## Paired Bootstrap Comparison vs `s76_p1_5k16_f`

- **Verdict**: `TIER_0_LOCAL_DIAGNOSTIC_ONLY_STOP` (`replace_baseline=False`, `all_3_primary=True`)
- **Reason**: Stop condition triggered: Layer 2 diagnostics improved but Layer 1 frozen primary endpoints did not reliably improve or failed non-inferiority. Keep baseline.
- **Layer 2 Signals**: `{'improved': True, 'signals': {'s2_l8_top1': -11.17, 's2_venus_top1': 14.5, 'sar_c2c3_miou': 2.59, 'thermal_c2_k_gain': -1.07}}`
- **Temporal Awareness Supported**: `False`

| Endpoint | Candidate | Baseline | Δ (pp) | 95% CI | p-value |
|---|---:|---:|---:|---:|---:|
| sen12_post_only | 4.87 | 17.40 | -12.54 | [-14.58, -8.42] | 0.0002 |
| sen12_repeat_post | 8.68 | 17.49 | -8.82 | [-10.37, -5.99] | 0.0002 |
| sen12_real_bitemp | 7.08 | 16.54 | -9.46 | [-12.77, -5.61] | 0.0002 |
| sen12_delta_temp_did | -1.60 | -0.95 | -0.64 | [-3.34, +1.68] | 0.5975 |
| sen1floods11_s1 | 53.16 | 50.06 | +3.10 | [-3.50, +10.00] | 0.3882 |
| chesapeake_naip | 58.02 | 59.74 | -1.73 | [-2.50, -0.91] | 0.0006 |
| sen1floods11_s2 | 61.79 | 70.02 | -8.24 | [-13.28, -2.45] | 0.0086 |
| mados | 43.81 | 57.90 | -14.09 | [-18.24, -10.09] | 0.0002 |
| hls | 51.83 | 65.90 | -14.07 | [-18.12, -9.88] | 0.0002 |

# EO Evaluation Scorecard — `s79v2_swin_r0_3k4k`

- **Checkpoint**: `outputs\pd_here_s60\stage79_v2\s79v2_swin_r0_3k4k\ema_last.pt` (`sha256: 1ecbf270bdc5...`)
- **Protocol**: Frozen single-source encoder + unified native-resolution multi-scale linear readout, official splits, seeds `[73, 173, 273]`
- **Total Runtime**: `631.0s` | **Blind sets**: SPOT, EnMAP, exact 3-band RGB strictly sealed.

## Layer 1: Frozen Multi-Scale Linear Readout (Official Splits)

| Task | Status | Metric | Val (Mean ± SD) | Test (Mean ± SD) | Units |
|---|---|---|---:|---:|---:|
| sen12 (post_only) | OK | fg_iou | 5.32 ± 3.23 | 4.70 ± 2.87 | 13 events |
| sen12 (repeat_post) | OK | fg_iou | 7.35 ± 1.51 | 6.66 ± 1.29 | 13 events |
| sen12 (real_bitemp) | OK | fg_iou | 8.99 ± 1.27 | 8.33 ± 0.87 | 13 events |
| **sen12 Δ_temp (real - repeat)** | OK | Δ IoU | +1.64 | +1.67 | 13 events |
| sen1floods11_s1 | OK | fg_iou | 55.04 ± 0.46 | 53.45 ± 0.63 | 10 |
| chesapeake_naip | OK | miou | 61.81 ± 0.15 | 61.20 ± 0.15 | 119 |
| sen1floods11_s2 | OK | fg_iou | 52.75 ± 1.20 | 66.43 ± 0.72 | 10 |
| mados | OK | miou | 51.55 ± 1.27 | 45.87 ± 0.16 | 728 |
| hls | OK | fg_iou | 59.22 ± 1.19 | 57.50 ± 1.37 | 264 |
| biomassters | `MISSING_DATA` | - | - | - | - |

## Layer 2: Non-Blind Diagnostics (Stop-Condition Guard Only)

- **Retrieval**: S2↔L8 `top1=5.5` (`gc=5.0`), S2↔VENµS `top1=15.17` (`gc=20.0`)
- **SAR / Thermal**: `SAR C2+C3 mIoU=42.13`, `Thermal C2=7.34 K`

## Paired Bootstrap Comparison vs `s76_p1_5k16_f`

- **Verdict**: `TIER_0_LOCAL_DIAGNOSTIC_ONLY_STOP` (`replace_baseline=False`, `all_3_primary=True`)
- **Reason**: Stop condition triggered: Layer 2 diagnostics improved but Layer 1 frozen primary endpoints did not reliably improve or failed non-inferiority. Keep baseline.
- **Layer 2 Signals**: `{'improved': True, 'signals': {'s2_l8_top1': -17.67, 's2_venus_top1': -44.66, 'sar_c2c3_miou': 6.59, 'thermal_c2_k_gain': -0.41}}`
- **Temporal Awareness Supported**: `False`

| Endpoint | Candidate | Baseline | Δ (pp) | 95% CI | p-value |
|---|---:|---:|---:|---:|---:|
| sen12_post_only | 4.70 | 17.40 | -12.70 | [-15.49, -8.15] | 0.0002 |
| sen12_repeat_post | 6.66 | 17.49 | -10.83 | [-12.88, -7.59] | 0.0002 |
| sen12_real_bitemp | 8.33 | 16.54 | -8.21 | [-11.92, -3.66] | 0.0002 |
| sen12_delta_temp_did | +1.67 | -0.95 | +2.63 | [-1.04, +6.24] | 0.1736 |
| sen1floods11_s1 | 53.45 | 50.06 | +3.38 | [+0.21, +5.86] | 0.0404 |
| chesapeake_naip | 61.20 | 59.74 | +1.45 | [+0.45, +2.53] | 0.0052 |
| sen1floods11_s2 | 66.43 | 70.02 | -3.59 | [-7.90, +0.61] | 0.0820 |
| mados | 45.87 | 57.90 | -12.03 | [-15.94, -7.42] | 0.0002 |
| hls | 57.50 | 65.90 | -8.40 | [-12.45, -4.83] | 0.0002 |

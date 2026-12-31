# EO Evaluation Scorecard — `s79v2_dual_3k4k`

- **Checkpoint**: `outputs\pd_here_s60\stage79_v2\s79v2_dual_3k4k\ema_last.pt` (`sha256: a2a5aaa29794...`)
- **Protocol**: Frozen single-source encoder + unified native-resolution multi-scale linear readout, official splits, seeds `[73, 173, 273]`
- **Total Runtime**: `549.8s` | **Blind sets**: SPOT, EnMAP, exact 3-band RGB strictly sealed.

## Layer 1: Frozen Multi-Scale Linear Readout (Official Splits)

| Task | Status | Metric | Val (Mean ± SD) | Test (Mean ± SD) | Units |
|---|---|---|---:|---:|---:|
| sen12 (post_only) | OK | fg_iou | 3.62 ± 2.13 | 3.27 ± 1.87 | 13 events |
| sen12 (repeat_post) | OK | fg_iou | 5.92 ± 2.01 | 5.61 ± 1.64 | 13 events |
| sen12 (real_bitemp) | OK | fg_iou | 7.12 ± 1.32 | 5.98 ± 1.79 | 13 events |
| **sen12 Δ_temp (real - repeat)** | OK | Δ IoU | +1.20 | +0.37 | 13 events |
| sen1floods11_s1 | OK | fg_iou | 55.74 ± 0.67 | 53.03 ± 0.13 | 10 |
| chesapeake_naip | OK | miou | 57.17 ± 0.05 | 57.18 ± 0.08 | 119 |
| sen1floods11_s2 | OK | fg_iou | 49.14 ± 1.71 | 61.22 ± 1.33 | 10 |
| mados | OK | miou | 46.19 ± 0.63 | 40.62 ± 0.40 | 728 |
| hls | OK | fg_iou | 33.71 ± 0.86 | 28.66 ± 0.51 | 264 |
| biomassters | `MISSING_DATA` | - | - | - | - |

## Layer 2: Non-Blind Diagnostics (Stop-Condition Guard Only)

- **Retrieval**: S2↔L8 `top1=5.17` (`gc=5.67`), S2↔VENµS `top1=33.83` (`gc=38.17`)
- **SAR / Thermal**: `SAR C2+C3 mIoU=39.43`, `Thermal C2=7.4 K`

## Paired Bootstrap Comparison vs `s76_p1_5k16_f`

- **Verdict**: `TIER_0_LOCAL_DIAGNOSTIC_ONLY_STOP` (`replace_baseline=False`, `all_3_primary=True`)
- **Reason**: Stop condition triggered: Layer 2 diagnostics improved but Layer 1 frozen primary endpoints did not reliably improve or failed non-inferiority. Keep baseline.
- **Layer 2 Signals**: `{'improved': True, 'signals': {'s2_l8_top1': -18.0, 's2_venus_top1': -26.0, 'sar_c2c3_miou': 3.89, 'thermal_c2_k_gain': -0.47}}`
- **Temporal Awareness Supported**: `False`

| Endpoint | Candidate | Baseline | Δ (pp) | 95% CI | p-value |
|---|---:|---:|---:|---:|---:|
| sen12_post_only | 3.27 | 17.40 | -14.13 | [-16.73, -9.57] | 0.0002 |
| sen12_repeat_post | 5.61 | 17.49 | -11.88 | [-14.16, -8.28] | 0.0002 |
| sen12_real_bitemp | 5.98 | 16.54 | -10.56 | [-15.62, -5.06] | 0.0002 |
| sen12_delta_temp_did | +0.37 | -0.95 | +1.32 | [-2.60, +4.98] | 0.5353 |
| sen1floods11_s1 | 53.03 | 50.06 | +2.97 | [+1.15, +4.98] | 0.0002 |
| chesapeake_naip | 57.18 | 59.74 | -2.57 | [-3.38, -1.74] | 0.0002 |
| sen1floods11_s2 | 61.22 | 70.02 | -8.80 | [-15.41, -4.47] | 0.0006 |
| mados | 40.62 | 57.90 | -17.28 | [-21.38, -12.96] | 0.0002 |
| hls | 28.66 | 65.90 | -37.23 | [-41.74, -32.40] | 0.0002 |

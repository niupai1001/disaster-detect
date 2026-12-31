# EO Evaluation Scorecard — `s79v2_single_3k4k`

- **Checkpoint**: `outputs\pd_here_s60\stage79_v2\s79v2_single_3k4k\ema_last.pt` (`sha256: fac752bf114a...`)
- **Protocol**: Frozen single-source encoder + unified native-resolution multi-scale linear readout, official splits, seeds `[73, 173, 273]`
- **Total Runtime**: `549.3s` | **Blind sets**: SPOT, EnMAP, exact 3-band RGB strictly sealed.

## Layer 1: Frozen Multi-Scale Linear Readout (Official Splits)

| Task | Status | Metric | Val (Mean ± SD) | Test (Mean ± SD) | Units |
|---|---|---|---:|---:|---:|
| sen12 (post_only) | OK | fg_iou | 3.12 ± 1.45 | 2.64 ± 1.32 | 13 events |
| sen12 (repeat_post) | OK | fg_iou | 6.72 ± 0.96 | 6.30 ± 1.11 | 13 events |
| sen12 (real_bitemp) | OK | fg_iou | 7.65 ± 0.34 | 6.98 ± 0.63 | 13 events |
| **sen12 Δ_temp (real - repeat)** | OK | Δ IoU | +0.93 | +0.68 | 13 events |
| sen1floods11_s1 | OK | fg_iou | 53.10 ± 0.64 | 51.67 ± 0.51 | 10 |
| chesapeake_naip | OK | miou | 54.48 ± 0.13 | 55.26 ± 0.08 | 119 |
| sen1floods11_s2 | OK | fg_iou | 46.83 ± 0.91 | 59.01 ± 0.58 | 10 |
| mados | OK | miou | 42.50 ± 0.11 | 40.62 ± 0.20 | 728 |
| hls | OK | fg_iou | 35.03 ± 0.29 | 26.98 ± 0.22 | 264 |
| biomassters | `MISSING_DATA` | - | - | - | - |

## Layer 2: Non-Blind Diagnostics (Stop-Condition Guard Only)

- **Retrieval**: S2↔L8 `top1=4.83` (`gc=4.83`), S2↔VENµS `top1=30.17` (`gc=38.0`)
- **SAR / Thermal**: `SAR C2+C3 mIoU=40.86`, `Thermal C2=7.3 K`

## Paired Bootstrap Comparison vs `s76_p1_5k16_f`

- **Verdict**: `TIER_0_LOCAL_DIAGNOSTIC_ONLY_STOP` (`replace_baseline=False`, `all_3_primary=True`)
- **Reason**: Stop condition triggered: Layer 2 diagnostics improved but Layer 1 frozen primary endpoints did not reliably improve or failed non-inferiority. Keep baseline.
- **Layer 2 Signals**: `{'improved': True, 'signals': {'s2_l8_top1': -18.34, 's2_venus_top1': -29.66, 'sar_c2c3_miou': 5.32, 'thermal_c2_k_gain': -0.37}}`
- **Temporal Awareness Supported**: `False`

| Endpoint | Candidate | Baseline | Δ (pp) | 95% CI | p-value |
|---|---:|---:|---:|---:|---:|
| sen12_post_only | 2.64 | 17.40 | -14.76 | [-17.67, -9.79] | 0.0002 |
| sen12_repeat_post | 6.30 | 17.49 | -11.20 | [-13.91, -7.29] | 0.0002 |
| sen12_real_bitemp | 6.98 | 16.54 | -9.57 | [-14.00, -4.87] | 0.0002 |
| sen12_delta_temp_did | +0.68 | -0.95 | +1.63 | [-1.77, +4.76] | 0.3622 |
| sen1floods11_s1 | 51.67 | 50.06 | +1.60 | [+0.32, +3.02] | 0.0150 |
| chesapeake_naip | 55.26 | 59.74 | -4.48 | [-5.43, -3.48] | 0.0002 |
| sen1floods11_s2 | 59.01 | 70.02 | -11.01 | [-19.77, -5.53] | 0.0002 |
| mados | 40.62 | 57.90 | -17.28 | [-21.66, -12.95] | 0.0002 |
| hls | 26.98 | 65.90 | -38.92 | [-43.23, -34.31] | 0.0002 |

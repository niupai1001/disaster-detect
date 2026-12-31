# EO Evaluation Scorecard — `s79v2_dinov3_cj_3k4k`

- **Checkpoint**: `outputs\pd_here_s60\stage79_v2\s79v2_dinov3_cj_3k4k\ema_last.pt` (`sha256: 1341b6b9bb71...`)
- **Protocol**: Frozen single-source encoder + unified native-resolution multi-scale linear readout, official splits, seeds `[73]`
- **Total Runtime**: `324.9s` | **Blind sets**: SPOT, EnMAP, exact 3-band RGB strictly sealed.

## Layer 1: Frozen Multi-Scale Linear Readout (Official Splits)

| Task | Status | Metric | Val (Mean ± SD) | Test (Mean ± SD) | Units |
|---|---|---|---:|---:|---:|
| sen12 (post_only) | OK | fg_iou | 5.64 ± 0.00 | 5.34 ± 0.00 | 13 events |
| sen12 (repeat_post) | OK | fg_iou | 7.15 ± 0.00 | 6.75 ± 0.00 | 13 events |
| sen12 (real_bitemp) | OK | fg_iou | 4.84 ± 0.00 | 4.79 ± 0.00 | 13 events |
| **sen12 Δ_temp (real - repeat)** | OK | Δ IoU | -2.31 | -1.97 | 13 events |
| sen1floods11_s1 | OK | fg_iou | 56.95 ± 0.00 | 55.75 ± 0.00 | 10 |
| chesapeake_naip | OK | miou | 57.99 ± 0.00 | 57.61 ± 0.00 | 119 |
| sen1floods11_s2 | OK | fg_iou | 62.73 ± 0.00 | 70.66 ± 0.00 | 10 |
| mados | OK | miou | 45.17 ± 0.00 | 36.08 ± 0.00 | 728 |
| hls | OK | fg_iou | 55.60 ± 0.00 | 44.88 ± 0.00 | 264 |
| biomassters | `MISSING_DATA` | - | - | - | - |

## Layer 2: Non-Blind Diagnostics (Stop-Condition Guard Only)

- **Retrieval**: S2↔L8 `top1=6.0` (`gc=5.33`), S2↔VENµS `top1=58.17` (`gc=65.0`)
- **SAR / Thermal**: `SAR C2+C3 mIoU=41.22`, `Thermal C2=7.53 K`

## Paired Bootstrap Comparison vs `s76_p1_5k16_f`

- **Verdict**: `TIER_0_LOCAL_DIAGNOSTIC_ONLY_STOP` (`replace_baseline=False`, `all_3_primary=True`)
- **Reason**: Stop condition triggered: Layer 2 diagnostics improved but Layer 1 frozen primary endpoints did not reliably improve or failed non-inferiority. Keep baseline.
- **Layer 2 Signals**: `{'improved': True, 'signals': {'s2_l8_top1': -17.17, 's2_venus_top1': -1.66, 'sar_c2c3_miou': 5.68, 'thermal_c2_k_gain': -0.6}}`
- **Temporal Awareness Supported**: `False`

| Endpoint | Candidate | Baseline | Δ (pp) | 95% CI | p-value |
|---|---:|---:|---:|---:|---:|
| sen12_post_only | 5.34 | 18.28 | -12.94 | [-15.86, -8.22] | 0.0002 |
| sen12_repeat_post | 6.75 | 17.96 | -11.20 | [-14.17, -7.10] | 0.0002 |
| sen12_real_bitemp | 4.79 | 15.60 | -10.82 | [-15.63, -5.06] | 0.0002 |
| sen12_delta_temp_did | -1.97 | -2.35 | +0.39 | [-3.89, +3.79] | 0.8239 |
| sen1floods11_s1 | 55.75 | 51.43 | +4.32 | [+0.44, +8.69] | 0.0262 |
| chesapeake_naip | 57.61 | 59.81 | -2.20 | [-3.37, -0.99] | 0.0008 |
| sen1floods11_s2 | 70.66 | 71.07 | -0.41 | [-3.89, +5.08] | 0.8195 |
| mados | 36.08 | 60.29 | -24.21 | [-28.52, -19.96] | 0.0002 |
| hls | 44.88 | 66.04 | -21.16 | [-25.67, -16.50] | 0.0002 |

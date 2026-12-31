# EO Evaluation Scorecard — `s79v3_ep00_fixed`

- **Checkpoint**: `outputs\pd_here_s60\stage79_v3\s79v3_ep00_fixed\ema_0.pt` (`sha256: dc73f42dae34...`)
- **Protocol**: Frozen single-source encoder + unified native-resolution multi-scale linear readout, official splits, seeds `[73]`
- **Total Runtime**: `212.4s` | **Blind sets**: SPOT, EnMAP, exact 3-band RGB strictly sealed.

## Layer 1: Frozen Multi-Scale Linear Readout (Official Splits)

| Task | Status | Metric | Val (Mean ± SD) | Test (Mean ± SD) | Units |
|---|---|---|---:|---:|---:|
| sen12 (post_only) | OK | fg_iou | 7.90 ± 0.00 | 7.35 ± 0.00 | 13 events |
| sen12 (repeat_post) | OK | fg_iou | 5.91 ± 0.00 | 5.28 ± 0.00 | 13 events |
| sen12 (real_bitemp) | OK | fg_iou | 11.24 ± 0.00 | 10.24 ± 0.00 | 13 events |
| **sen12 Δ_temp (real - repeat)** | OK | Δ IoU | +5.33 | +4.96 | 13 events |
| sen1floods11_s1 | OK | fg_iou | 45.44 ± 0.00 | 51.58 ± 0.00 | 10 |
| chesapeake_naip | OK | miou | 37.26 ± 0.00 | 41.47 ± 0.00 | 119 |
| sen1floods11_s2 | OK | fg_iou | 54.26 ± 0.00 | 62.87 ± 0.00 | 10 |
| mados | OK | miou | 28.19 ± 0.00 | 21.77 ± 0.00 | 728 |
| hls | OK | fg_iou | 31.27 ± 0.00 | 29.30 ± 0.00 | 264 |
| biomassters | `MISSING_DATA` | - | - | - | - |

## Layer 2: Non-Blind Diagnostics (Stop-Condition Guard Only)

- **Retrieval**: S2↔L8 `top1=5.0` (`gc=4.67`), S2↔VENµS `top1=45.5` (`gc=50.0`)
- **SAR / Thermal**: `SAR C2+C3 mIoU=37.22`, `Thermal C2=7.96 K`

## Paired Bootstrap Comparison vs `s76_p1_5k16_f`

- **Verdict**: `TIER_0_LOCAL_DIAGNOSTIC_ONLY_STOP` (`replace_baseline=False`, `all_3_primary=True`)
- **Reason**: Stop condition triggered: Layer 2 diagnostics improved but Layer 1 frozen primary endpoints did not reliably improve or failed non-inferiority. Keep baseline.
- **Layer 2 Signals**: `{'improved': True, 'signals': {'s2_l8_top1': -18.17, 's2_venus_top1': -14.33, 'sar_c2c3_miou': 1.68, 'thermal_c2_k_gain': -1.03}}`
- **Temporal Awareness Supported**: `True`

| Endpoint | Candidate | Baseline | Δ (pp) | 95% CI | p-value |
|---|---:|---:|---:|---:|---:|
| sen12_post_only | 7.35 | 18.28 | -10.93 | [-13.27, -7.01] | 0.0002 |
| sen12_repeat_post | 5.28 | 17.96 | -12.68 | [-14.60, -9.18] | 0.0002 |
| sen12_real_bitemp | 10.24 | 15.60 | -5.36 | [-8.50, -1.63] | 0.0014 |
| sen12_delta_temp_did | +4.96 | -2.35 | +7.32 | [+5.11, +9.43] | 0.0002 |
| sen1floods11_s1 | 51.58 | 51.43 | +0.15 | [-16.75, +19.64] | 0.9343 |
| chesapeake_naip | 41.47 | 59.81 | -18.35 | [-20.06, -16.76] | 0.0002 |
| sen1floods11_s2 | 62.87 | 71.07 | -8.20 | [-11.85, -2.94] | 0.0032 |
| mados | 21.77 | 60.29 | -38.51 | [-43.76, -32.90] | 0.0002 |
| hls | 29.30 | 66.04 | -36.74 | [-41.52, -31.49] | 0.0002 |

# EO Evaluation Scorecard — `s79v2_dinov3_ep00`

- **Checkpoint**: `outputs\pd_here_s60\stage79_v2\s79v2_dinov3_r0_3k4k\ema_ep00.pt` (`sha256: 06ffa78e7086...`)
- **Protocol**: Frozen single-source encoder + unified native-resolution multi-scale linear readout, official splits, seeds `[73, 173, 273]`
- **Total Runtime**: `534.0s` | **Blind sets**: SPOT, EnMAP, exact 3-band RGB strictly sealed.

## Layer 1: Frozen Multi-Scale Linear Readout (Official Splits)

| Task | Status | Metric | Val (Mean ± SD) | Test (Mean ± SD) | Units |
|---|---|---|---:|---:|---:|
| sen12 (post_only) | OK | fg_iou | 8.60 ± 1.81 | 7.19 ± 1.97 | 13 events |
| sen12 (repeat_post) | OK | fg_iou | 10.08 ± 1.23 | 9.05 ± 1.53 | 13 events |
| sen12 (real_bitemp) | OK | fg_iou | 9.55 ± 0.59 | 8.42 ± 0.53 | 13 events |
| **sen12 Δ_temp (real - repeat)** | OK | Δ IoU | -0.53 | -0.63 | 13 events |
| sen1floods11_s1 | OK | fg_iou | 52.44 ± 1.76 | 50.79 ± 1.92 | 10 |
| chesapeake_naip | OK | miou | 58.67 ± 0.36 | 59.36 ± 0.35 | 119 |
| sen1floods11_s2 | OK | fg_iou | 50.64 ± 0.97 | 57.59 ± 1.72 | 10 |
| mados | OK | miou | 39.49 ± 0.24 | 42.84 ± 1.30 | 728 |
| hls | OK | fg_iou | 55.07 ± 0.44 | 51.24 ± 0.39 | 264 |
| biomassters | `MISSING_DATA` | - | - | - | - |

## Layer 2: Non-Blind Diagnostics (Stop-Condition Guard Only)

- **Retrieval**: S2↔L8 `top1=7.17` (`gc=8.17`), S2↔VENµS `top1=53.67` (`gc=57.67`)
- **SAR / Thermal**: `SAR C2+C3 mIoU=43.68`, `Thermal C2=8.36 K`

## Paired Bootstrap Comparison vs `s76_p1_5k16_f`

- **Verdict**: `TIER_0_LOCAL_DIAGNOSTIC_ONLY_STOP` (`replace_baseline=False`, `all_3_primary=True`)
- **Reason**: Stop condition triggered: Layer 2 diagnostics improved but Layer 1 frozen primary endpoints did not reliably improve or failed non-inferiority. Keep baseline.
- **Layer 2 Signals**: `{'improved': True, 'signals': {'s2_l8_top1': -16.0, 's2_venus_top1': -6.16, 'sar_c2c3_miou': 8.14, 'thermal_c2_k_gain': -1.43}}`
- **Temporal Awareness Supported**: `False`

| Endpoint | Candidate | Baseline | Δ (pp) | 95% CI | p-value |
|---|---:|---:|---:|---:|---:|
| sen12_post_only | 7.19 | 17.40 | -10.21 | [-12.35, -6.01] | 0.0002 |
| sen12_repeat_post | 9.05 | 17.49 | -8.45 | [-10.07, -5.60] | 0.0002 |
| sen12_real_bitemp | 8.42 | 16.54 | -8.13 | [-10.93, -4.89] | 0.0002 |
| sen12_delta_temp_did | -0.63 | -0.95 | +0.32 | [-1.72, +2.19] | 0.7907 |
| sen1floods11_s1 | 50.79 | 50.06 | +0.72 | [-7.22, +7.39] | 0.8373 |
| chesapeake_naip | 59.36 | 59.74 | -0.38 | [-1.37, +0.53] | 0.4184 |
| sen1floods11_s2 | 57.59 | 70.02 | -12.43 | [-17.48, -8.25] | 0.0002 |
| mados | 42.84 | 57.90 | -15.06 | [-20.37, -10.56] | 0.0002 |
| hls | 51.24 | 65.90 | -14.66 | [-19.56, -9.83] | 0.0002 |

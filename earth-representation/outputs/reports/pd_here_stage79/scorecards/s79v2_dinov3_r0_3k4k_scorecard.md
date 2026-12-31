# EO Evaluation Scorecard — `s79v2_dinov3_r0_3k4k`

- **Checkpoint**: `outputs\pd_here_s60\stage79_v2\s79v2_dinov3_r0_3k4k\ema_last.pt` (`sha256: a70d23d4bcb3...`)
- **Protocol**: Frozen single-source encoder + unified native-resolution multi-scale linear readout, official splits, seeds `[73, 173, 273]`
- **Total Runtime**: `639.7s` | **Blind sets**: SPOT, EnMAP, exact 3-band RGB strictly sealed.

## Layer 1: Frozen Multi-Scale Linear Readout (Official Splits)

| Task | Status | Metric | Val (Mean ± SD) | Test (Mean ± SD) | Units |
|---|---|---|---:|---:|---:|
| sen12 (post_only) | OK | fg_iou | 5.96 ± 1.64 | 5.88 ± 1.75 | 13 events |
| sen12 (repeat_post) | OK | fg_iou | 6.23 ± 3.35 | 5.77 ± 3.30 | 13 events |
| sen12 (real_bitemp) | OK | fg_iou | 7.91 ± 1.01 | 7.65 ± 0.95 | 13 events |
| **sen12 Δ_temp (real - repeat)** | OK | Δ IoU | +1.68 | +1.88 | 13 events |
| sen1floods11_s1 | OK | fg_iou | 54.09 ± 1.71 | 53.95 ± 0.87 | 10 |
| chesapeake_naip | OK | miou | 59.74 ± 0.17 | 58.62 ± 0.16 | 119 |
| sen1floods11_s2 | OK | fg_iou | 57.91 ± 0.73 | 68.71 ± 1.19 | 10 |
| mados | OK | miou | 45.95 ± 0.48 | 39.24 ± 0.22 | 728 |
| hls | OK | fg_iou | 55.37 ± 1.46 | 46.23 ± 0.97 | 264 |
| biomassters | `MISSING_DATA` | - | - | - | - |

## Layer 2: Non-Blind Diagnostics (Stop-Condition Guard Only)

- **Retrieval**: S2↔L8 `top1=5.33` (`gc=5.5`), S2↔VENµS `top1=48.17` (`gc=56.17`)
- **SAR / Thermal**: `SAR C2+C3 mIoU=42.82`, `Thermal C2=7.54 K`

## Paired Bootstrap Comparison vs `s76_p1_5k16_f`

- **Verdict**: `TIER_0_LOCAL_DIAGNOSTIC_ONLY_STOP` (`replace_baseline=False`, `all_3_primary=True`)
- **Reason**: Stop condition triggered: Layer 2 diagnostics improved but Layer 1 frozen primary endpoints did not reliably improve or failed non-inferiority. Keep baseline.
- **Layer 2 Signals**: `{'improved': True, 'signals': {'s2_l8_top1': -17.84, 's2_venus_top1': -11.66, 'sar_c2c3_miou': 7.28, 'thermal_c2_k_gain': -0.61}}`
- **Temporal Awareness Supported**: `False`

| Endpoint | Candidate | Baseline | Δ (pp) | 95% CI | p-value |
|---|---:|---:|---:|---:|---:|
| sen12_post_only | 5.88 | 17.40 | -11.52 | [-14.89, -6.68] | 0.0002 |
| sen12_repeat_post | 5.77 | 17.49 | -11.72 | [-14.04, -8.09] | 0.0002 |
| sen12_real_bitemp | 7.65 | 16.54 | -8.89 | [-12.70, -4.80] | 0.0002 |
| sen12_delta_temp_did | +1.88 | -0.95 | +2.83 | [-0.27, +5.37] | 0.0710 |
| sen1floods11_s1 | 53.95 | 50.06 | +3.89 | [+0.39, +7.65] | 0.0246 |
| chesapeake_naip | 58.62 | 59.74 | -1.12 | [-2.13, -0.00] | 0.0492 |
| sen1floods11_s2 | 68.71 | 70.02 | -1.31 | [-4.92, +3.49] | 0.5259 |
| mados | 39.24 | 57.90 | -18.65 | [-22.56, -14.76] | 0.0002 |
| hls | 46.23 | 65.90 | -19.67 | [-23.98, -15.30] | 0.0002 |

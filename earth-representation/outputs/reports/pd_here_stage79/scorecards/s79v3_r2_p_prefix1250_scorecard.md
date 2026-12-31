# EO Evaluation Scorecard — `s79v3_r2_p_prefix1250`

- **Checkpoint**: `outputs\pd_here_s60\stage79_v3\s79v3_r2_p_prefix1250\ema_1250.pt` (`sha256: afe6ff31668d...`)
- **Protocol**: Frozen single-source encoder + unified native-resolution multi-scale linear readout, official splits, seeds `[73]`
- **Total Runtime**: `225.7s` | **Blind sets**: SPOT, EnMAP, exact 3-band RGB strictly sealed.

## Layer 1: Frozen Multi-Scale Linear Readout (Official Splits)

| Task | Status | Metric | Val (Mean ± SD) | Test (Mean ± SD) | Units |
|---|---|---|---:|---:|---:|
| sen12 (post_only) | OK | fg_iou | 8.88 ± 0.00 | 8.81 ± 0.00 | 13 events |
| sen12 (repeat_post) | OK | fg_iou | 6.05 ± 0.00 | 5.76 ± 0.00 | 13 events |
| sen12 (real_bitemp) | OK | fg_iou | 9.49 ± 0.00 | 8.87 ± 0.00 | 13 events |
| **sen12 Δ_temp (real - repeat)** | OK | Δ IoU | +3.45 | +3.11 | 13 events |
| sen1floods11_s1 | OK | fg_iou | 48.00 ± 0.00 | 54.11 ± 0.00 | 10 |
| chesapeake_naip | OK | miou | 40.57 ± 0.00 | 44.63 ± 0.00 | 119 |
| sen1floods11_s2 | OK | fg_iou | 55.70 ± 0.00 | 62.85 ± 0.00 | 10 |
| mados | OK | miou | 29.02 ± 0.00 | 23.86 ± 0.00 | 728 |
| hls | OK | fg_iou | 36.84 ± 0.00 | 29.17 ± 0.00 | 264 |
| biomassters | `MISSING_DATA` | - | - | - | - |

## Layer 2: Non-Blind Diagnostics (Stop-Condition Guard Only)

- **Retrieval**: S2↔L8 `top1=3.5` (`gc=3.83`), S2↔VENµS `top1=59.0` (`gc=59.83`)
- **SAR / Thermal**: `SAR C2+C3 mIoU=40.62`, `Thermal C2=7.75 K`

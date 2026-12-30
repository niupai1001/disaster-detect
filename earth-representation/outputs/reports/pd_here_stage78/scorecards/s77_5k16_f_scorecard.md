# EO Evaluation Scorecard — `s77_5k16_f`

- **Checkpoint**: `outputs\pd_here_s60\stage77\s77_5k16_f\ema_last.pt` (`sha256: a3dbb518f41d...`)
- **Protocol**: Frozen single-source encoder + unified native-resolution multi-scale linear readout, official splits, seeds `[73, 173, 273]`
- **Total Runtime**: `345.4s` | **Blind sets**: SPOT, EnMAP, exact 3-band RGB strictly sealed.

## Layer 1: Frozen Multi-Scale Linear Readout (Official Splits)

| Task | Status | Metric | Val (Mean ± SD) | Test (Mean ± SD) | Units |
|---|---|---|---:|---:|---:|
| sen12 (post_only) | OK | fg_iou | 6.21 ± 1.77 | 5.72 ± 1.75 | 13 events |
| sen12 (repeat_post) | OK | fg_iou | 7.03 ± 0.80 | 6.54 ± 0.72 | 13 events |
| sen12 (real_bitemp) | OK | fg_iou | 9.97 ± 0.78 | 9.03 ± 0.71 | 13 events |
| **sen12 Δ_temp (real - repeat)** | OK | Δ IoU | +2.94 | +2.49 | 13 events |
| sen1floods11_s1 | OK | fg_iou | 27.77 ± 2.74 | 26.74 ± 3.28 | 10 |
| chesapeake_naip | OK | miou | 43.42 ± 0.03 | 44.12 ± 0.06 | 119 |
| sen1floods11_s2 | OK | fg_iou | 41.58 ± 0.97 | 55.37 ± 0.67 | 10 |
| mados | OK | miou | 33.41 ± 0.91 | 26.69 ± 0.34 | 728 |
| hls | OK | fg_iou | 21.81 ± 0.53 | 13.50 ± 0.31 | 264 |
| biomassters | `MISSING_DATA` | - | - | - | - |

## Layer 2: Non-Blind Diagnostics (Stop-Condition Guard Only)

- **Retrieval**: S2↔L8 `top1=2.33` (`gc=1.67`), S2↔VENµS `top1=16.5` (`gc=20.33`)
- **SAR / Thermal**: `SAR C2+C3 mIoU=36.95`, `Thermal C2=7.66 K`

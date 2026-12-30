# EO Evaluation Scorecard — `s77_ep00`

- **Checkpoint**: `outputs\pd_here_s60\stage77\ema_ep00.pt` (`sha256: 372f2d1c465c...`)
- **Protocol**: Frozen single-source encoder + unified native-resolution multi-scale linear readout, official splits, seeds `[73, 173, 273]`
- **Total Runtime**: `335.7s` | **Blind sets**: SPOT, EnMAP, exact 3-band RGB strictly sealed.

## Layer 1: Frozen Multi-Scale Linear Readout (Official Splits)

| Task | Status | Metric | Val (Mean ± SD) | Test (Mean ± SD) | Units |
|---|---|---|---:|---:|---:|
| sen12 (post_only) | OK | fg_iou | 5.20 ± 0.43 | 5.21 ± 0.43 | 13 events |
| sen12 (repeat_post) | OK | fg_iou | 4.03 ± 2.02 | 3.54 ± 1.74 | 13 events |
| sen12 (real_bitemp) | OK | fg_iou | 7.44 ± 1.09 | 6.05 ± 0.71 | 13 events |
| **sen12 Δ_temp (real - repeat)** | OK | Δ IoU | +3.41 | +2.51 | 13 events |
| sen1floods11_s1 | OK | fg_iou | 41.03 ± 0.55 | 42.03 ± 0.37 | 10 |
| chesapeake_naip | OK | miou | 37.90 ± 0.04 | 39.88 ± 0.06 | 119 |
| sen1floods11_s2 | OK | fg_iou | 35.66 ± 0.64 | 51.64 ± 0.45 | 10 |
| mados | OK | miou | 29.90 ± 0.29 | 26.38 ± 0.04 | 728 |
| hls | OK | fg_iou | 20.93 ± 2.89 | 15.45 ± 2.44 | 264 |
| biomassters | `MISSING_DATA` | - | - | - | - |

## Layer 2: Non-Blind Diagnostics (Stop-Condition Guard Only)

- **Retrieval**: S2↔L8 `top1=2.17` (`gc=2.17`), S2↔VENµS `top1=6.83` (`gc=8.0`)
- **SAR / Thermal**: `SAR C2+C3 mIoU=31.32`, `Thermal C2=7.75 K`

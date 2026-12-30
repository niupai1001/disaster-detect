# EO Evaluation Scorecard — `s78_ep00`

- **Checkpoint**: `outputs\pd_here_s60\stage78\ema_ep00.pt` (`sha256: 3843f9cd1b2e...`)
- **Protocol**: Frozen single-source encoder + unified native-resolution multi-scale linear readout, official splits, seeds `[73, 173, 273]`
- **Total Runtime**: `410.5s` | **Blind sets**: SPOT, EnMAP, exact 3-band RGB strictly sealed.

## Layer 1: Frozen Multi-Scale Linear Readout (Official Splits)

| Task | Status | Metric | Val (Mean ± SD) | Test (Mean ± SD) | Units |
|---|---|---|---:|---:|---:|
| sen12 (post_only) | OK | fg_iou | 15.42 ± 0.11 | 13.84 ± 0.02 | 13 events |
| sen12 (repeat_post) | OK | fg_iou | 13.46 ± 0.90 | 12.41 ± 0.89 | 13 events |
| sen12 (real_bitemp) | OK | fg_iou | 16.23 ± 0.31 | 14.28 ± 0.35 | 13 events |
| **sen12 Δ_temp (real - repeat)** | OK | Δ IoU | +2.77 | +1.87 | 13 events |
| sen1floods11_s1 | OK | fg_iou | 49.79 ± 0.13 | 47.38 ± 0.88 | 10 |
| chesapeake_naip | OK | miou | 56.00 ± 0.26 | 56.78 ± 0.16 | 119 |
| sen1floods11_s2 | OK | fg_iou | 70.00 ± 1.28 | 73.71 ± 1.09 | 10 |
| mados | OK | miou | 48.82 ± 1.14 | 48.63 ± 0.20 | 728 |
| hls | OK | fg_iou | 58.88 ± 0.65 | 51.73 ± 0.38 | 264 |
| biomassters | `MISSING_DATA` | - | - | - | - |

## Layer 2: Non-Blind Diagnostics (Stop-Condition Guard Only)

- **Retrieval**: S2↔L8 `top1=18.5` (`gc=21.5`), S2↔VENµS `top1=60.67` (`gc=66.5`)
- **SAR / Thermal**: `SAR C2+C3 mIoU=40.31`, `Thermal C2=7.56 K`

# EO Evaluation Scorecard — `s79_5k16_f`

- **Checkpoint**: `outputs\pd_here_s60\stage79\s79_5k16_f\ema_last.pt` (`sha256: 1c27ecd1413c...`)
- **Protocol**: Frozen single-source encoder + unified native-resolution multi-scale linear readout, official splits, seeds `[73, 173, 273]`
- **Total Runtime**: `325.1s` | **Blind sets**: SPOT, EnMAP, exact 3-band RGB strictly sealed.

## Layer 1: Frozen Multi-Scale Linear Readout (Official Splits)

| Task | Status | Metric | Val (Mean ± SD) | Test (Mean ± SD) | Units |
|---|---|---|---:|---:|---:|
| sen12 (post_only) | OK | fg_iou | 17.15 ± 1.85 | 16.59 ± 1.78 | 13 events |
| sen12 (repeat_post) | OK | fg_iou | 16.80 ± 3.38 | 16.29 ± 2.79 | 13 events |
| sen12 (real_bitemp) | OK | fg_iou | 19.34 ± 2.15 | 18.12 ± 1.84 | 13 events |
| **sen12 Δ_temp (real - repeat)** | OK | Δ IoU | +2.54 | +1.83 | 13 events |
| sen1floods11_s1 | OK | fg_iou | 50.31 ± 0.55 | 50.16 ± 0.73 | 10 |
| chesapeake_naip | OK | miou | 58.86 ± 0.08 | 60.08 ± 0.10 | 119 |
| sen1floods11_s2 | OK | fg_iou | 68.81 ± 0.84 | 70.10 ± 0.75 | 10 |
| mados | OK | miou | 59.45 ± 0.41 | 59.66 ± 0.74 | 728 |
| hls | OK | fg_iou | 69.80 ± 0.11 | 65.62 ± 0.44 | 264 |
| biomassters | `MISSING_DATA` | - | - | - | - |

## Layer 2: Non-Blind Diagnostics (Stop-Condition Guard Only)

- **Retrieval**: S2↔L8 `top1=21.83` (`gc=26.0`), S2↔VENµS `top1=59.0` (`gc=66.33`)
- **SAR / Thermal**: `SAR C2+C3 mIoU=34.88`, `Thermal C2=6.92 K`

# EO Evaluation Scorecard — `s76_p1_5k16_f`

- **Checkpoint**: `outputs\pd_here_s60\stage76_p1\s76_p1_5k16_f\ema_last.pt` (`sha256: 356ecf4d18df...`)
- **Protocol**: Frozen single-source encoder + unified native-resolution multi-scale linear readout, official splits, seeds `[73, 173, 273]`
- **Total Runtime**: `278.9s` | **Blind sets**: SPOT, EnMAP, exact 3-band RGB strictly sealed.

## Layer 1: Frozen Multi-Scale Linear Readout (Official Splits)

| Task | Status | Metric | Val (Mean ± SD) | Test (Mean ± SD) | Units |
|---|---|---|---:|---:|---:|
| sen12 (post_only) | OK | fg_iou | 18.32 ± 1.20 | 17.40 ± 1.21 | 13 events |
| sen12 (repeat_post) | OK | fg_iou | 18.41 ± 0.65 | 17.49 ± 0.80 | 13 events |
| sen12 (real_bitemp) | OK | fg_iou | 18.41 ± 2.48 | 16.54 ± 1.70 | 13 events |
| **sen12 Δ_temp (real - repeat)** | OK | Δ IoU | +0.00 | -0.95 | 13 events |
| sen1floods11_s1 | OK | fg_iou | 50.33 ± 0.90 | 50.06 ± 1.18 | 10 |
| chesapeake_naip | OK | miou | 58.97 ± 0.09 | 59.74 ± 0.10 | 119 |
| sen1floods11_s2 | OK | fg_iou | 68.06 ± 0.96 | 70.02 ± 0.95 | 10 |
| mados | OK | miou | 58.52 ± 0.67 | 57.90 ± 3.40 | 728 |
| hls | OK | fg_iou | 69.48 ± 0.42 | 65.90 ± 0.13 | 264 |
| biomassters | `MISSING_DATA` | - | - | - | - |

## Layer 2: Non-Blind Diagnostics (Stop-Condition Guard Only)

- **Retrieval**: S2↔L8 `top1=23.17` (`gc=29.33`), S2↔VENµS `top1=59.83` (`gc=67.33`)
- **SAR / Thermal**: `SAR C2+C3 mIoU=35.54`, `Thermal C2=6.93 K`

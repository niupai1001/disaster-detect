# EO Evaluation Scorecard — `s76_5k16_i`

- **Checkpoint**: `outputs\pd_here_s60\stage76\s76_5k16_i\ema_last.pt` (`sha256: 4453c620a484...`)
- **Protocol**: Frozen single-source encoder + unified native-resolution multi-scale linear readout, official splits, seeds `[73, 173, 273]`
- **Total Runtime**: `291.5s` | **Blind sets**: SPOT, EnMAP, exact 3-band RGB strictly sealed.

## Layer 1: Frozen Multi-Scale Linear Readout (Official Splits)

| Task | Status | Metric | Val (Mean ± SD) | Test (Mean ± SD) | Units |
|---|---|---|---:|---:|---:|
| sen12 (post_only) | OK | fg_iou | 18.57 ± 1.09 | 17.50 ± 0.87 | 13 events |
| sen12 (repeat_post) | OK | fg_iou | 16.23 ± 2.39 | 15.09 ± 2.57 | 13 events |
| sen12 (real_bitemp) | OK | fg_iou | 18.34 ± 0.32 | 16.56 ± 0.26 | 13 events |
| **sen12 Δ_temp (real - repeat)** | OK | Δ IoU | +2.11 | +1.47 | 13 events |
| sen1floods11_s1 | OK | fg_iou | 50.46 ± 1.29 | 49.52 ± 2.05 | 10 |
| chesapeake_naip | OK | miou | 58.80 ± 0.04 | 59.58 ± 0.10 | 119 |
| sen1floods11_s2 | OK | fg_iou | 68.51 ± 0.95 | 69.90 ± 0.68 | 10 |
| mados | OK | miou | 60.97 ± 0.66 | 58.40 ± 1.23 | 728 |
| hls | OK | fg_iou | 68.90 ± 0.45 | 66.50 ± 0.14 | 264 |
| biomassters | `MISSING_DATA` | - | - | - | - |

## Layer 2: Non-Blind Diagnostics (Stop-Condition Guard Only)

- **Retrieval**: S2↔L8 `top1=28.17` (`gc=31.33`), S2↔VENµS `top1=63.67` (`gc=68.0`)
- **SAR / Thermal**: `SAR C2+C3 mIoU=37.61`, `Thermal C2=6.89 K`

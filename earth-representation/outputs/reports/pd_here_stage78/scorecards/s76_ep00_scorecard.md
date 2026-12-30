# EO Evaluation Scorecard — `s76_ep00`

- **Checkpoint**: `outputs\pd_here_s60\stage76\ema_ep00.pt` (`sha256: a9bcbbecdc0c...`)
- **Protocol**: Frozen single-source encoder + unified native-resolution multi-scale linear readout, official splits, seeds `[73, 173, 273]`
- **Total Runtime**: `243.9s` | **Blind sets**: SPOT, EnMAP, exact 3-band RGB strictly sealed.

## Layer 1: Frozen Multi-Scale Linear Readout (Official Splits)

| Task | Status | Metric | Val (Mean ± SD) | Test (Mean ± SD) | Units |
|---|---|---|---:|---:|---:|
| sen12 (post_only) | OK | fg_iou | 16.36 ± 0.15 | 15.59 ± 0.11 | 13 events |
| sen12 (repeat_post) | OK | fg_iou | 13.99 ± 1.18 | 13.60 ± 1.35 | 13 events |
| sen12 (real_bitemp) | OK | fg_iou | 17.03 ± 0.09 | 15.96 ± 0.05 | 13 events |
| **sen12 Δ_temp (real - repeat)** | OK | Δ IoU | +3.04 | +2.36 | 13 events |
| sen1floods11_s1 | OK | fg_iou | 49.47 ± 0.52 | 50.68 ± 0.46 | 10 |
| chesapeake_naip | OK | miou | 57.33 ± 0.09 | 57.79 ± 0.04 | 119 |
| sen1floods11_s2 | OK | fg_iou | 66.83 ± 0.67 | 68.03 ± 0.60 | 10 |
| mados | OK | miou | 61.87 ± 1.68 | 58.59 ± 1.03 | 728 |
| hls | OK | fg_iou | 69.22 ± 0.25 | 62.74 ± 0.44 | 264 |
| biomassters | `MISSING_DATA` | - | - | - | - |

## Layer 2: Non-Blind Diagnostics (Stop-Condition Guard Only)

- **Retrieval**: S2↔L8 `top1=13.67` (`gc=14.33`), S2↔VENµS `top1=37.33` (`gc=47.67`)
- **SAR / Thermal**: `SAR C2+C3 mIoU=35.78`, `Thermal C2=7.39 K`

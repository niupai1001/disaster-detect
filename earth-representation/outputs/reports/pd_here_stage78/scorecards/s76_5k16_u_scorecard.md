# EO Evaluation Scorecard — `s76_5k16_u`

- **Checkpoint**: `outputs\pd_here_s60\stage76\s76_5k16_u\ema_last.pt` (`sha256: 5a1d169c366d...`)
- **Protocol**: Frozen single-source encoder + unified native-resolution multi-scale linear readout, official splits, seeds `[73, 173, 273]`
- **Total Runtime**: `199.8s` | **Blind sets**: SPOT, EnMAP, exact 3-band RGB strictly sealed.

## Layer 1: Frozen Multi-Scale Linear Readout (Official Splits)

| Task | Status | Metric | Val (Mean ± SD) | Test (Mean ± SD) | Units |
|---|---|---|---:|---:|---:|
| sen12 (post_only) | OK | fg_iou | 17.32 ± 1.71 | 16.39 ± 1.65 | 13 events |
| sen12 (repeat_post) | OK | fg_iou | 18.13 ± 0.95 | 17.06 ± 0.87 | 13 events |
| sen12 (real_bitemp) | OK | fg_iou | 18.59 ± 2.16 | 17.44 ± 2.16 | 13 events |
| **sen12 Δ_temp (real - repeat)** | OK | Δ IoU | +0.46 | +0.38 | 13 events |
| sen1floods11_s1 | OK | fg_iou | 50.31 ± 0.43 | 49.91 ± 0.81 | 10 |
| chesapeake_naip | OK | miou | 58.80 ± 0.02 | 59.54 ± 0.10 | 119 |
| sen1floods11_s2 | OK | fg_iou | 68.82 ± 0.85 | 70.44 ± 0.81 | 10 |
| mados | OK | miou | 55.97 ± 1.47 | 55.41 ± 3.36 | 728 |
| hls | OK | fg_iou | 69.41 ± 0.25 | 65.99 ± 0.08 | 264 |
| biomassters | `MISSING_DATA` | - | - | - | - |

## Layer 2: Non-Blind Diagnostics (Stop-Condition Guard Only)

- **Retrieval**: S2↔L8 `top1=21.17` (`gc=23.83`), S2↔VENµS `top1=53.5` (`gc=60.5`)
- **SAR / Thermal**: `SAR C2+C3 mIoU=34.89`, `Thermal C2=6.9 K`

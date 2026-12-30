# EO Evaluation Scorecard — `s77_5k16_u`

- **Checkpoint**: `outputs\pd_here_s60\stage77\s77_5k16_u\ema_last.pt` (`sha256: db77c56ab1e7...`)
- **Protocol**: Frozen single-source encoder + unified native-resolution multi-scale linear readout, official splits, seeds `[73, 173, 273]`
- **Total Runtime**: `318.0s` | **Blind sets**: SPOT, EnMAP, exact 3-band RGB strictly sealed.

## Layer 1: Frozen Multi-Scale Linear Readout (Official Splits)

| Task | Status | Metric | Val (Mean ± SD) | Test (Mean ± SD) | Units |
|---|---|---|---:|---:|---:|
| sen12 (post_only) | OK | fg_iou | 5.01 ± 2.95 | 4.33 ± 2.68 | 13 events |
| sen12 (repeat_post) | OK | fg_iou | 5.62 ± 1.62 | 5.03 ± 1.91 | 13 events |
| sen12 (real_bitemp) | OK | fg_iou | 10.49 ± 1.49 | 9.45 ± 1.25 | 13 events |
| **sen12 Δ_temp (real - repeat)** | OK | Δ IoU | +4.87 | +4.42 | 13 events |
| sen1floods11_s1 | OK | fg_iou | 24.48 ± 4.71 | 21.86 ± 5.39 | 10 |
| chesapeake_naip | OK | miou | 41.59 ± 0.03 | 42.67 ± 0.03 | 119 |
| sen1floods11_s2 | OK | fg_iou | 40.58 ± 1.09 | 53.78 ± 1.14 | 10 |
| mados | OK | miou | 30.83 ± 0.78 | 23.55 ± 0.66 | 728 |
| hls | OK | fg_iou | 14.57 ± 0.47 | 11.79 ± 0.17 | 264 |
| biomassters | `MISSING_DATA` | - | - | - | - |

## Layer 2: Non-Blind Diagnostics (Stop-Condition Guard Only)

- **Retrieval**: S2↔L8 `top1=2.33` (`gc=2.17`), S2↔VENµS `top1=18.0` (`gc=19.33`)
- **SAR / Thermal**: `SAR C2+C3 mIoU=34.21`, `Thermal C2=7.69 K`

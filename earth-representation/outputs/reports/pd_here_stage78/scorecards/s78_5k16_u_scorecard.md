# EO Evaluation Scorecard — `s78_5k16_u`

- **Checkpoint**: `outputs\pd_here_s60\stage78\s78_5k16_u\ema_last.pt` (`sha256: 54b7ca385f31...`)
- **Protocol**: Frozen single-source encoder + unified native-resolution multi-scale linear readout, official splits, seeds `[73, 173, 273]`
- **Total Runtime**: `663.5s` | **Blind sets**: SPOT, EnMAP, exact 3-band RGB strictly sealed.

## Layer 1: Frozen Multi-Scale Linear Readout (Official Splits)

| Task | Status | Metric | Val (Mean ± SD) | Test (Mean ± SD) | Units |
|---|---|---|---:|---:|---:|
| sen12 (post_only) | OK | fg_iou | 15.32 ± 0.19 | 15.05 ± 0.19 | 13 events |
| sen12 (repeat_post) | OK | fg_iou | 15.20 ± 1.41 | 14.75 ± 1.26 | 13 events |
| sen12 (real_bitemp) | OK | fg_iou | 16.97 ± 0.38 | 15.58 ± 0.20 | 13 events |
| **sen12 Δ_temp (real - repeat)** | OK | Δ IoU | +1.77 | +0.82 | 13 events |
| sen1floods11_s1 | OK | fg_iou | 47.15 ± 0.71 | 48.23 ± 1.17 | 10 |
| chesapeake_naip | OK | miou | 53.59 ± 0.13 | 54.16 ± 0.09 | 119 |
| sen1floods11_s2 | OK | fg_iou | 70.25 ± 0.84 | 73.84 ± 0.71 | 10 |
| mados | OK | miou | 47.42 ± 1.08 | 38.50 ± 0.36 | 728 |
| hls | OK | fg_iou | 56.81 ± 0.40 | 51.52 ± 0.36 | 264 |
| biomassters | `MISSING_DATA` | - | - | - | - |

## Layer 2: Non-Blind Diagnostics (Stop-Condition Guard Only)

- **Retrieval**: S2↔L8 `top1=10.0` (`gc=11.0`), S2↔VENµS `top1=38.0` (`gc=43.5`)
- **SAR / Thermal**: `SAR C2+C3 mIoU=38.36`, `Thermal C2=7.26 K`

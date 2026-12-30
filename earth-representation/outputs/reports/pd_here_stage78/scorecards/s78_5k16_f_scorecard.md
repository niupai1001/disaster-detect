# EO Evaluation Scorecard — `s78_5k16_f`

- **Checkpoint**: `outputs\pd_here_s60\stage78\s78_5k16_f\ema_last.pt` (`sha256: dc19952727a2...`)
- **Protocol**: Frozen single-source encoder + unified native-resolution multi-scale linear readout, official splits, seeds `[73, 173, 273]`
- **Total Runtime**: `332.2s` | **Blind sets**: SPOT, EnMAP, exact 3-band RGB strictly sealed.

## Layer 1: Frozen Multi-Scale Linear Readout (Official Splits)

| Task | Status | Metric | Val (Mean ± SD) | Test (Mean ± SD) | Units |
|---|---|---|---:|---:|---:|
| sen12 (post_only) | OK | fg_iou | 15.32 ± 0.40 | 14.77 ± 0.44 | 13 events |
| sen12 (repeat_post) | OK | fg_iou | 16.01 ± 0.15 | 15.45 ± 0.19 | 13 events |
| sen12 (real_bitemp) | OK | fg_iou | 17.64 ± 0.95 | 16.43 ± 0.60 | 13 events |
| **sen12 Δ_temp (real - repeat)** | OK | Δ IoU | +1.63 | +0.97 | 13 events |
| sen1floods11_s1 | OK | fg_iou | 46.91 ± 1.96 | 48.69 ± 1.81 | 10 |
| chesapeake_naip | OK | miou | 54.26 ± 0.04 | 54.86 ± 0.02 | 119 |
| sen1floods11_s2 | OK | fg_iou | 70.47 ± 1.10 | 73.11 ± 0.77 | 10 |
| mados | OK | miou | 51.65 ± 1.23 | 42.04 ± 0.60 | 728 |
| hls | OK | fg_iou | 58.84 ± 0.08 | 53.94 ± 0.33 | 264 |
| biomassters | `MISSING_DATA` | - | - | - | - |

## Layer 2: Non-Blind Diagnostics (Stop-Condition Guard Only)

- **Retrieval**: S2↔L8 `top1=10.5` (`gc=11.83`), S2↔VENµS `top1=42.83` (`gc=51.67`)
- **SAR / Thermal**: `SAR C2+C3 mIoU=41.72`, `Thermal C2=7.14 K`

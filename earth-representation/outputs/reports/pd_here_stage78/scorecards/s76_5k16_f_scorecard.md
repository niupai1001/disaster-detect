# EO Evaluation Scorecard — `s76_5k16_f`

- **Checkpoint**: `outputs\pd_here_s60\stage76\s76_5k16_f\ema_last.pt` (`sha256: 6226743eaa93...`)
- **Protocol**: Frozen single-source encoder + unified native-resolution multi-scale linear readout, official splits, seeds `[73, 173, 273]`
- **Total Runtime**: `281.0s` | **Blind sets**: SPOT, EnMAP, exact 3-band RGB strictly sealed.

## Layer 1: Frozen Multi-Scale Linear Readout (Official Splits)

| Task | Status | Metric | Val (Mean ± SD) | Test (Mean ± SD) | Units |
|---|---|---|---:|---:|---:|
| sen12 (post_only) | OK | fg_iou | 18.04 ± 1.15 | 17.39 ± 1.00 | 13 events |
| sen12 (repeat_post) | OK | fg_iou | 16.72 ± 1.86 | 16.02 ± 1.57 | 13 events |
| sen12 (real_bitemp) | OK | fg_iou | 16.14 ± 0.85 | 14.97 ± 0.22 | 13 events |
| **sen12 Δ_temp (real - repeat)** | OK | Δ IoU | -0.57 | -1.04 | 13 events |
| sen1floods11_s1 | OK | fg_iou | 49.49 ± 0.86 | 49.99 ± 1.48 | 10 |
| chesapeake_naip | OK | miou | 59.11 ± 0.03 | 59.69 ± 0.10 | 119 |
| sen1floods11_s2 | OK | fg_iou | 68.70 ± 1.00 | 70.15 ± 0.84 | 10 |
| mados | OK | miou | 61.06 ± 0.96 | 54.90 ± 4.50 | 728 |
| hls | OK | fg_iou | 71.08 ± 0.78 | 65.91 ± 0.15 | 264 |
| biomassters | `MISSING_DATA` | - | - | - | - |

## Layer 2: Non-Blind Diagnostics (Stop-Condition Guard Only)

- **Retrieval**: S2↔L8 `top1=21.33` (`gc=24.5`), S2↔VENµS `top1=54.0` (`gc=62.0`)
- **SAR / Thermal**: `SAR C2+C3 mIoU=38.69`, `Thermal C2=6.9 K`

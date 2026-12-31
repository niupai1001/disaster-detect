# EO Evaluation Scorecard — `s79v2_swin_cj_3k4k`

- **Checkpoint**: `outputs\pd_here_s60\stage79_v2\s79v2_swin_cj_3k4k\ema_last.pt` (`sha256: 549b75077937...`)
- **Protocol**: Frozen single-source encoder + unified native-resolution multi-scale linear readout, official splits, seeds `[73]`
- **Total Runtime**: `273.9s` | **Blind sets**: SPOT, EnMAP, exact 3-band RGB strictly sealed.

## Layer 1: Frozen Multi-Scale Linear Readout (Official Splits)

| Task | Status | Metric | Val (Mean ± SD) | Test (Mean ± SD) | Units |
|---|---|---|---:|---:|---:|
| sen12 (post_only) | OK | fg_iou | 8.55 ± 0.00 | 7.69 ± 0.00 | 13 events |
| sen12 (repeat_post) | OK | fg_iou | 9.65 ± 0.00 | 8.83 ± 0.00 | 13 events |
| sen12 (real_bitemp) | OK | fg_iou | 6.63 ± 0.00 | 6.25 ± 0.00 | 13 events |
| **sen12 Δ_temp (real - repeat)** | OK | Δ IoU | -3.01 | -2.59 | 13 events |
| sen1floods11_s1 | OK | fg_iou | 55.29 ± 0.00 | 53.80 ± 0.00 | 10 |
| chesapeake_naip | OK | miou | 61.94 ± 0.00 | 61.08 ± 0.00 | 119 |
| sen1floods11_s2 | OK | fg_iou | 56.70 ± 0.00 | 66.99 ± 0.00 | 10 |
| mados | OK | miou | 51.88 ± 0.00 | 44.86 ± 0.00 | 728 |
| hls | OK | fg_iou | 60.42 ± 0.00 | 59.05 ± 0.00 | 264 |
| biomassters | `MISSING_DATA` | - | - | - | - |

## Layer 2: Non-Blind Diagnostics (Stop-Condition Guard Only)

- **Retrieval**: S2↔L8 `top1=3.67` (`gc=3.67`), S2↔VENµS `top1=18.17` (`gc=20.33`)
- **SAR / Thermal**: `SAR C2+C3 mIoU=42.19`, `Thermal C2=7.32 K`

## Paired Bootstrap Comparison vs `s76_p1_5k16_f`

- **Verdict**: `TIER_0_LOCAL_DIAGNOSTIC_ONLY_STOP` (`replace_baseline=False`, `all_3_primary=True`)
- **Reason**: Stop condition triggered: Layer 2 diagnostics improved but Layer 1 frozen primary endpoints did not reliably improve or failed non-inferiority. Keep baseline.
- **Layer 2 Signals**: `{'improved': True, 'signals': {'s2_l8_top1': -19.5, 's2_venus_top1': -41.66, 'sar_c2c3_miou': 6.65, 'thermal_c2_k_gain': -0.39}}`
- **Temporal Awareness Supported**: `False`

| Endpoint | Candidate | Baseline | Δ (pp) | 95% CI | p-value |
|---|---:|---:|---:|---:|---:|
| sen12_post_only | 7.69 | 18.28 | -10.59 | [-13.64, -6.28] | 0.0002 |
| sen12_repeat_post | 8.83 | 17.96 | -9.12 | [-11.06, -6.05] | 0.0002 |
| sen12_real_bitemp | 6.25 | 15.60 | -9.36 | [-12.96, -5.32] | 0.0002 |
| sen12_delta_temp_did | -2.59 | -2.35 | -0.23 | [-2.23, +1.57] | 0.8773 |
| sen1floods11_s1 | 53.80 | 51.43 | +2.37 | [-0.23, +4.90] | 0.0774 |
| chesapeake_naip | 61.08 | 59.81 | +1.27 | [+0.27, +2.32] | 0.0138 |
| sen1floods11_s2 | 66.99 | 71.07 | -4.08 | [-7.94, -0.90] | 0.0150 |
| mados | 44.86 | 60.29 | -15.43 | [-19.56, -10.49] | 0.0002 |
| hls | 59.05 | 66.04 | -6.99 | [-10.98, -3.45] | 0.0002 |

# PD-HERE Stage 79 实现、结果与审查归档（v2 / v2.1 / v3 / Joint v6–v17）

本目录归档 Stage 79 阶段（含早期 Stage 79 v2/v2.1 3K/4K 对比、Stage 79 v3 审查归档，以及重构后的 **Stage 79 Joint v6–v17** 完整源码、官方重建光谱曲线、第 0 步、短程与 14,000 步完整实测 JSON 证据）。所有大体积 `.pt` 权重与本地训练缓存仅保存在本地，不随仓库推送。

> **当前状态（Joint v15–v17）**：
> - **v15（完整源跨观测前向 + 零锚定统一物理读出 `Response`）**：单臂 `j_cj` 跑满 14,000 步，4K 均值 **`60.88%`**（光学四项 `62.50%`，MADOS `59.27`），14K 回落至 **`59.33%`**（光学四项 `60.14%`）；诊断定位 `10×` 静态 `self_f` 梯度主导与单景非满格采样偏斜。
> - **v16（双流解耦 4 档支持分层采样 + 独立多尺度中心化监督 + 在线双控制器 + WSD `4e-5 / 1e-4`）**：69 单测与 13/13 Gate 0 全通，覆盖 `17,301` 可用边 / `18` 跨载荷方向；双臂在 1,500 / 2,400 步触发深层塌缩熔断；11 组反事实消融钉死根因为 75% 空间空洞上的 `centered_errors` 零收缩、移除 FPN 锚定及热身期控制器提前更新。
> - **v17（恢复四级 FPN 物理读出 + 直接每格 `deep_2/deep_3` + 轻 `0.10×band_local` + 热身期冻结控制器，双卡 `P-U` vs `P-J` 零坍缩跑满 14,000 步）**：
>   - **`v17_u`（纯单景 `P-U`）**：4K 五任务均值 **`60.95%`**（光学 `63.02%`）→ **14K 升至 `63.09%`（较第 0 步 `+9.18`）、光学四项 `63.60%`（超过同预算 Baseline 9 的 `63.41%`）**；S1 `61.05` / NAIP `56.75` / S2 `74.29` / MADOS `57.55` / HLS `65.81`；S2 `C2` 景内光谱差 $R^2$ 达 **`0.713 / 0.719`**。
>   - **`v17_j_cj`（完整跨观测 `P-J`）**：4K 五任务均值 **`60.98%`**（S1 `54.74`、HLS `64.33` 均优于 `u`），14K 回落至 **`57.98%`**（光学 `58.38%`，落后 `v17_u` `-5.11`）；实测显示其深层站间能量占比（`between%`）放大且 HLS 14K `C3` 线性探针 `train/val` 落差达 `+20.08 pp`（`v17_u` 仅 `+3.53 pp`）。

## 核心文档与证据索引
- **Stage 79 Joint v15–v17 演进、坍缩修复与 14,000 步双臂对照报告**：[`docs/PD_HERE_Stage79/STAGE79_JOINT_V15_V17_REPORT.md`](../../../docs/PD_HERE_Stage79/STAGE79_JOINT_V15_V17_REPORT.md)
- **Joint v17 结构化实测归档（Gate 0 + 双臂 `u`/`j_cj` 4K/14K 分层验证与诊断 + `h1_summary.json` + `history_summary.json` + `trajectory_and_hls_gap.json`）**：[`joint_v17/`](joint_v17/) · [`joint_v17/s79joint_v17_u/`](joint_v17/s79joint_v17_u/) · [`joint_v17/s79joint_v17_j_cj/`](joint_v17/s79joint_v17_j_cj/) · [`joint_v17/trajectory_and_hls_gap.json`](joint_v17/trajectory_and_hls_gap.json)
- **Joint v16 结构化实测归档（Gate 0 + 采样规划 + 双臂熔断前完整 `history.json`）**：[`joint_v16/`](joint_v16/) · [`joint_v16/delivery_report.json`](joint_v16/delivery_report.json)
- **Joint v15 结构化实测归档（Gate 0 + 4K/8K/14K 验证与诊断 + `h1_summary.json` + `history_summary.json`）**：[`joint_v15/`](joint_v15/) · [`joint_v15/s79joint_v15_single_4k/`](joint_v15/s79joint_v15_single_4k/)
- **Stage 79 Joint v13–v14 塌缩归因、机制重构与 4,000 步双臂实测报告**：[`docs/PD_HERE_Stage79/STAGE79_JOINT_V13_V14_REPORT.md`](../../../docs/PD_HERE_Stage79/STAGE79_JOINT_V13_V14_REPORT.md)
- **Joint v14 结构化实测归档（双臂 Gate 0 + 2K/4K 验证与诊断 + `history.json` + HLS/MADOS 跨层诊断）**：[`joint_v14/`](joint_v14/) · [`joint_v14/s79joint_v14_single_llrd_4k/`](joint_v14/s79joint_v14_single_llrd_4k/) · [`joint_v14/s79joint_v14_xband_int_llrd_4k/`](joint_v14/s79joint_v14_xband_int_llrd_4k/) · [`joint_v14/hls_mados_diagnostics.json`](joint_v14/hls_mados_diagnostics.json)
- **Joint v13 结构化实测归档（双臂 Gate 0 + 500/熔断验证与历史 + `q1`/`q2` 2K 机制验证）**：[`joint_v13/`](joint_v13/) · [`joint_v13/s79joint_v13_single_1e4_8k/`](joint_v13/s79joint_v13_single_1e4_8k/) · [`joint_v13/s79joint_v13_xband_int_1e4_8k/`](joint_v13/s79joint_v13_xband_int_1e4_8k/) · [`joint_v13/proof_runs/`](joint_v13/proof_runs/)
- **Stage 79 Joint v11–v12 实测复盘、跨代逐层诊断与 Codex 联合讨论报告**：[`docs/PD_HERE_Stage79/STAGE79_JOINT_V11_V12_REPORT.md`](../../../docs/PD_HERE_Stage79/STAGE79_JOINT_V11_V12_REPORT.md)
- **Joint v12 结构化实测归档（第 0 步门禁 + 1,250 / 1,950 步验证 + 跨代逐层与漂移 JSON）**：[`joint_v12/`](joint_v12/) · [`joint_v12/s79joint_ep00_base_xband_phys_73/`](joint_v12/s79joint_ep00_base_xband_phys_73/) · [`joint_v12/s79joint_v12_xband_pj4k/`](joint_v12/s79joint_v12_xband_pj4k/) · [`joint_v12/cross_generation_per_level_and_drift.json`](joint_v12/cross_generation_per_level_and_drift.json)
- **Joint v11 结构化实测归档（第 0 步门禁 + 4,000 步 `single` / `dual` 对照）**：[`joint_v11/`](joint_v11/) · [`joint_v11/delivery_report.json`](joint_v11/delivery_report.json) · [`joint_v11/s79joint_v11_single_pj4k/`](joint_v11/s79joint_v11_single_pj4k/) · [`joint_v11/s79joint_v11_dual_pj4k/`](joint_v11/s79joint_v11_dual_pj4k/)
- **Stage 79 Joint v6–v10 演进与短程实测报告**：[`docs/PD_HERE_Stage79/STAGE79_JOINT_V6_V10_REPORT.md`](../../../docs/PD_HERE_Stage79/STAGE79_JOINT_V6_V10_REPORT.md)
- **Joint v10 结构化实测归档（第 0 步门禁 + 短程 1,250 / 2,250 / 2,400 步验证与诊断）**：[`joint_v10/`](joint_v10/) · [`joint_v10/delivery_report.json`](joint_v10/delivery_report.json) · [`joint_v10/s79joint_v10_base_pj4k/`](joint_v10/s79joint_v10_base_pj4k/) · [`joint_v10/s79joint_v10_shallow_pj4k/`](joint_v10/s79joint_v10_shallow_pj4k/)
- **Joint v9 同口径对照归档**：[`joint_v9/`](joint_v9/)
- **Stage 79 v3 问题复核、用户批评与设计偏离审查报告**：[`docs/PD_HERE_Stage79/STAGE79_V3_AUDIT_AND_CRITIQUE.md`](../../../docs/PD_HERE_Stage79/STAGE79_V3_AUDIT_AND_CRITIQUE.md)
- **Stage 79 v2 / v2.1 实验现状与复盘报告**：[`docs/PD_HERE_Stage79/STAGE79_V2_STATUS_REPORT.md`](../../../docs/PD_HERE_Stage79/STAGE79_V2_STATUS_REPORT.md)
- **Stage 79 v3 代码**：[`scripts/pd_here_stage79_v3/`](../../../scripts/pd_here_stage79_v3/) · [`train_stage79_v3.py`](../../../scripts/train_stage79_v3.py) · [`eval_stage79_v3.py`](../../../scripts/eval_stage79_v3.py) · [`gate79_v3.py`](../../../scripts/gate79_v3.py)
- **Stage 79 v2 代码（v3 只读复用层）**：[`scripts/pd_here_stage79_v2/`](../../../scripts/pd_here_stage79_v2/) · [`train_stage79_v2.py`](../../../scripts/train_stage79_v2.py) · [`eval_stage79_v2.py`](../../../scripts/eval_stage79_v2.py) · [`gate79_v2.py`](../../../scripts/gate79_v2.py)
- **Stage 79 v3 结果与门控数据**：[`v3/preflight.json`](v3/preflight.json) · [`v3/census.json`](v3/census.json) · [`v3/stats_v3.json`](v3/stats_v3.json) · [`v3/s79v3_ep00_fixed/probe.json`](v3/s79v3_ep00_fixed/probe.json) · [`v3/s79v3_r2_p_prefix1250/`](v3/s79v3_r2_p_prefix1250/)
- **第 0 步只读控制诊断汇总**：[`diagnostics/step0_controlled_diagnostics.json`](diagnostics/step0_controlled_diagnostics.json)
- **Stage 79 全套评测卡汇总（v1 / v2 / v2.1 / v3）**：[`scorecards/scorecard_summary.json`](scorecards/scorecard_summary.json) · [`scorecards/`](scorecards/)
- **本地权重 SHA256 清单**：[`checkpoint_inventory.json`](checkpoint_inventory.json)

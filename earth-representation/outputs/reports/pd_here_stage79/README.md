# PD-HERE Stage 79 实现、结果与审查归档（v2 / v2.1 / v3 / Joint v6–v21）

本目录归档 Stage 79 阶段（含早期 Stage 79 v2/v2.1、v3 审查归档，以及 **Stage 79 Joint v6–v20b** 源码、官方重建光谱曲线、完整实测 JSON 证据、冻结诊断与机制快检 v21 报告）。所有大体积 `.pt` 权重与本地训练缓存仅保存在本地，不随仓库推送。

> **当前状态（Joint v18–v20b 与机制快检 v21，转向第一性原理清洁重构）**：
> - **v18（双折校准冻结读出 + 12K 分叉等曝光 16K）**：`u_eq` 与 `j_fix` 五项分割基本持平（seed 73：`62.97%` vs `62.59%`；3 种子：`62.15%` vs `62.15%`），新鲜 `C2` 岭回归无有效增量且真实 S1 自读反相。
> - **v19（空间去均值 Cross-JEPA，14K）**：`v19_u`（seed 73 `63.09%` / 3 种子 `62.06%`，327→38 `VV/VH 0.2395 / 0.3039`）全面领先 `v19_xjepa`（`61.14% / 60.72%`，`VV/VH 0.2072 / 0.2783`），去常数仍保留零均值位置模板（跨站异模态同位 Top1 `25.89%`）。
> - **v20 / v20b（Route A EMA 条件对比 / Route B 去 FIFO 批内对比，14K）**：均跌至 `59.21% / 59.00%`（seed 73）与 `59.26% / 58.56%`（3 种子），`VV/VH` 跌至 `0.1510–0.2264`；冻结诊断证实同景+跨站负样本编码了画布坐标（跨站异模态同位 Top1 `99.49% / 99.87%`）与整景背景，独立裁剪下错位同画布相似度高于真实世界重合。
> - **机制快检 v21（排查记录，未过线）**：冻结 `v19_u` 仅训源端残差，328 站 234 连通组 3 折 OOF `VV/VH` 均值 `0.1532 → 0.1680`（`+0.0148`），未过 `+0.02` 且检出采样/掩码漏洞。现已冻结旧版并转向无手工常数、三轴有效物理编码、两阶段保护式结构与单种子唯一主表的清洁重构（见 `docs/DESIGN.md`）。

## 核心文档与证据索引
- **Stage 79 Joint v18–v20b 复盘、冻结诊断与机制快检 v21 报告**：[`docs/PD_HERE_Stage79/STAGE79_JOINT_V18_V21_REPORT.md`](../../../docs/PD_HERE_Stage79/STAGE79_JOINT_V18_V21_REPORT.md)
- **Joint v20 / v20b / 冻结诊断 / 机制快检 v21 结构化实测归档**：[`joint_v20/`](joint_v20/) · [`joint_v20/v20_acceptance_summary.json`](joint_v20/v20_acceptance_summary.json) · [`joint_v20/frozen_diagnostics_v20.json`](joint_v20/frozen_diagnostics_v20.json) · [`joint_v20/mech_check_v21/mech_check_v21_report.json`](joint_v20/mech_check_v21/mech_check_v21_report.json)
- **Joint v19 结构化实测归档**：[`joint_v19/`](joint_v19/) · [`joint_v19/v19_acceptance_summary.json`](joint_v19/v19_acceptance_summary.json)
- **Joint v18 结构化实测归档**：[`joint_v18/`](joint_v18/) · [`joint_v18/v18_acceptance_summary.json`](joint_v18/v18_acceptance_summary.json)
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

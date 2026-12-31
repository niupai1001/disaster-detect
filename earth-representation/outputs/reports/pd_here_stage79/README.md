# PD-HERE Stage 79 实现、结果与审查归档（v2 / v2.1 / v3 / Joint v6–v14）

本目录归档 Stage 79 阶段（含早期 Stage 79 v2/v2.1 3K/4K 对比、Stage 79 v3 审查归档，以及重构后的 **Stage 79 Joint v6–v14** 完整源码、官方重建光谱曲线、第 0 步与短程训练实测 JSON 证据）。所有大体积 `.pt` 权重与本地训练缓存仅保存在本地，不随仓库推送。

> **当前状态（Joint v13–v14）**：
> - **v13（移除 8 槽岭回归，统一 `1e-4` 主干峰值，`xband_integral` vs `single`）**：双臂 13/13 Gate 0 全通，但分别在第 1,050 / 1,350 步触发深层塌缩中止（熔断 EMA 均值 `53.63% / 54.79%`）；16 组反事实与 2,000 步验证运行（`q1 57.31%` / `q2 57.32%`）+ Codex 联合复核定位了四项 Stage 73B 机制缺口。
> - **v14（补齐等可见率多尺度空谱掩蔽 + 条件化 `SelfLatentHead` 与 `L2[-1]` 梯度校准 + 单位 RMS `mask` 与共享动态重建核 + 浅深分层学习率，无塌缩跑满 4,000 步）**：
>   - **`v14 single`（4K）**：五任务均值升至 **`59.48%`**（较第 0 步 `+4.62`，为 Stage 76 以来最高），S1 `49.53` / NAIP `55.87` / S2 `73.86`（2K `75.00`） / **MADOS `58.53`（`+12.03`）** / HLS `59.62`；HLS 跨层冗余 $R^2(\mathrm{C0+C1}\to\mathrm{C2})$ 从 `q2` 的 `0.697` 降至 **`0.318`**，深层边际增益 **`+8.99 pp`**。
>   - **`v14 xband_integral`（4K）**：五任务均值 **`58.03%`**（`+4.02`），**S1 `55.99`（`+13.92`）** 领先 `single` `+6.46`，但 MADOS `48.54` 落后 `-9.99`（浅层有效秩被压缩）且步时/显存约 `2×`。
>   - **待决问题**：HLS 在两臂上仍较第 0 步跌 `-3.67 / -3.71`（未达预设 `≥62%`），暂不自动续训至 8,000 步，待先做 HLS 只读归因或确认续训。

## 核心文档与证据索引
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

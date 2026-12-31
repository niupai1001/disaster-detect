# PD-HERE Stage 79 实现、结果与审查归档（v2 / v2.1 / v3 / Joint v6–v10）

本目录归档 Stage 79 阶段（含早期 Stage 79 v2/v2.1 3K/4K 对比、Stage 79 v3 审查归档，以及重构后的 **Stage 79 Joint v6–v10** 完整源码、官方重建光谱曲线、第 0 步与短程训练实测 JSON 证据）。所有大体积 `.pt` 权重与本地训练缓存仅保存在本地，不随仓库推送。

> **当前状态（Joint v10）**：已修复官方 Sentinel-2 / Landsat SRF 响应曲线并完成统一物理描述与记录级通道绑定（5 类真实观测预训练/评测双路径误差全为 `0.0`、核余弦 `1.000000`）。在同口径短程对照中，`v10_base`（2,250 步）验证均值升至 `56.11%`（较 `v9_base` 净高 `+1.95`），且两路跨源阶段 HLS 均止跌反弹（`+2.51 / +2.72`）；但纯单景重建前缀仍使 HLS 在前 1,250 步跌近 5 分，且无反塌缩约束的深层潜变量蒸馏仍在 2,250 / 2,400 步触发 `C3` 余弦保护线，说明物理身份修复有效但尚未解决训练目标根因。

## 核心文档与证据索引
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

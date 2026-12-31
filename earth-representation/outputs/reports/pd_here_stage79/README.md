# PD-HERE Stage 79 实现、结果与审查归档（v2 / v2.1 / v3）

本目录归档 Stage 79 阶段（含 Stage 79 v2/v2.1 3K/4K 对比实验，以及当前 Stage 79 v3 的完整源码、第 0 步与第 1,250 步实测结果、问题复核与设计偏离审查报告）。所有大体积 `.pt` 权重与 21 MB `manifest.json` 仅保存在本地，不随仓库推送。

> **当前状态**：Stage 79 v3 仓库当前实现在第 0 步即存在严重多光谱坍塌（`HLS=29.30`、`MADOS=21.77`），已暂停正式训练，待回归三轴连续物理描述与超网络动态卷积核后再重构。

## 核心文档与证据索引
- **Stage 79 v3 问题复核、用户批评与设计偏离审查报告**：[`docs/PD_HERE_Stage79/STAGE79_V3_AUDIT_AND_CRITIQUE.md`](../../../docs/PD_HERE_Stage79/STAGE79_V3_AUDIT_AND_CRITIQUE.md)
- **Stage 79 v2 / v2.1 实验现状与复盘报告**：[`docs/PD_HERE_Stage79/STAGE79_V2_STATUS_REPORT.md`](../../../docs/PD_HERE_Stage79/STAGE79_V2_STATUS_REPORT.md)
- **Stage 79 v3 代码**：[`scripts/pd_here_stage79_v3/`](../../../scripts/pd_here_stage79_v3/) · [`train_stage79_v3.py`](../../../scripts/train_stage79_v3.py) · [`eval_stage79_v3.py`](../../../scripts/eval_stage79_v3.py) · [`gate79_v3.py`](../../../scripts/gate79_v3.py)
- **Stage 79 v2 代码（v3 只读复用层）**：[`scripts/pd_here_stage79_v2/`](../../../scripts/pd_here_stage79_v2/) · [`train_stage79_v2.py`](../../../scripts/train_stage79_v2.py) · [`eval_stage79_v2.py`](../../../scripts/eval_stage79_v2.py) · [`gate79_v2.py`](../../../scripts/gate79_v2.py)
- **Stage 79 v3 结果与门控数据**：[`v3/preflight.json`](v3/preflight.json) · [`v3/census.json`](v3/census.json) · [`v3/stats_v3.json`](v3/stats_v3.json) · [`v3/s79v3_ep00_fixed/probe.json`](v3/s79v3_ep00_fixed/probe.json) · [`v3/s79v3_r2_p_prefix1250/`](v3/s79v3_r2_p_prefix1250/)
- **第 0 步只读控制诊断汇总**：[`diagnostics/step0_controlled_diagnostics.json`](diagnostics/step0_controlled_diagnostics.json)
- **Stage 79 全套评测卡汇总（v1 / v2 / v2.1 / v3）**：[`scorecards/scorecard_summary.json`](scorecards/scorecard_summary.json) · [`scorecards/`](scorecards/)
- **本地权重 SHA256 清单**：[`checkpoint_inventory.json`](checkpoint_inventory.json)

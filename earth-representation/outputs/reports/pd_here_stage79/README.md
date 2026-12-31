# PD-HERE Stage 79 实现、结果与审查归档（v2 / v2.1 / v3 / Joint v6–v12）

本目录归档 Stage 79 阶段（含早期 Stage 79 v2/v2.1 3K/4K 对比、Stage 79 v3 审查归档，以及重构后的 **Stage 79 Joint v6–v12** 完整源码、官方重建光谱曲线、第 0 步与短程训练实测 JSON 证据）。所有大体积 `.pt` 权重与本地训练缓存仅保存在本地，不随仓库推送。

> **当前状态（Joint v11–v12）**：
> - **v11（`single` vs `dual`，4,000 步完整跑完）**：`v11_single` 五任务验证均值升至 **`57.34%`**（S1 `48.86` / NAIP `53.83` / S2 `73.47` / MADOS `48.59` / HLS `61.94`），`v11_dual` 为 `56.21%`（S1 `45.54` / NAIP `55.06` / S2 `74.33` / MADOS `48.59` / HLS `57.54`），但 MADOS / HLS 仍落后无 RGB 历史强模型 `Stage 68`（`62.88 / 73.68`）与 `Stage 73B`（`66.11 / 71.84`）。
> - **v12（`XBandEntry`，58 项单测与 13/13 Gate 0 全通）**：物理距离引导跨波段注意力 + 8 槽连续物理岭回归聚合将 MADOS 入口 `tok` 层暗水 NDWI 线性 $R^2$ 从 `V11` 的 `0.045` 恢复至 **`0.962`**；训练在第 1,950 步触发高余弦退化保护中止（均值 `54.01%`：S1 `48.89` / NAIP `51.24` / S2 `71.68` / MADOS `45.74` / HLS `52.50`）。
> - **跨代逐层（C0–C3）与 Swin 权重漂移诊断 + Codex 联合复核结论**：实测证明无 RGB 历史强模型 `Stage 68` / `Stage 73B` 在第 0 步均显著弱于 `V11/V12`（HLS `46.88 / 53.18`、MADOS `38.87 / 41.85`），其 +19~+27 分收益来自以 `1e-4` 主干学习率让 Swin 四阶段演化 `4.1%–8.5%`；而 `V11/V12` 沿用了 `Stage 76` 保守 `1e-5` 主干学习率（漂移仅 `0.4%–0.7%` / `0.07%–0.16%`）。下一轮暂停改入口，保留 `XBandEntry`，待确认后从同一第 1,250 步前缀启动 `1e-5` vs `1e-4` 主干学习率 8,000 步单变量对照。

## 核心文档与证据索引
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

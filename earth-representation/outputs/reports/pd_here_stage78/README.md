# PD-HERE Stage 78 实验结果与审计归档

本目录保存 Stage 78（`joint_observation_v2` / 内容双线性外积入口）等量 5K / 16 轮对照、独立交叉审核及最新 Stage 76 Phase 1A（`huber_unc` 单变量损失修复）的可追溯结果。所有大体积 `.pt` 权重和原始数据仅保存在本地，不随仓库推送。

## 核心文档与数据索引
- **完整设计与结果报告**：[`docs/PD_HERE_Stage78_Bilinear_Entry/DESIGN_AND_RESULTS.md`](../../../docs/PD_HERE_Stage78_Bilinear_Entry/DESIGN_AND_RESULTS.md)
- **独立交叉审查与配对 Bootstrap 附表**：[`audit78_independent_review.md`](audit78_independent_review.md)
- **工程门禁 Gate 0 验证**：[`gate0_verified.json`](gate0_verified.json) · [`compare.json`](compare.json) · [`additional.json`](additional.json)
- **Stage 78 训练状态与历史**：[`s78_5k16_u/status.json`](s78_5k16_u/status.json) · [`s78_5k16_u/history.json`](s78_5k16_u/history.json) · [`s78_5k16_f/status.json`](s78_5k16_f/status.json) · [`s78_5k16_f/history.json`](s78_5k16_f/history.json)
- **Stage 78 H1 跨观测物理审计摘要**：[`s78_5k16_f/h1_summary.json`](s78_5k16_f/h1_summary.json)
- **最新 Stage 76 P1A (`huber_unc`) 对照**：[`stage76_p1/gate0_verified.json`](stage76_p1/gate0_verified.json) · [`stage76_p1/s76_p1_5k16_f_status.json`](stage76_p1/s76_p1_5k16_f_status.json) · [`stage76_p1/s76_p1_5k16_f_h1_summary.json`](stage76_p1/s76_p1_5k16_f_h1_summary.json)
- **跨代评测卡汇总（Stage 76 / 77 / 78 / 76-P1A，原始 + 标准化 + Layer 2）**：[`scorecards/scorecard_summary.json`](scorecards/scorecard_summary.json)
- **本地检查点 SHA256 清单**：[`checkpoint_inventory.json`](checkpoint_inventory.json)

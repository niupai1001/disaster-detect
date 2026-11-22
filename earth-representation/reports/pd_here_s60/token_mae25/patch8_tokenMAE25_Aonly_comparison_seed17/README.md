# PD-HERE 整 Token MAE，A25% 子集对照

两种结构使用可学习位置表、直接 Patch 投影、合并解码、seed17 和相同的 2,000 TRAIN／272 VAL。每景在 QA 有效 Token 中随机抽样，跨所有波段共享。两次跨波段组在两层空间 ViT 之间增加一个含 FFN 的跨波段块。两组共用模块的初始参数一致。所有评估使用同一逐景验证掩码。

| 跨波段次数 | 参数 | 最佳轮 | 最佳验证 MSE | 末轮验证 MSE | 最后十轮均值 | 训练＋验证 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 7,268,864 | 31 | 0.00234921 | 0.00280479 | 0.00292258 | 8.23 分钟 |
| 2 | 9,043,328 | 44 | 0.00149997 | 0.00185266 | 0.00177776 | 15.09 分钟 |

## 结果文件

- `results.csv` 含训练、验证最佳与末轮损失、参数和耗时。`epochs.csv` 为逐轮记录，`timings.csv` 为各设备上的直接与优化执行实测。
- `parents.csv` 为 272 个验证父景的逐景遮盖 MSE；`paired.csv` 中差值为两次减一次，95% 区间按来源对父景配对重采样，反映固定权重的验证样本变化。
- `shared_footprints.csv` 按父景、波段及产品网格 GSD 记录原生像元对可见和隐藏位置的共同贡献。`overlap_summary.csv` 按来源或 GSD 汇总。任一原生像元也参与可见输入即计入 any_shared。fully_shared 要求该目标位置的全部有效足迹面积来自也被用于可见输入的原生像元。`overlap_errors.csv` 按有效波段像元数加权报告共享／独立足迹误差，训练及主要验证分数则按 Patch 和父景等权。
- `core_texture.csv` 在 224 网格上仅比较两端都被遮盖且 QA 有效的相邻像元，分块内与跨 8×8 边界，按波段再按父景等权。表中 grad_corr 为梯度相关，repeated_phase_r2 为块内周期模板在另一组棋盘位置的预测梯度解释率。
- `core_last.png`、`extensions_last.png` 为第 50 轮固定图，`core_best.png`、`extensions_best.png` 分别使用各架构自己的最佳轮。同景、同波段共用源图色阶，完整图保留可见观测，并在目标处填入预测。残差为预测减真值。
- `prediction_spectral{1,2}_{best,last}.npz` 保存所有 272 景。键 `p000` 起依序对应 `token_targets.json` 的父景。每个数组形状为 [被遮盖 Patch 数，产品波段数，64]，按 hidden_indices 顺序和产品波段原始顺序，块内行优先。数值为训练域缩放后的像元值，QA 无效位置为 NaN。visible_positions 为可见 Token 数量。

[一次跨波段运行](../patch8_tokenMAE25_Aonly_spectral1_subset50_seed17/token_A) · [两次跨波段运行](../patch8_tokenMAE25_Aonly_spectral2_subset50_seed17/token_A) · [Viewer 日志](../viewer_patch8_spectral_spatial_mae)

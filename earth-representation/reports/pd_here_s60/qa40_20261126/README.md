# PD-HERE · QA40 实验结果

快照时间为 2026-11-26T22:25-05:00（美东）。任务 A 遮盖 25% 的整块位置，同一位置所有波段一起隐藏。按每个隐藏 Patch 内 QA 有效像元计算 MSE，再按块和父景等权汇总。正式基线为单尺度 8×8、逐波段描述器、冻结 DINOv2 空间层、保留波段轴解码、六组像元输出相加。

## 已完成的六组子集

同一 QA40 清单，3,500 TRAIN／408 VAL，逐波段原生 QA 有效比例至少 40%，seed17，从头训练 80 轮。按最低验证 A MSE 排名。耗时为 80 轮日志中训练和验证时间的合计。

| 模型 | 最佳轮 | 最佳验证 MSE | 末轮验证 MSE | 训练＋验证 |
|---|---:|---:|---:|---:|
| [Swin-L 冻结 2/2/18/2](histories/swin_full.json) | 77 | 0.00031914 | 0.00032235 | 137.8 分钟 |
| [Swin-L 冻结 1/1/1/1](histories/swin_one.json) | 79 | 0.00032275 | 0.00033532 | 76.0 分钟 |
| [单尺度保留波段轴](histories/single.json) | 79 | 0.00036219 | 0.00036364 | 36.0 分钟 |
| [四尺度冻结全图空间层](histories/four.json) | 78 | 0.00037525 | 0.00040932 | 92.6 分钟 |
| [三尺度冻结全图空间层](histories/three.json) | 77 | 0.00037704 | 0.00044871 | 47.8 分钟 |
| [单尺度合并波段](histories/merged.json) | 79 | 0.00041202 | 0.00058854 | 45.3 分钟 |

浅版 Swin-L 相对单尺度基线的最佳 MSE 降低 10.9%，独立原生足迹的边缘梯度相关提高 0.02982（246 景，95% 配对区间 [+0.02266, +0.03647]）。完整版比浅版多用约 62 分钟，逐景 MSE 差为 −0.00000358，95% 配对区间 [−0.00000902, +0.00000274]。本次子集以浅版兼顾速度和重建，以完整版按最低 MSE 晋级。

[六组选型](selection.json) · [Swin-L 深度曲线](swin_depth/curves.png) · [全图空间层尺度曲线](global_scales/curves.png)

## 全量与新增子集

| 作业 | 数据（训练／验证） | 状态 | 已完成 | 当前最佳验证 MSE（轮） |
|---|---|---|---:|---:|
| [标准 ViT-S/8](histories/vit_full.json) | 30,000／811 | 训练中 | 148/300 | 0.00014998（146） |
| 完整版 Swin-L | 30,000／811 | 用户暂停 | 0/300 | — |
| [随机四尺度，全图自注意力](histories/random_four.json) | 3,500／408 | 训练中 | 17/80 | 0.00039970（17） |
| 16×16 Patch，单尺度保留波段轴 | 3,500／408 | 排队 | 0/80 | — |

完整版 Swin-L 全量在首次更新前暂停。随机四尺度按 56→28→14→7 的四个网格逐级执行同波段全图空间自注意力。16×16 组使用 256→256 Patch 投影和 384 维空间层，预设复评在相同隐藏像元上与 8×8 对照配对。

## 配对预测与指标

- [完整版与浅版 Swin-L · 多卫星重建图](comparisons/swin_full/gallery.md) · [逐景指标](comparisons/swin_full/parents.csv) · [原生足迹分层](comparisons/swin_full/regions.csv)
- [浅版 Swin-L 与单尺度 · 多卫星重建图](comparisons/swin_one/gallery.md) · [逐景指标](comparisons/swin_one/parents.csv) · [原生足迹分层](comparisons/swin_one/regions.csv)
- [冻结四尺度与单尺度 · 多卫星重建图](comparisons/four/gallery.md) · [逐景指标](comparisons/four/parents.csv) · [原生足迹分层](comparisons/four/regions.csv)
- [冻结三尺度与单尺度 · 多卫星重建图](comparisons/three/gallery.md) · [逐景指标](comparisons/three/parents.csv) · [原生足迹分层](comparisons/three/regions.csv)
- [单尺度保留波段轴与合并波段 · 多卫星重建图](comparisons/merged/gallery.md) · [逐景指标](comparisons/merged/parents.csv) · [原生足迹分层](comparisons/merged/regions.csv)

[快照、实验身份与数据指纹](snapshot.json)

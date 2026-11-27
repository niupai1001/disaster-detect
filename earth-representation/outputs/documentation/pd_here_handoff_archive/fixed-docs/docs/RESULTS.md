# 跨卫星表征研究结果

正式成绩按原实验的成员、任务、预算和选模规则报告。光学重建分数为冻结 TRAIN 统计标准化后的原生像元 MSE（z²，越低越好），另有注明的历史验证分数。滑坡 IoU 是广岛与特里苏尔两个开发事件等权平均，历史参照以各自报告为准。逐轮、逐波段、故障与恢复细节可查[整理前的完整结果](../outputs/documentation/fixed_docs_encoder_v3/pre_v3_fr/docs/RESULTS.md)及以下运行产物。

## PD-HERE 光学 A/B1 · 全量训练停训结果

**2026-11-16 按用户决定停在 4,000 / 4,960 步，完成 8 轮及第 9 轮的 32 步。** 1,200 条子集筛选最终保留 S0（Huber δ=1、无结构项、纯核心数据）。唯一全量 Run 从 seed 17 随机初始化，使用 7,908 条核心 TRAIN（S2 5,340、L8 2,044、L9 524），双 RTX 5090 FP32，全局逻辑 batch 32，A 空间遮盖与 B1 整波段遮盖交替更新。每轮 496 步。下表各结果来自同一份固定 275 条 VAL，按来源与任务等权宏平均，使用原生反射率误差。

| 固定 VAL 节点 | 更新步 | 综合 MSE | A MSE | B1 MSE | 高纹理梯度 MSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 初始化 | 0 | 0.13787209 | 0.13309541 | 0.14264877 | 0.00249984 |
| 第 6 轮 | 2,976 | 0.00469198 | 0.00463222 | 0.00475175 | 0.00226964 |
| 第 7 轮 · 训练期 best | 3,472 | 0.00337008 | 0.00329286 | 0.00344730 | 0.00223822 |
| 第 8 轮 · 最后完整轮 | 3,968 | 0.00349759 | 0.00330908 | 0.00368609 | 0.00223256 |
| 停止点 last · 停止后复评 | 4,000 | 0.00297950 | 0.00300335 | 0.00295565 | 0.00221965 |

第 8 轮综合误差较第 7 轮回升 3.8%，但对 4,000 步停止点做同协议复评后，综合 MSE 较训练期 best 再低 11.6%，A 与 B1 均有改善。后期误差仍有波动，现有证据不足以确认已收敛。训练期选出的 best 保持为 3,472 步，last 单独保留为 4,000 步。停止点复评未用于训练期选模。本报告覆盖 VAL 重建及机制诊断，锁定 TEST 与下游表征评价留待独立协议。

![训练期验证、停止点复评与配对梯度冲突](assets/pd-here-stop/stopped_training_and_gradients.png)

### A/B1 批梯度的方向冲突

从核心 TRAIN 固定抽取 72 个非分块父观测，每个来源 24 个，并在来源内避开重复地理组。组成 12 个混合批，每批 6 个父观测。对 best 与 last 重放同一批次及同一组任务掩码种子，每次在固定权重上分别反传 A 和 B1 的父观测 Huber 损失，再对共享参数的裁剪前梯度计算余弦。诊断没有执行优化器更新。负余弦表示沿一个任务的负梯度方向小幅移动时，另一个任务的损失在一阶近似下会升高。

| 参数范围 | best 负余弦批次 | best 中位数 | last 负余弦批次 | last 中位数 |
| --- | ---: | ---: | ---: | ---: |
| 全模型 | 3/12 | +0.370 | 4/12 | +0.472 |
| Encoder 合计 | 4/12 | +0.308 | 4/12 | +0.505 |
| Encoder 前端 | 4/12 | +0.378 | 4/12 | +0.557 |
| 共享物理描述器 | 4/12 | +0.529 | 5/12 | +0.290 |
| 主干 | 3/12 | +0.381 | 3/12 | +0.299 |
| Decoder（共享描述器单列） | 3/12 | +0.350 | 3/12 | +0.347 |

**冲突是批次相关的。** 停止点 Encoder 有 4/12 批为负，共享描述器有 5/12 批为负，两组中位数仍为正。测量仅覆盖 6 观测批、两个固定检查点和裁剪前梯度。观察比例不能外推到正式 batch 32 的全部历史，也不能与带动量、预条件和权重衰减的 AdamW 实际参数更新等同。当前证据也不足以把后期 VAL 波动归因于冲突。若后续比较联合归约或冲突缓解方案，应先在同一子集、同一预算下做配对对照。

### 原生网格重建示例

从固定 VAL 对 S2、L8、L9 各取一个按工作格成本排序的中位观测，以 3,472 步训练期 best 重放固定 A/B1 掩码。每个任务选有效隐藏目标最多的一个波段。图中保持原生网格，隐藏区预测和误差仅绘制实际隐藏目标。每行前三列共享反射率色标，绝对误差色标在六组误差合并后的第 98 百分位截顶。部分 B1 预测较平滑，说明仅看整体 MSE 会漏掉纹理恢复情况。

[查看三来源 A/B1 重建与误差图](assets/pd-here-stop/stopped_val_reconstructions.png) · [逐轮分组指标、逐批梯度及检查点 SHA-256](assets/pd-here-stop/stopped_metrics.json)

### 续核：AdamW 更新方向与实际隐藏区预测

加载 3,472 步和 4,000 步保存的 AdamW 状态，从相同的权重和优化器状态独立复放一次 A 或 B1 更新，再在同一批父观测上重算两个任务的 Huber 损失。12 个配对批沿用上节的 6 观测面板及任务掩码，梯度按正式名义 batch 32 缩放并使用正式裁剪规则。优化器更新只发生在诊断副本。

| 检查点 | A 更新后 B1 损失上升 | B1 更新后 A 损失上升 | 两种参数位移余弦中位数（全模型） |
| --- | ---: | ---: | ---: |
| 3,472 步 best | 9/12 | 11/12 | +0.989 |
| 4,000 步 last | 9/12 | 12/12 | +0.990 |

4,000 步的配对面板中，A 更新使 B1 损失的相对变化中位数为 +2.27%，B1 更新使 A 为 +2.98%。A 更新后 A 自身损失在该面板也有 12/12 批上升。两种 AdamW 参数位移大体同向，但位移同向与两项损失同步下降是不同的判断。虚拟复放包含已积累的优化器状态，尚未隔离动量、预条件或权重衰减各自的作用。

另用 4,000 步后排程中的实际下一批 32 个核心观测及原训练掩码复放。A/B1 两种独立更新的全模型位移余弦为 +0.919。A 更新后 A 自身损失升 0.31%、B1 降 0.18%；B1 更新后 A 升 1.02%、B1 降 0.96%。按排程先 A 后 B1 连做两步，A 略升约 0.09%，B1 降约 1.81%。该批支持不对称干扰，与小批探针的频率分开解读。

**同隐藏像元对照。** 在固定 275 条 VAL 上，A 对比同波段可见像元的 8 邻居反距离加权（IDW）。B1 对比有截距的光谱线性回归，仅用冻结的 1,200 条核心 TRAIN 拟合，每观测每目标波段至多抽取 2,048 像元，推断时只取该视图实际可见波段。两端按匹配的原生目标计算，A 全覆盖，B1 只缺 8 个目标像元。

| 任务 | PD-HERE MSE | 简单基线 MSE | MSE 倍率 | 高纹理梯度 MSE 倍率 |
| --- | ---: | ---: | ---: | ---: |
| A · 空间遮盖 / IDW | 0.00300335 | 0.00096724 | 3.11× | 1.12× |
| B1 · 整波段遮盖 / 线性回归 | 0.00295566 | 0.00078774 | 3.75× | 3.20× |

A 的展示样例中，模型预测存在大片平滑和亮度偏差，隐藏区相邻梯度相关约为 0.00–0.14，低于同图的 IDW。B1 在部分 L8/L9 样例可恢复粗结构，梯度相关约 0.49–0.50，但同图线性回归达到 0.90–0.96。两项任务在三个来源的匹配 MSE 均高于各自简单基线。验证损失较初始化下降，尚不足以达到预定重建质量。

[查看 A 的实际预测与 IDW](assets/pd-here-stop/actual_prediction_A.png) · [查看 B1 的实际预测与线性回归](assets/pd-here-stop/actual_prediction_B1.png) · [完整配对复放和匹配指标](assets/pd-here-stop/prediction_and_update_evidence.json)

[下载 12 个实际预测样例（原生网格 GeoTIFF）](assets/pd-here-stop/actual_native_prediction_geotiffs.zip)。每个样例保留 CRS 与仿射变换，六层依次为原生真值、目标波段可见输入、隐藏区真值、PD-HERE 预测、简单基线预测以及共同评分掩码。

### ResNet-50 同预算主干对照

保留 PD-HERE 的多波段输入前端、物理描述器和原生网格解码器，将空间主干换成随机初始化的 ResNet-50（GroupNorm）。两个模型沿用同一 1,200 条核心 TRAIN、批次排程、A/B1 遮盖、Huber(1) 损失、seed 17 和 5 轮共 380 步预算。评价使用固定 275 条 VAL 的相同原生目标。

| 主干 | 第 5 轮宏平均 MSE | 第 4–5 轮宏平均 MSE | 第 4–5 轮 A MSE | 第 4–5 轮 B1 MSE |
| --- | ---: | ---: | ---: | ---: |
| PD-HERE S0 | 0.01709075 | 0.01723908 | 0.01514818 | 0.01932998 |
| ResNet-50 | 0.01814958 | 0.01981670 | 0.01894989 | 0.02068350 |

ResNet-50 第 5 轮宏平均 MSE 高 6.2%。按第 4–5 轮均值比较，A 高 25.1%，B1 高 7.0%。两种主干对照均取各自第 5 轮检查点生成实际预测图。图中 L8/L9 的 A 预测发白，是两种模型的预测都高于对应样例真值的显示上限。B1 保留部分粗结构，细纹理仍偏平滑。本实验的结论限于固定 VAL、当前前后端、单个种子和相同短程预算。

![原生真值、可见输入和两种主干的实际预测对照](assets/pd-here-stop/resnet50_native_predictions.png)

[下载六个原生预测对照样例（NPZ）](assets/pd-here-stop/resnet50_native_predictions.npz) · [逐轮及分组指标](assets/pd-here-stop/resnet50_control_metrics.json)

## 三阶段全图压缩注意力：30轮正式运行

**当前比较基线。** Patch Latent Run `83f833a1ef5e4515825c1457b6e4278d`，随机初始化、双卡 FP32、A/B1 等权，Huber δ=1，B1 梯度权重 0.2。7,442 TRAIN、383 固定 VAL（S2 335、L8 48），完成 30 轮、6,990 次更新。第 30 轮最佳与末态参数相同，综合 MSE 0.37426。[运行状态](../outputs/encoder_v3/patch_latent/mit_global_ab30_v1/release/status.json) · [重建与曲线](../outputs/encoder_v3/patch_latent/mit_global_ab30_v1/review/index.html)

| 固定 VAL | A MSE | B1 MSE | A 高纹理梯度 MSE | B1 高纹理梯度 MSE |
| --- | ---: | ---: | ---: | ---: |
| 全部 383 | 0.34914 | 0.39939 | 0.14974 | 0.06137 |
| S2 335 | 0.36157 | 0.41777 | 0.14759 | 0.04478 |
| L8 48 | 0.26237 | 0.27115 | 0.16474 | 0.17719 |

A 的高纹理梯度误差较初始化只下降约 1.4%。在相近的早期节点，全图版 699 步 A/B1 MSE 为 0.55746/0.59277，历史 Swin 762 步为 0.55131/0.58635。预算和训练设置不同，完整 30 轮的改善归于该次运行。已测相同 42 批的工程回放为 276.41 秒，历史 Swin 为 386.98 秒。[像元恢复诊断](../outputs/encoder_v3/patch_latent/mit_global_ab30_v1/review/REPORT.md) · [工程验收](../outputs/encoder_v3/patch_latent/mit_global_ab30_v1/engineering/REPORT.md)

## A/B1 与空间细节诊断

Patch Latent 的完整 VAL 复算一致（历史汇总 MSE 差约 5.73×10⁻⁹）。固定历史权重关闭 B1 细节支路使总体 B1 MSE 增加 0.02750；短程任务及课程对照没有产生晋级候选。当前证据提示细节依赖局部支路，但尚未定位动态卷积、融合、主干与 Decoder 的各自损失，也未证明滑坡迁移收益。

这些是机制诊断，不能并列为正式模型成绩。233/466 步对照、区间、信息保留探针及工程检查明细见[归档诊断](../outputs/documentation/maintenance_cleanup/RESULTS_before.md#ab1-与空间细节诊断)；推动结构变化的解释见 [DESIGN](DESIGN.md)。

## Encoder V3 历史结果

| 方案 | 关键成绩与边界 | 证据 |
| --- | --- | --- |
| 共享描述器地理 Patch MAE | 10 轮、2,330 步，完整 VAL 2.27520 → 0.65100，best=last。空间遮盖预测仍平滑。 | [状态](../outputs/encoder_v3/shared_mae/release_L128_v4/formal_run/status.json) · [重建](../outputs/encoder_v3/shared_mae/reconstruction_best_v2/index.html) |
| V3-H-R 与 32 米骨干对照 | V3-H-R 停在 42 步。32 米配置同跑 233 步，ResNet50 的 A/B1 末态 26.9502/39.8108，SegFormer-B0 为 0.7249/0.7351。SegFormer-B0 累计第 11 轮为 0.4338/0.5222。后续 20 轮的本地状态文件最后记录续训 1,197 步，最佳综合 MSE 0.47088（累计第 13 轮），进程现态未复核。 | [同轮对照](../outputs/encoder_v3/hierarchical_revised/backbone_ab_32m_v1/comparison.json) · [第 11 轮复评](../outputs/encoder_v3/hierarchical_revised/segformer_vs_v3hr_v1/comparison.json) · [续训记录](../outputs/encoder_v3/hierarchical_revised/segformer_ab_continue20_v1/formal_run/status.json) |
| Patch Latent 卷积 Decoder / Swin 移窗 Q4 | 两者各 10 轮、2,330 步。第 9 轮最佳 A/B1 分别为 0.4513/0.5654 和 0.45504/0.56376。S2/B1 的 320 米边界残差比中位数 1.083 → 0.988。比较同时涉及 Query、K/V 降采样和深度。 | [卷积 Decoder](../outputs/encoder_v3/patch_latent/learned_ab_10epoch_v1/REPORT.md) · [Swin](../outputs/encoder_v3/patch_latent/swin_shift_q4_10epoch_v1/REPORT.md) |

### Encoder V3-H 层次化MAE暂停实验

联合实验在 1,312 步停止，最佳 932 步综合 MSE 0.44444。1,312 步末态没有独立完整复评。A-only 分支另停于 704 步。[联合状态](../outputs/encoder_v3/hierarchical/release_mae_dual_v1/formal_run/status.json) · [重建](../outputs/encoder_v3/hierarchical/reconstruction_best_v2/index.html) · [A-only 状态](../outputs/encoder_v3/hierarchical/release_a_only_v1/formal_run/status.json)

### 简洁Decoder与L9排查

历史 V3-H 在固定 383 VAL 的 A 遮盖诊断中，232 步模型 MSE 为 0.49616，合法同波段可见值的 IDW8 为 0.14419。L9 的指定 TRAIN 案例显示旧输出头的波段预测近乎相同。简洁 Decoder 在同类可见值基线上学习受可见变化幅度调节的残差。独立 Run `465f4c87dc6c4882a740517b7a270a56` 使用 7,442 TRAIN、A-only，停止于 6,439/6,990 步（约 27.64 轮）。383 VAL 初始 0.14419、最佳 0.13005，状态中最近一次 VAL 为 0.13006。L9 没有独立 VAL。[IDW8 诊断](../outputs/encoder_v3/hierarchical/reconstruction_research/native_baselines_v1/report.json) · [正式状态](../outputs/encoder_v3/hierarchical/release_simple_decoder_v1/formal_run/status.json)

## USE、共享 CNN 与 Encoder V1–V2

| 方案 | 影响后续方向的结果 | 证据 |
| --- | --- | --- |
| USE V1 | 联合预训练后微调的滑坡 IoU 0.2370，同轮十波段直入参照 0.2985。冻结 USE 的完整 32→10 SegFormer 与 U-Net 分别为 0.1407 和 0.1397。双向空间交互编码接 SegFormer 为 0.1258，对应历史十波段参照 0.3081。 | [早期至空间交互原表](../outputs/documentation/fixed_docs_encoder_v3/pre_v3_fr/docs/RESULTS.md#use-v1-通用光谱编码) |
| USE V2 | RGB 视觉入口固定细节参照 0.2419，关闭空间光谱残差并保留训练后细节为 0.2409。光谱注入冻结 MiT 的轻量头为 0.0600。 | [视觉入口与光谱注入](../outputs/documentation/fixed_docs_encoder_v3/pre_v3_fr/docs/RESULTS.md#use-v2-光谱编码接入视觉主干) |
| 共享单波段 CNN | 同地点配对正视图在 18 个广岛查询上的 R@10 为 0.7778，滑坡开发 IoU 0.0744，低于同队列两源独立多视图的 0.1044。 | [跨源自蒸馏原表](../outputs/documentation/fixed_docs_encoder_v3/pre_v3_fr/docs/RESULTS.md#共享单波段-cnn-与跨源自蒸馏) |
| Encoder V1 | 同源遮盖最佳归一化 RMSE：Transformer 0.3438、CNN 0.4311、条件线性回归 0.1474。神经模型预算不同。 | [模型与参照](../outputs/observation_model/repair_v2/baselines/masked_validation.json) |
| Encoder V2 | G5 停止前主 VAL 最佳 0.039777（8,500 步），完整末态 8,550 步无独立评价。固定混合 B 面板只确认 500 步。 | [结束报告](../outputs/observation_model/encoder_v2/G5_native_bank/final_results.json) |

### S2-NativeGrid-R1 核心 S2 短程筛选

从 5,340 个核心 S2 TRAIN 父观测随机抽取 1,000 个，种子 17。R1 与旧 M0 各执行 100 次等权 A/B1 配对更新，各覆盖 1,000 个独立父观测、1,592 次父观测曝光。父观测、裁块、遮盖和目标支持匹配。两个末态在原有固定面板的 100 个 S2 VAL 父观测上比较。

R1 相对旧 M0 的 A 任务 MSE 与原生梯度 MSE 分别增加 113.2% 和 230.2%。B1 去均值 MSE 降低 18.2%，原生梯度 MSE 增加 47.1%。在本轮短程预算下保留旧 M0 作为质量优先的训练选择。详细纹理、块边界和按地理组配对重抽样结果见 [筛选报告](../outputs/s2_native_grid_r1/s2_selection_1000/selection_report.json)。

当前版本 10 项 R1 测试和 29 项相关旧路径回归通过。CPU Gloo 的 8+8、4×2 和 DDP 更新一致性通过。GPU Gloo 在本机 GPU 0 进程异常退出。BF16 和检查点重放的合成证据见同一筛选目录。TEST 仍锁定，长程训练未启动。

匹配单卡计时使用同一 RTX 5090、同一组 16 父观测窗口、20 步热身及 100 步测量。32 像元核心窗口上旧 M0 和 R1 的完整配对更新 P50 分别为 5.175 和 2.597 秒，R1 快 1.99 倍。128 像元窗口分别为 6.910 和 0.923 秒，R1 快 7.48 倍。128 像元窗口峰值 allocated 分别约 0.75 和 4.80 GiB。筛选曝光覆盖约 62.1% 的 10 m 参考网格面积，且两候选使用相同窗口。

单父观测分阶段 CUDA 采样已记录 Encoder、Decoder、传输和优化器自耗时。Decoder 前后向设备自耗时约为旧 M0 的 43.6%。此采样独立于 global16 计时。真实窗口 BF16 前向与 FP32 的相对 L2 差异为 3.36%，本轮筛选采用 FP32。Windows CUDA 上 DDP 复查仍发生子进程异常退出。

## GeoToken–DualViT R3：G2诊断停止

核心S2总池1000，组隔离700 TRAIN / 300 development VAL；本次仅固定16 TRAIN父观测训练和评分，不含VAL/TEST成绩。seed17，每组同初始化，FP32全局batch16，AdamW lr1e-4。A-only、B1-only、paired各200更新；下表为last200固定评价mask，未做best选择。

| 训练组／参照 | A MSE | B1 MSE |
| --- | ---: | ---: |
| A-only | 0.0203355 | — |
| B1-only | — | 0.0249959 |
| paired | 0.0288244 | 0.0217921 |
| 可见地理Patch均值IDW／TRAIN光谱OLS | 0.00159342 | 0.0000673308 |

A参照按可见地理Patch的同波段均值做距离平方反比加权；它不是逐像元IDW。B1 OLS在同16 TRAIN窗口的完整QA共同20m支持拟合，预测时排除目标波段；10m目标由20m预测重复回填。两参照均只读取任务允许的输入，按模型的原生目标QA和像元→波段→父归约评分。

三组均出现MSE与CenteredMSE下降，说明有学习迹象；paired的A/B1误差仍约为对应参照18.1/323.7倍。判定DIAGNOSTIC_NOT_SELECTED，停止G2，未启动G3，不自动延长预算。单seed短诊断不能证明结构不可学习，也不构成灾害识别有效性证据。

单张RTX5090计时各20热身+50测量，权重丢弃：A/B1/paired更新P50分别0.0457/0.0383/0.0752秒；paired峰值allocated约0.532GB。计时使用已加载固定批次，不含IO；未完成模块分项profile、双卡和BF16等价验收。17项局部张量断言及原生回填、ragged/padding隔离、父归约回归通过；独立恢复模型及AdamW状态后下一paired更新参数差为0。CPU累积等价测试使用SGD隔离归约误差，不等于真实GPU AdamW微批等价验收。高纹理分组、group bootstrap及下游probe未执行。

证据与checkpoint位于 `outputs/pd_here_geotoken_dualvit_r3`，完整曲线为 `viewer/{A,B1,paired}`，训练绑定源码副本为 `runtime`。详见 [gate_review](../outputs/pd_here_geotoken_dualvit_r3/gate_review.json) 与 [G2结果](../outputs/pd_here_geotoken_dualvit_r3/g2_results.json)。

### R3：700 TRAIN续训10 epoch

用户授权扩展至700 TRAIN、10 epoch（440次paired更新）。从G2 paired第200步及AdamW状态继续，最终累计640步；lr1e-4、FP32、batch16、尾批12，不重新初始化。固定已登记初始窗口，每epoch固定300 development VAL，不轮换窗口；属于有明确预算的续训比较。

| 固定VAL指标 | 续训前 | 第10epoch |
| --- | ---: | ---: |
| A mse | 0.04318647 | 0.01562965 |
| A centered_mse | 0.00947288 | 0.00769449 |
| A gradient_mse | 0.01509850 | 0.01209568 |
| B1 mse | 0.03282255 | 0.00945796 |
| B1 centered_mse | 0.00727563 | 0.00581354 |
| B1 gradient_mse | 0.01173174 | 0.00943625 |

平均训练更新耗时4.23秒/epoch；含VAL和checkpoint保存9.14秒/epoch，10epoch合计91.37秒，不含前期加载和训练前/后完整TRAIN评分。主要收益是Bias²下降，CenteredMSE和梯度MSE约改善两成；梯度相关仍接近零，不能宣称细节恢复可用。常量目标的gradient_amplitude受分母下限影响，不作解释或选择依据。

末态权重、每epoch指标及训练前后固定评价见 `outputs/pd_here_geotoken_dualvit_r3/subset700_10epochs`，viewer原根目录新增 `subset700_10epochs`。达到用户指定10epoch后停止，无自动延长。


## R3 重复纹理30 epoch对照

修正后的 700 TRAIN / 300 开发 VAL，固定已登记窗口、共同目标支持、从 seed17 重新初始化。三组均完成 30 epoch，每组 1320 次 paired 更新，batch16、单卡 FP32、AdamW lr=1e-4、weight decay=0.04。A 的 MSE 覆盖 300 个开发父观测，B1 在 OLS 所需的共同合法支持上覆盖 299 个。每组采用第30轮 last 权重。

| 变体 | A MSE | B1 MSE | A/B1 等权去均值 MSE | A/B1 等权梯度 MSE |
| --- | ---: | ---: | ---: | ---: |
| baseline | 0.00803303 | 0.00359149 | 0.00254960 | 0.00241447 |
| input_scale | 0.00737776 | 0.00291697 | 0.00254135 | 0.00240228 |
| decoder128 | 0.00459824 | 0.00278800 | 0.00219124 | 0.00158852 |

128 维 Decoder 达到采用门槛。等权去均值 MSE 降 14.1%，等权梯度 MSE 降 34.2%，两任务各指标均改善。输入标准化使 B1 总 MSE 降 18.8%，等权去均值 MSE 只降 0.3%，未达到 5% 门槛。相比共同支持上的 A Patch 均值 IDW（0.0023651）及 B1 TRAIN OLS（0.00022538），128 维 Decoder 的 MSE 仍分别约为 1.94 倍和 12.37 倍。其 VAL 梯度相关分别为 0.00012 和 0.01136。

固定展示窗口中，在预测/真值共同全有效的 Patch 上，128 维组的预测纹理 RMS 低于基准，但共同模板平均能量占比由 A 的 68.7% 升至 77.8%，B1 由 62.5% 升至 65.4%。模型降低了误差，重复图案仍主导剩余纹理。梯度幅度比和相关性在接近常量时按预定阈值缺失，按指标有效父数汇总。

历史16个 TRAIN 样本和6个 VAL 展示窗口的诊断中，替换隐藏值对全部记录层的影响为零。可见像元打乱的影响向解码末端衰减。历史 TRAIN 固定遮盖下，冻结 Encoder / 自由 latent 的 B1 MSE 为 0.000857 / 0.000460，A 为 0.001714 / 0.001678。初始化的64/128维线性头仿射投影上限用于隔离表征维数与随机基选择的影响，未作为训练成绩。合成平面 A/B1 各200步 MSE 下降约98%。

核查日志、三个 last 权重、高纹理评价、恢复身份、曲线和固定窗预测见 [实验目录](../outputs/pd_here_geotoken_dualvit_r3/texture_study)。预算已用完，开发选择为 decoder128。


### R3 重复纹理的后续修正

针对纹理未解决的反馈，增加单因素对照 decoder128_zerohead。保留已选128维Decoder和原训练配置，重新初始化模型，仅将最终线性头权重置零、偏置设为TRAIN逐波段均值，然后按常规训练所有参数。相同700/300修正数据、seed17、batch16、固定窗口，30epoch/1320次更新，采用last。该初始化消除了初始的逐像元随机图案。

| 指标 | decoder128 | decoder128_zerohead |
| --- | ---: | ---: |
| A mse | 0.00459824 | 0.00282031 |
| A centered_mse | 0.00258054 | 0.00204806 |
| A gradient_mse | 0.00161040 | 0.00053860 |
| A gradient_correlation | 0.00012206 | -0.00097417 |
| B1 mse | 0.00278800 | 0.00167634 |
| B1 centered_mse | 0.00180194 | 0.00121301 |
| B1 gradient_mse | 0.00156664 | 0.00055211 |
| B1 gradient_correlation | 0.01135853 | 0.03752163 |

六个相同展示窗口的平均共同纹理误差RMS下降，A由0.01499降到0.00197，B1由0.01565降到0.00354。这里先对每Patch预测与真值分别去均值，再求误差在Patch间的平均图案RMS，避免把共同模板比例当作绝对误差。共同模板比例本身仍高（A约85%、B1约96%），预测纹理RMS低于真值，B11亮带仍缺失且残留Patch格状伪影。状态为ARTIFACT_REDUCED_DETAIL_UNRESOLVED。该对照支持改进输出初始化，但未通过细节恢复验收。现有强压缩表征与读出对空间变化的可读性仍需解决。

三组并排图、曲线与诊断见 [后续对照](../outputs/pd_here_geotoken_dualvit_r3/texture_study/zerohead_comparison)。末态权重位于同级decoder128_zerohead/last.pt。原Viewer增加texture30_decoder128_zerohead_decoder128_zerohead条目。


### R3 融合后跨Patch ViT增加一层

将global_depth从1增至2，第二层位于联合GeoToken的首个跨Patch Block之后、Encoder最终LayerNorm之前。对照为decoder128_zerohead，保持128维Decoder、零初始化输出头、相同TRAIN均值偏置与修正数据。新组从同seed17初始化训练30epoch/1320次paired更新。所有共有参数初始值完全一致，第二层收到GPU梯度，隐藏值/梯度隔离回归通过。

| VAL指标 | 单层跨Patch ViT | 双层跨Patch ViT |
| --- | ---: | ---: |
| A mse | 0.00282031 | 0.00283484 |
| A centered_mse | 0.00204806 | 0.00204575 |
| A gradient_mse | 0.00053860 | 0.00053967 |
| A gradient_correlation | -0.00097417 | -0.00186888 |
| B1 mse | 0.00167634 | 0.00163350 |
| B1 centered_mse | 0.00121301 | 0.00121310 |
| B1 gradient_mse | 0.00055211 | 0.00055513 |
| B1 gradient_correlation | 0.03752163 | 0.03704248 |

双层相对单层的等权去均值误差只降0.07%，梯度误差增加0.38%。固定六个窗口的共同纹理误差RMS上升，A由0.001971升至0.002231，B1由0.003537升至0.003760。相同30epoch预算下，新增一层未改善重复纹理和空间结构，保留单层配置。该结论依据一个seed。双层平均epoch耗时8.91秒，包含VAL，不含checkpoint写入时间。

对照的reference为decoder128_zerohead，避免与早期64维随机输出头基线比较后误认为新增层有收益。权重和每epoch评价位于texture_study/global2_zerohead，图和结论位于 [双层对照](../outputs/pd_here_geotoken_dualvit_r3/texture_study/global2_comparison)，Viewer新增texture30_global2_zerohead_global2_zerohead。


### R3 256→256融合投影对照

按用户要求保留融合投影，将Linear(256,128)改为Linear(256,256)，两层跨Patch全局ViT宽度对应改成256。共有且形状一致的参数复制双层128维组的同seed初始化，零输出头、128维Decoder、修正700/300固定窗口和遮盖排程一致。新初始化训练30epoch/1320次paired更新，采用last。

| VAL指标 | 双层128维全局ViT | 双层256维全局ViT |
| --- | ---: | ---: |
| A mse | 0.00283484 | 0.00284588 |
| A centered_mse | 0.00204575 | 0.00204557 |
| A gradient_mse | 0.00053967 | 0.00053985 |
| A gradient_correlation | -0.00186888 | -0.00184082 |
| B1 mse | 0.00163350 | 0.00163437 |
| B1 centered_mse | 0.00121310 | 0.00119331 |
| B1 gradient_mse | 0.00055513 | 0.00056430 |
| B1 gradient_correlation | 0.03704248 | 0.03846536 |

等权去均值误差下降0.61%，梯度误差上升0.85%，本预算下未达到结构改善门槛。模型维度和全局注意力轴已按用户指定实现，重复纹理与细节问题仍未解决。直接拼接的错误实验已停止，未纳入本次对照。

曲线、固定样本预测、末态决策见 [256维投影对照](../outputs/pd_here_geotoken_dualvit_r3/texture_study/fusion256_comparison)，权重位于texture_study/fusion256_global2_zerohead/last.pt。Viewer新增texture30_fusion256_global2_zerohead_fusion256_global2_zerohead。


### R3 双分支仅做线性投影的消融

按用户提出的纯投影候选，移除光谱/空间分支整个局部Transformer Block（Attention、FFN及内部LayerNorm），保留值和QA线性Embedding、固定band/local位置编码、有效性屏蔽、scatter和展平压缩。两个128维分支仍经Linear(256,256)与两层256维跨Patch ViT，Decoder128及零初始化输出头配置相同。所有保留且形状相同的参数从对照的同seed初始化精确复制。相同修正700 TRAIN / 300开发VAL固定窗口，30epoch/1320paired更新，last评价。

| 指标 | 局部Transformer分支 | 纯线性投影分支 |
| --- | ---: | ---: |
| A VAL mse | 0.00284588 | 0.00347258 |
| A VAL centered_mse | 0.00204557 | 0.00204582 |
| A VAL gradient_mse | 0.00053985 | 0.00053906 |
| A VAL gradient_correlation | -0.00184082 | -0.00084975 |
| B1 VAL mse | 0.00163437 | 0.00317854 |
| B1 VAL centered_mse | 0.00119331 | 0.00128012 |
| B1 VAL gradient_mse | 0.00056430 | 0.00056133 |
| B1 VAL gradient_correlation | 0.03846536 | 0.03339302 |
| B1 Encoder cosine | 0.98584212 | 0.98922200 |
| B1 Encoder relative_patch_spread | 0.08292599 | 0.07802619 |
| B1 Encoder effective_rank | 1.74380165 | 1.77292804 |

纯投影版的B1 Encoder余弦更高，去均值空间差异RMS占比从8.29%降到7.80%，有效秩仍约1.77。B1重建MSE由0.001634增至0.003179。该预算下未缓解Token趋同，保留局部Transformer候选。这个实验同时移除了Attention和FFN，结论适用于整个局部Block，不单独估计Attention贡献。图、指标和Token分层核查见 [纯投影对照](../outputs/pd_here_geotoken_dualvit_r3/texture_study/linear_branches_comparison)。


### R3 压缩前后隐藏波段纹理线性可读性

冻结fusion256_global2_zerohead的30epoch权重，分别在可见原生像元、两分支压缩前/后、融合、全局Block及最终Encoder输出上拟合岭回归探针。目标为B1隐藏波段原生Patch减去自身目标均值后的纹理，目标均值仅用于构造监督/评价，未进入探针输入。每隐藏波段单独拟合，严格同QA全有效Patch，692 TRAIN父观测（每父至多4Patch）、295开发VAL父观测（全部合法Patch）。TRAIN内部按原隔离组、同获取与bbox重叠传递合并后划分80/20组做超参数选择，最终用全部合格TRAIN重新拟合。每父等权、再按隐藏band等权汇总。岭系数搜索1e-12至100，特征按TRAIN共同均值及总能量缩放。

| 读出位置 | VAL纹理MSE |
| --- | ---: |
| raw_visible | 0.000214243 |
| spectral_pre | 0.000250892 |
| spectral_post | 0.000379786 |
| spatial_pre | 0.000232474 |
| spatial_post | 0.000354533 |
| joint_post | 0.000311066 |
| fusion_post | 0.000334528 |
| global_input | 0.000340384 |
| global1_after_attention | 0.000624360 |
| global1 | 0.000821924 |
| global2_after_attention | 0.000904044 |
| global2 | 0.000917909 |
| encoder | 0.000958390 |
| constant_texture | 0.001113073 |
| current_decoder | 0.001121348 |

高余弦相似度没有阻止压缩前特征线性读出真实纹理。两分支压缩后误差分别增加约51%和53%。首层全局Block中的Attention残差及FFN残差进一步降低线性可读性，最终Encoder读出接近零纹理参照。此前较窄正则搜索夸大了压缩后的读出差距，扩展搜索后部分较弱方向可被重新读取。此次诊断说明任务相关的线性可读性变差，不证明非线性映射后信息不可逆丢失。各位置输入维数不同，读出参数量不同；独立开发VAL评价、共同父观测及TRAIN内部选参控制了部分可比性，仍需按此限制解释。梯度仅评分Patch内部真实原生相邻像元。

报告包含逐波段及逐父指标、训练/内部验证误差、所选正则和计数。见 [压缩可读性探针](../outputs/pd_here_geotoken_dualvit_r3/texture_study/compression_probe/report.json)。


### 保留每波段Token的整体架构对照

按用户确认实施每个波段/地理Patch的空间直接编码，光谱分支保留波段交互后的Token，逐band拼接为256维并全局编码。采用独立BandTokenDualViT，Decoder恢复geo-band槽位后按原生shape读出。相同700/300修正池、固定窗口、seed17、batch16、单卡FP32、AdamW lr1e-4，30epoch/1320次更新、last评价。形状兼容参数复制同seed的原256维融合组初始化，新增参数从seed17初始化。

| VAL指标 | 原每地理Patch一个Token | 新每地理Patch每波段一个Token |
| --- | ---: | ---: |
| A mse | 0.00284588 | 0.00292075 |
| A centered_mse | 0.00204557 | 0.00204832 |
| A gradient_mse | 0.00053985 | 0.00053871 |
| A gradient_correlation | -0.00184082 | -0.00106676 |
| B1 mse | 0.00163437 | 0.00240892 |
| B1 centered_mse | 0.00119331 | 0.00201828 |
| B1 gradient_mse | 0.00056430 | 0.00051977 |
| B1 gradient_correlation | 0.03846536 | -0.00045315 |

新结构的B1 MSE升至0.002409，去均值MSE升至0.002018；梯度误差略降但梯度相关接近零，图像更平滑，未通过质量选择门槛。固定窗口中共同纹理误差RMS下降，也未恢复真实亮带。同一可见band跨地理Patch核查中，融合前平均余弦0.9963，Encoder输出0.9863，仍有较强共同分量。这个统计按同band、同QA支持和band等权计算，不与旧单地理Token统计直接混用。新结构同时改变前端Token与Decoder读出，不单独归因于某一个改动。

原CPU工程回归加新Token索引/QA/隐藏值梯度/跨父隔离及ragged恢复共10项测试通过。真实GPU确认A/B1长度40/144、Decoder160槽位；12父尾批独立恢复两份模型和AdamW后下一步参数差为0，检查权重丢弃。曲线及Viewer记录到1320。末态权重在texture_study/band_tokens256/last.pt，图和逐band相似性见 [波段Token对照](../outputs/pd_here_geotoken_dualvit_r3/texture_study/band_tokens_comparison)。

### 双分支ViT恢复后的审查诊断

按用户最新指定，恢复 `fusion256_global2_zerohead` 双分支地理Token候选，使用既有修正数据30epoch/1320次更新的last；原检查点SHA256为 `674c54055a4b1e16218ccbde3fc013a7aeef2a48a39b16f33beaaa328e5e7b8a`，诊断前后未改变。逐波段Token候选保留NOT_SELECTED。严格R3对应 `baseline`；其既有30epoch检查点严格加载成功，核对数据身份一致，未重新训练或混用旧标定结果。

本次真实GPU诊断使用固定16 TRAIN及六个展示VAL父观测、exposure=0固定mask、原QA与原生目标。修正干预脚本，直接比较最终prediction，并hook各具体输出head；不再把ModuleDict未挂钩造成的缺失当作0。TRAIN16 B1像元打乱引起的去Patch均值预测变化仅为真值纹理RMS的0.033%，跨父可见内容交换为59.56%；隐藏值替换变化严格为0。两种扰动幅度不同，不能据此单独作模块因果归因。

按每父、每隐藏波段，精确分解共享head的 `W hbar+b` 与 `W delta`。TRAIN16 B1共同项去Patch均值能量约1.139e-5，变化项约1.843e-7，共同/变化约62；单独head.bias能量约2e-8。支持共同局部模板主导、不支持只归咎于输出偏置。逐项原生梯度、接缝、Decoder差异和有效计数均登记在报告。

冻结全部前端、Encoder和Decoder，只对同16 TRAIN的末端Linear训练500步；AdamW lr1e-4、weight decay0.04、bias无衰减，固定B1目标和QA不变：

| TRAIN16 B1 | 原输出头 | 固定特征重训输出头500步 |
| --- | ---: | ---: |
| MSE | 0.001252071 | 0.000843151 |
| CenteredMSE | 0.001120217 | 0.000843128 |
| 梯度MSE | 0.000987927 | 0.000788257 |
| 梯度相关 | 0.028070 | 0.413053 |

该结果说明现有Decoder特征中仍有空间信息可读，不能宣布所有Token完全相同或细节全部不可逆删除。它是TRAIN重拟合，不构成泛化改善；诊断权重不替换正式模型。另完成同16父、每隐藏波段跨像元共享的线性映射500步及闭式参照；保持目标原生网格，跨分辨率只对可见输入作确定性对齐，按共同合法支持独立记分。固定遮盖实际覆盖7个隐藏band，各1–4父，不冒充全部10band覆盖或无损上限。

完成审查P0–P3及P4既有一致checkpoint核对后停止；没有新增全模型长训，重复纹理仍未解决。工程回归14项通过。详见 [审查诊断结论](../outputs/pd_here_geotoken_dualvit_r3/texture_study/review_dualvit/findings.md)、[逐样本数据](../outputs/pd_here_geotoken_dualvit_r3/texture_study/review_dualvit/report.json)与[共享头分解图](../outputs/pd_here_geotoken_dualvit_r3/texture_study/review_dualvit/B1_head_decomposition.png)。

### 双分支ViT从头200 epoch

用户另行授权并确认从头训练，`fusion256_fresh200` 已完成200 epoch、8800次paired更新。使用双分支地理Token候选 `fusion256_global2_zerohead`，原700/300修正S2池、固定窗口、seed17、batch16、单卡FP32、恒定AdamW lr1e-4/weight decay0.04。未加载30epoch或诊断权重；原30轮与失败记录保留。前30轮TRAIN、VAL全部指标及有效计数与原独立30轮运行完全一致。

**训练目标为0.5×A隐藏像元MSE＋0.5×B1隐藏像元MSE**，使用原生反射率、隐藏像元→有效波段→父观测归约；未加入梯度或CenteredMSE损失。这与R3交接规格§3及既有30轮一致，区别于旧PD-HERE/V1的Huber δ=1。以下采用第200轮last，不以中间最佳轮替代。

| VAL指标 | 同轨迹第30轮 | 第200轮last |
| --- | ---: | ---: |
| A MSE | 0.002845883 | 0.002975078 |
| A CenteredMSE | 0.002045570 | 0.002178556 |
| A 梯度MSE | 0.000539846 | 0.000547793 |
| B1 MSE | 0.001634369 | 0.001345957 |
| B1 CenteredMSE | 0.001193310 | 0.001106839 |
| B1 梯度MSE | 0.000564299 | 0.000574326 |
| B1 梯度相关 | 0.038465 | 0.054253 |

A误差类指标覆盖300父，梯度幅度/相关299；B1误差类299父，梯度幅度/相关298。B1 MSE降低17.6%、CenteredMSE降低7.2%，但梯度MSE增加1.8%；A MSE、CenteredMSE、梯度MSE分别增加4.5%、6.5%、1.5%。B1总MSE改善约70%来自平均偏差平方减少，不能称为空间细节全面恢复。

三个固定B1展示样例的共同模板比例为0.9253/0.9245/0.9646，预测/真值纹理RMS比分别1.0107/0.0947/2.3524；重复纹理仍在，既有过平滑，也有错误纹理幅度过强。样例指标不等于全VAL平均。单seed开发实验不构成下游表征收益或统计显著性结论。

15项工程回归在启动前通过；真实200轮训练完成，源码哈希保持一致，独立加载last生成报告成功。Viewer包含200条epoch记录，末步8800。权重、身份、恢复命令与评价见 [200轮完整报告](../outputs/pd_here_geotoken_dualvit_r3/texture_study/fusion256_fresh200/findings.md)；[曲线](../outputs/pd_here_geotoken_dualvit_r3/texture_study/fusion256_fresh200/curves.png)、[A预测](../outputs/pd_here_geotoken_dualvit_r3/texture_study/fusion256_fresh200/A_predictions.png)、[B1预测](../outputs/pd_here_geotoken_dualvit_r3/texture_study/fusion256_fresh200/B1_predictions.png)与last.pt均在该运行目录。
## S2 原生网格残差筛选

冻结修正 S2 的 700 TRAIN / 300 开发 VAL 窗口，采用 seed 17。ViT 直出、ViT 残差和保留空间网格的卷积残差分别执行 A-only 与 B1-only。六组各 30 轮、1,320 次更新，比较 last；B1 对十个波段轮遮并等权汇总。

| 任务 | ViT 直出 MSE | ViT 残差 MSE | 卷积残差 MSE | 参照 MSE |
|---|---:|---:|---:|---|
| A | 0.002908575 | 0.002515372 | 0.002510030 | 像元 IDW8 0.002511720，块均值 IDW 0.002365101 |
| B1 | 0.001657866 | 0.000227841 | 0.000201982 | TRAIN 光谱回归 0.000213714 |

A 的卷积残差提高了梯度相关，但相对像元 IDW8 的配对误差差区间跨零，两组残差都落后于块均值 IDW。B1 的卷积残差总体 MSE 比光谱回归低 5.5%，配对差值的分组重采样 95% 区间为 [-2.05e-5, -3.95e-6]。B02、B03、B04、B08 四个波段改善，低于六波段门槛。固定场景中，B11 亮带在光谱参照和卷积预测中均可见，B08 卷积预测出现按 2×2 子像元位置交替的网格。分组区间描述固定种子和开发面板上的观测差异。两项通过是联合训练的前置条件，本次止于单任务筛选。

[完整报告、逐波段与距离表](../outputs/pd_here_geotoken_dualvit_r3/s2_reconstruction_seed17/REPORT.md) · [验收判定](../outputs/pd_here_geotoken_dualvit_r3/s2_reconstruction_seed17/decision.json) · [B1 卷积残差图](../outputs/pd_here_geotoken_dualvit_r3/s2_reconstruction_seed17/grid_residual_B1/B1_predictions.png)


### S60 Dual-Axis 同预算对照

新旧两组从seed17重新初始化，使用同一修正700 TRAIN／300开发VAL、登记原生目标、batch16、单卡FP32、paired MSE及恒定AdamW；各30轮、1,320步，采用last。第10轮结构指标优于同轮旧模型，两组完成预算。

| 开发VAL指标 | 修改前双分支ViT | S60 |
|---|---:|---:|
| A MSE | 0.00284588 | 0.00297303 |
| A 梯度MSE | 0.00053985 | 0.00053703 |
| B1 MSE | 0.00163437 | 0.00117727 |
| B1 梯度MSE | 0.00056430 | 0.00052299 |
| B1 梯度相关 | 0.03847 | 0.13719 |
| B1 60米块内去均值MSE | 0.00059861 | 0.00059202 |

B1跨60米边界梯度MSE降低16.5%，块内去均值MSE只降低1.1%。同一分析网格上B1预测共同模板能量占比从32.2%升到76.4%，重复图案仍在。A和B1仍落后于同输入IDW和OLS。预载同16父观测paired更新P50为38.0ms对84.5ms。18项工程回归通过；真实尾批恢复等价，双卡Gloo运行受阻。详见 [完整结果及证据](../outputs/pd_here_s60/matched_seed17_v1/findings.md)。


### S60 空间 ViT 30轮消融

在同一修正700／300划分、原生隐藏目标、seed17、batch16、FP32和paired MSE上，从头完成30轮／1320次更新，与已有S60 Dual-Axis第30轮last对照。空间ViT的A MSE基本持平（0.00297303→0.00297194）。B1 MSE上升9.8%（0.00117727→0.00129295），梯度MSE上升0.8%，块内去均值误差基本持平。B1共同模板能量占比由76.4%降至68.4%，预测纹理RMS同时上升19.6%，固定预测仍有格状图案。19项回归通过。[完整报告与产物](../outputs/pd_here_s60/spatial_vit_seed17/findings.md)。


### S60 整景／512上限，扩展2,000 TRAIN，10轮

完整的 2,000 景与全量实验账目、统一口径、跨传感器验证及近期故障诊断见[整景重建阶段报告](../outputs/reports/pd_here_s60/current_results/REPORT.md)。

空间ViT在冻结的12来源2,000父观测上从头完成10轮／1250步。1,999景整景输入，唯一超限景切16块，最大原生输出510×510。固定TRAIN22来源等权MSE由初始化A 0.006967、B1 0.010161降至last A 0.004020、B1 0.004795；块内去均值误差只降2.8%／1.9%。B1第10轮共同模板占69.9%，固定预测仍有块状和平滑结构。[详细结果](../outputs/pd_here_s60/native512_expanded2000_seed17/findings.md)。


### 旧120米双分支 ViT 的2,000景同协议对照

各10轮／1250次更新，固定22景TRAIN面板的A/B1原生目标逐像元一致。1,999景整景输入，超限景切20块，最大504×504。A 的 MSE 变化 -7.5%，梯度 MSE 变化 -4.7%，统一60米块内去均值误差变化 -7.7%。B1 的 MSE 变化 -9.4%，梯度 MSE 变化 -5.2%，统一60米块内去均值误差变化 -8.0%。单seed训练样本内结果。[同协议对照报告](../outputs/pd_here_s60/native512_legacy_dual2000_v2_seed17/findings.md)。


### 60米 Dual-Axis 整景同预算消融

与60米空间ViT同一2,000景、遮盖、切块、初始化和10轮／1,250更新。参数 44,647,538→49,162,226，轮耗时中位数 46.3→76.6 秒。增加60米光谱分支及局部融合后，A/B1 MSE 分别变化 +2.4%／+5.3%，梯度MSE分别变化 -0.4%／-1.5%。[详细结果](../outputs/pd_here_s60/native512_dual_axis2000_seed17/findings.md)。


### 120米双分支的深度和空间分支消融

同一2,000景、10轮／1,250次更新，固定22景TRAIN同原生目标。双分支一层相对旧双分支的 A/B1 MSE 变化为 +0.2%／+7.1%。仅光谱两层相对旧双分支的 A/B1 MSE 变化为 +3.4%／+13.1%。[完整对照](../outputs/pd_here_s60/native512_legacy_global1_2000_seed17/findings.md)。

### 光谱Transformer+空间卷积的2,000景同预算对照

单张RTX 5090上从头完成10轮、1,250次更新。成员、切块、遮盖排程和固定22景TRAIN面板与旧120米双分支一致。参数从122,963,696降至62,789,696（−48.9%）。逐轮训练及固定面板评估累计从35分38.3秒降至16分17.0秒（−54.3%），轮耗时中位数从215.70秒降至97.75秒（−54.7%）。新版从装载到权重写盘共17分00秒。

第10轮last在固定TRAIN面板上，A的MSE为0.003339（−10.2%），B1为0.005084（+17.0%）。A/B1原生梯度MSE分别变化+1.0%和+0.6%。120米共同模板能量比例为A 71.7%、B1 87.5%，对应旧版71.5%、83.4%。本轮得到更低训练成本，重复纹理仍在。结果适用于本次单seed的训练面板。[逐轮耗时、原生指标和产物](../outputs/pd_here_s60/native512_spectral_transformer_spatial_conv2000_seed17/findings.md)

### 2,000 景长程候选

三组从头训练的候选使用同一 2,000 TRAIN、batch32、seed17、MAE 调度和最多 300 轮，以 275 景核心 VAL 的来源宏平均 A/B1 等权原生 MSE 选 best。256 维组是加速续训，使用旧运行第 44 轮最佳权重和 batch16。表中损失为最佳轮的值，耗时为各轮训练及评估累计至早停。

| 模型 | 结束轮／最佳轮 | A／B1 训练损失 | A／B1 验证 MSE | 参数量 | 累计耗时 |
|---|---:|---:|---:|---:|---:|
| 120M地理Patch-空间卷积分辨率组加权-光谱ViT1280维投影1024维-拼接256维-全局两层（加速续训） | 42／22 | 0.00228514／0.00161619 | 0.00223471／0.00127265 | 62,789,696 | 0:50:42 |
| 120M地理Patch-空间卷积分辨率组加权-光谱ViT1280维投影1024维-拼接512维-全局两层 | 286／266 | 0.00228248／0.00153317 | 0.00253176／0.00160824 | 68,072,768 | 1:37:49 |
| 120M地理Patch-空间卷积分辨率组加权-光谱ViT1280维投影1024维-拼接1024维-全局两层 | 152／132 | 0.00282154／0.00222713 | 0.00332502／0.00235378 | 88,076,096 | 1:02:37 |
| 60M地理Patch-单空间ViT | 266／246 | 0.00197210／0.00099050 | 0.00232673／0.00128819 | 44,647,538 | 2:20:19 |

256 维续训的配对验证 MSE 为 0.00175368。60 米空间 ViT 在三组同调度、从头训练的候选中最低，为 0.00180746。固定六景预测使用一致的原生 QA、隐藏支持和色标，仍可见块状纹理。[A 预测](../outputs/pd_here_s60/mae_batch32_followons_seed17/completed_candidate_predictions/A_completed_candidates.png) · [B1 预测](../outputs/pd_here_s60/mae_batch32_followons_seed17/completed_candidate_predictions/B1_completed_candidates.png) · [逐景指标](../outputs/pd_here_s60/mae_batch32_followons_seed17/completed_candidate_predictions/prediction_examples.json) · [训练日志目录](../outputs/pd_here_s60)

### 13,020 景全量训练

60M地理Patch-单空间ViT 从子集第 246 轮最佳权重初始化，batch32、MAE 调度，全量完成 100 轮／40,700 次更新。第 90 轮最佳，A／B1 训练损失为 0.00176386／0.00070763，验证 MSE 为 0.00181486／0.00080942，等权 MSE 为 0.00131214。全量模型含 93,456,982 个参数，各轮训练与评价累计 5:06:03，从数据装载到结束共约 5:10:00。[运行记录与权重](../outputs/pd_here_s60/native512_full13020_mae_batch32_ep100_seed17)

全量 256 维卷积双分支从子集加速续训第 22 轮最佳权重初始化，完成 100 轮／40,700 次更新。第 91 轮最佳，A／B1 训练损失为 0.00174716／0.00106237，Core VAL MSE 为 0.00161600／0.00092921，等权 MSE 为 0.00127260。模型含 143,599,276 个参数，各轮训练与评估累计 3:24:45，从装载到结束约 3:30:31。[状态](../outputs/pd_here_s60/native512_spectral_conv256_full13020_mae_batch32_ep100_seed17/status.json) · [逐轮记录](../outputs/pd_here_s60/native512_spectral_conv256_full13020_mae_batch32_ep100_seed17/history.json)

第 91 轮权重的总览合并 Sentinel‑2、Landsat 8、Landsat 9 三类固定 Core VAL 和五类扩展留出卫星，每类两景，并补充 A 遮盖约 25% 的图。WorldView‑2 采用原生布局相符的两景。WorldView‑3 配对 VAL_EXT 缺少已训练的对应原生输出头，单独绘制两景通过有效支持筛查的 TRAIN 预测。[全量 A 与 B1 图](../outputs/pd_here_s60/native512_spectral_conv256_full13020_mae_batch32_ep100_seed17/best_predictions/epoch_091/sensor_predictions_with_core) · [布局覆盖与逐景误差](../outputs/pd_here_s60/native512_spectral_conv256_full13020_mae_batch32_ep100_seed17/best_predictions/epoch_091/sensor_predictions_with_core/prediction_examples.json)

固定 16 景样例的第 91 轮诊断显示，SPOT 6 B3 和 SPOT 7 B0 的预测全部低于各行真值色标下限。两例 MSE 为 0.016935 和 0.001614，均有超过 97% 来自均值偏差平方，块内梯度相关接近零。A、B1 块内梯度 RMS 分别只有真值的 18.0% 和 15.1%（逐景中位数），A 有 9 景的预测 MSE 不低于可见同波段均值基线。WorldView‑2 示例的斜纹逐像元匹配缓存 QA，由 UTM 最近邻视图中去除 5,461 个重复来源像元位置产生。[逐景误差分解](../outputs/pd_here_s60/native512_spectral_conv256_full13020_mae_batch32_ep100_seed17/best_predictions/epoch_091/loss_diagnostics/metrics.json) · [源图与 QA](../outputs/pd_here_s60/native512_spectral_conv256_full13020_mae_batch32_ep100_seed17/best_predictions/epoch_091/loss_diagnostics/worldview2_stripe_audit.png)

### 60 m 单空间 ViT 全量 25% 遮盖训练暂停

从全量无遮盖选优权重进入 13,020 TRAIN／273 VAL 的 A 25% 空间遮盖和 B1 整波段遮盖训练。模型含 93,456,982 个参数，batch32，MAE 调度，按 A/B1 等权原生验证 MSE 选优。用户要求暂停时，第 97 轮检查点已保存，共 39,479 次更新、完成轮训练与验证累计 6 小时 03 秒。第 98 轮在保存前中断。最佳为第 88 轮，A／B1 训练 MSE 为 0.00088015／0.00023873，验证 MSE 为 0.00111491／0.00071169，等权 0.00091330。第 97 轮验证 MSE 为 0.00112971／0.00072408，等权 0.00092690。[暂停状态](../outputs/pd_here_s60/full_native_ae_selection_seed17/s60-wholescene-spatialvit-mask25/status.json) · [曲线](../outputs/pd_here_s60/full_native_ae_selection_seed17/s60-wholescene-spatialvit-mask25/loss_curves.png)

重新载入第 88 轮权重后，273 景预测复算复现该轮记录的 A/B1 MSE。两套总览包含 Sentinel‑2、Landsat 8、Landsat 9 和其余有训练输出头的留出分层，共 10 个卫星分层。QuickBird‑2 和 WorldView‑3 的冻结留出缺少对应布局输出头。[A 预测](../outputs/pd_here_s60/full_native_ae_selection_seed17/s60-wholescene-spatialvit-mask25/best_predictions/epoch_088/A_overview.png) · [B1 预测](../outputs/pd_here_s60/full_native_ae_selection_seed17/s60-wholescene-spatialvit-mask25/best_predictions/epoch_088/B1_overview.png) · [逐卫星误差与原生网格](../outputs/pd_here_s60/full_native_ae_selection_seed17/s60-wholescene-spatialvit-mask25/best_predictions/epoch_088/prediction_examples.json)

### 空间卷积分辨率组加权 256 维的无遮盖 Autoencoder

使用按卫星分层并通过质检的 2,000 景子集，seed17 从头训练 10 轮、batch32、630 次 AdamW 更新。模型有 47,308,672 个参数，训练与逐轮验证共 133.38 秒。训练目标为全部 QA 有效原生像元。固定 275 VAL 中 272 景有对应的已训练输出头。第 9 轮为最佳，TRAIN／VAL MSE 为 0.00269143／0.00355696。第 10 轮为 last，分别为 0.00254864／0.00376752。

第 10 轮的留出原生梯度相关为 0.118，梯度 MSE 为 0.00042886。同一支持下，直接填充输入的逐块逐波段真值均值可得到像元 MSE 0.00098193、梯度 MSE 0.00040424。预测的共同块内模板能量占比为 51.9%，真值为 0.83%，该指标在 135 个父观测上有效。固定 Sentinel‑2、Landsat 8、Landsat 9 留出图仍有明显块状或近常数预测。当前表示和 Decoder 在此训练预算下未能可靠恢复全可见的输入细节，判断适用于这两个模块的组合。[结果及逐卫星表](../outputs/pd_here_s60/spectral_conv256_unmasked_2000_ep10_seed17/findings.md) · [第 10 轮预测](../outputs/pd_here_s60/spectral_conv256_unmasked_2000_ep10_seed17/predictions/last_epoch_010/overview.png) · [曲线](../outputs/pd_here_s60/spectral_conv256_unmasked_2000_ep10_seed17/loss_curves.png)

同样本和同预算的 Decoder 512 维组有 181,242,496 个参数，训练与逐轮验证共 156.01 秒。第 7 轮为 best，VAL MSE 0.00313862。第 10 轮 TRAIN／VAL MSE 为 0.00247814／0.00332139，VAL MSE 比 128 维组同轮下降 11.8%，逐景复算的降幅约 95% 来自均值偏差平方下降。原生梯度 MSE 为 0.00042999，和 128 维组同轮接近。梯度相关从 0.118 降到 0.087，预测共同模板能量从 51.9% 降到 39.6%，真值为 0.83%。扩宽改善像元均值及共同模板占比，块内细节误差仍高于逐块真值均值基线。[宽度对照](../outputs/pd_here_s60/spectral_conv256_unmasked_decoder512_2000_ep10_seed17/findings.md) · [同预算曲线](../outputs/pd_here_s60/spectral_conv256_unmasked_decoder512_2000_ep10_seed17/width_comparison_curves.png) · [固定预测](../outputs/pd_here_s60/spectral_conv256_unmasked_decoder512_2000_ep10_seed17/predictions/last_epoch_010/overview.png)

### 60M地理Patch-单空间ViT 的无遮盖 Autoencoder

沿用 2,000 TRAIN、272 景共同可评分 VAL、seed17、batch32 与 630 次 AdamW 更新，使用原版一层 128 维全局空间 ViT 和两层 128 维 Decoder。参数量 33,095,362，训练与逐轮验证共 197.51 秒。第 10 轮同时为 best 和 last，TRAIN／VAL MSE 为 0.00088285／0.00129223。相对 120 米双分支的 Decoder 128／512 维组第 10 轮，VAL MSE 分别下降 65.7%／61.1%。

原生梯度相关提高到 0.222，梯度 MSE 为 0.00039750。按相同的物理 120 米块评价，预测共同模板能量从 51.9%／39.6% 降到 3.82%，跨块边界梯度 MSE 明显下降。相对双分支 128 维组，120 米块内部梯度 MSE 接近持平。Landsat 8 和 9 留出梯度相关提高较多，Sentinel‑2 仍为 0.118，其梯度 MSE 高于双分支 128 维组 2.9%。这项对照同时改变 Patch 尺寸、输入投影和 Encoder，反映架构组合的效果。[逐卫星结果](../outputs/pd_here_s60/spatial60_unmasked_2000_ep10_seed17/findings.md) · [三组曲线](../outputs/pd_here_s60/spatial60_unmasked_2000_ep10_seed17/architecture_comparison_curves.png) · [固定预测](../outputs/pd_here_s60/spatial60_unmasked_2000_ep10_seed17/predictions/last_epoch_010/overview.png)

### 60 米与 120 米单空间 ViT 的无遮盖对照

120M地理Patch-单空间ViT 使用同一 2,000 TRAIN、272 景共同可评分 VAL 和 630 次 AdamW 更新，保持一层 128 维 Encoder 与两层 128 维 Decoder，主干从相同张量初始化。Patch 尺寸决定布局输入输出层和切片。120 米版有 128,857,952 个参数，训练与逐轮验证用时 66.21 秒，较 60 米版的 197.51 秒更短。第 10 轮为 best 和 last，TRAIN／VAL MSE 为 0.00113502／0.00186856。60 米版同轮 VAL MSE 为 0.00129223，低 30.8%。

统一按物理 120 米块评价时，120 米单空间版的共同模板能量为 38.4%，60 米单空间版为 3.82%。原生梯度相关分别为 0.132 和 0.222。120 米单空间版优于同 Patch 尺寸的两组卷积双分支的像元 MSE，但图中仍可见重复方格。两组单空间版的 120 米块内梯度 MSE 接近，60 米版的跨块边界梯度误差更低。结果支持在当前架构与预算下使用更小的地理 Patch 改善重建。[四组对照](../outputs/pd_here_s60/spatial120_unmasked_2000_ep10_seed17/findings.md) · [曲线](../outputs/pd_here_s60/spatial120_unmasked_2000_ep10_seed17/architecture_comparison_curves.png) · [固定预测](../outputs/pd_here_s60/spatial120_unmasked_2000_ep10_seed17/predictions/last_epoch_010/overview.png)

### 120 米 Query 双分支工程验证

三种融合宽度分别通过真实 GPU 的 A/B1 单步更新、验证、Viewer 写入及最佳权重严格重载。256、512、1024 维分别为 15,811,552、21,094,624、41,097,952 个参数。[逐宽度 A、B1、参数量及耗时](../outputs/pd_here_s60/adaptive_query_verification.json)

### 120 米 Query 双分支 256 维的 2,000 景子集训练

GPU 0 的真实 batch16 测试中，逐景、驻留逐景和驻留合批分别为 14.3、17.0、44.7 景/秒。合批相对逐景为 3.13 倍，12 景尾批的 A/B1 损失与梯度相对 L2 差异为 0.021% 和 0.175%，最大景保持原生切片。正式运行使用合批、seed17、AdamW 恒定学习率 0.0001、batch16，A 遮盖约 25% 的合法空间组，B1 遮盖一个有效波段。[真实 GPU 对照](../outputs/pd_here_s60/adaptive_query256_mask25_preflight_seed17/benchmark.json)

模型从头完成 10 轮／1,250 次更新。第 10 轮同时为 best 和 last，A／B1 训练损失为 0.00396897／0.00390252，固定 275 景 Core VAL 上的验证 MSE 为 0.00809383／0.00892401，等权 MSE 为 0.00850892。参数量为 15,811,552，各轮训练与评价累计 7:08.48，从装载到结束 7:46.88。此前整景运行的 A 遮盖协议为约 75%，比较 A 时需匹配隐藏目标。[逐轮记录](../outputs/pd_here_s60/adaptive_query256_mask25_2000_ep10_seed17/history.json) · [曲线](../outputs/pd_here_s60/adaptive_query256_mask25_2000_ep10_seed17/loss_curves.png) · [权重](../weights/pd_here_s60/s120-adaptive-query-256/adaptive_query256_mask25_2000_ep10_seed17)

固定六景 B1 的共同块内模板能量占比中位数为预测 80.8%、真值 0.61%，第 10 轮仍有明显重复纹理。旧全量卷积双分支第 91 轮在相同六景上的 B1 为预测 16.3%、真值 0.61%。两份权重的训练数据量、预算和 A 协议不同，六景诊断用于说明各自的现象。[新版预测与纹理](../outputs/pd_here_s60/adaptive_query256_mask25_2000_ep10_seed17/best_predictions/epoch_010/prediction_examples.json) · [旧全量第 91 轮预测与纹理](../outputs/pd_here_s60/native512_spectral_conv256_full13020_mae_batch32_ep100_seed17/best_predictions/epoch_091/prediction_examples.json)

### Query GSD6 原生 Patch 遮盖与结构损失对照

P1 在相同 2,000 TRAIN、272 VAL、初始权重和 630 次更新下比较固定 120 米及 GSD6。Sentinel‑2 主反射率的平均 Token 数从 121 增至 482，第 10 轮原生梯度相关从 0.065 提高到 0.144，模板能量由 76.6% 降至 32.4%，梯度 MSE 从 0.000586 变为 0.000589。GSD6 使 Landsat Patch 增至 180 米，两类 OLI 的梯度相关下滑。GSD6 用时 577.14 秒，固定组 243.96 秒，各有 15,811,552 个参数。该结果支持继续做结构损失验证，S2 像元 MSE 仍高于同输入的逐块均值基线。[P1 报告](../outputs/pd_here_s60/query_gsd6_v1_seed17/P1_FINDINGS.md) · [两组训练曲线](../outputs/pd_here_s60/query_gsd6_v1_seed17/p1_learning_curves.png)

P2 三种损失各完成同预算无遮盖重建。GSD6 的 MSE、Charbonnier 和 Charbonnier＋梯度第 10 轮归一化 VAL MSE 分别为 0.005135、0.009957、0.009328。S2 主反射率组的组合损失将原生梯度相关由 0.144 提到 0.175，模板由 32.4% 降到 16.2%，像元 MSE 由 0.006212 升到 0.018636，Bias² 达对照的 3.4 倍。两种损失未通过遮盖正式对照的质量门槛。[P2 报告](../outputs/pd_here_s60/query_gsd6_v1_seed17/P2_FINDINGS.md) · [四组完整预测](../outputs/pd_here_s60/query_gsd6_v1_seed17/completed/README.md)

执行优化在 RTX 5090 上重放全部 2,000 景的 MSE 前后向，耗时从 80.94 秒降至 41.12 秒，采样 GPU 利用率中位数从 29% 提至 45%。240 景短测的 Charbonnier 和 Charbonnier＋梯度耗时分别下降 40.6% 和 25.6%，A/B1 的遮盖梯度对照通过。重放使用固定权重，优化器更新为零。[执行加速实测](../outputs/pd_here_s60/query_gsd6_v1_seed17/execution_benchmark/README.md)

采用上述执行路径，三种 GSD6 损失从 seed17 同一初始化重新训练 20 轮，每组 1,260 次更新和 15,811,552 个参数。共同 VAL 上第 20 轮 MSE 依次为 0.002641、0.007999、0.007341，MSE 组第 19 轮取得最低值 0.002378。逐轮训练与验证累计为 969.65、1007.72、1129.91 秒。Sentinel‑2 主反射率的组合损失将模板能量由 21.88% 降至 11.74%，梯度 MSE 由 0.000569 降至 0.000515，同时像元 MSE 由 0.002941 升至 0.012611。三组在相同的 272 VAL 原生支持上完成 best/last 评价。[20 轮结果、权重与固定预测](../training-runs/pd_here/query_gsd6_20ep_seed17/README.md)

融合 512／Decoder 512 的 GSD6 使用像元 MSE＋原生梯度 MSE，权重 1.0，同数据与预算完成 20 轮。参数量为 27,502,816，训练与验证累计 1,310.16 秒。最佳为第 18 轮，VAL MSE 0.001990，相对 256／128 MSE 的最佳值低 16.3%。第 20 轮同支持对照中，Sentinel‑2 的原生像元 MSE 为 0.002461、梯度 MSE 为 0.000530，均低于原 MSE 组；模板占比升至 29.26%。整套配置同时改变融合宽度、Decoder 宽度和损失。[加宽实验与全卫星预测](../training-runs/pd_here/query_gsd6_fusion512_decoder512_mse_grad_20ep_seed17/README.md)

GSD12 融合 512／Decoder 128 的无遮盖 AE 用像元 MAE＋原生梯度 MAE，在相同成员和预算完成 20 轮。参数量 21,094,624，训练与验证累计 689.29 秒，较 GSD6 512／512 缩短 47.4%。最低 VAL MSE 为第 19 轮的 0.006837，最低 VAL MAE 为第 20 轮的 0.050214。相比 GSD6，Sentinel‑2 第 20 轮原生 MAE 从 0.03422 升至 0.05961，共同 120 米模板能量从 29.26% 升至 69.51%，梯度相关从 0.1876 降至 0.0827。Patch 尺度、Decoder 宽度和损失共同改变。[GSD12 曲线、权重和预测](../training-runs/pd_here/query_gsd12_fusion512_decoder128_mae_grad_20ep_seed17/README.md)

同一 GSD12 512／128 架构与初始化下补跑纯 MSE 和纯 Charbonnier，各 20 轮、1,260 次更新。统一用 VAL 像元 MSE 评分，两组最佳分别为第 19 轮 0.003179 和第 20 轮 0.008888，训练与验证累计 433.30 和 459.12 秒。MSE 组第 20 轮 Sentinel‑2 原生像元 MSE 0.004435，低于 Charbonnier 的 0.016359 和 MAE＋梯度的 0.014674。共同 120 米模板能量依次为 78.14%、75.05%、69.51%，MSE 对整体像元误差的改善伴随更强的模板占比。[同架构损失对照与预测](../training-runs/pd_here/query_gsd12_fusion512_decoder128_mse_charbonnier_20ep_seed17/README.md)

同架构的 MSE＋原生梯度 MSE（权重 1.0）完成 20 轮、1,260 次更新，训练与验证累计 596.23 秒。第 18 轮最佳 VAL MSE 为 0.002834，较纯 MSE 的 0.003179 低 10.8%。在第 20 轮的 Sentinel‑2 原生支持上，跨块梯度 MSE 从 0.001255 降至 0.001073，块内去均值 MSE 从 0.000944 降至 0.000939，仍高于逐块均值参照的 0.000928。四组在保持块均值的输入扰动下，两个分支的相对响应均低于 0.6%。同一真实验证面板的边界／块内预测跳变能量比约为 291–424，真值为 1.04。[实验结果](../training-runs/pd_here/query_gsd12_fusion512_decoder128_mse_grad_20ep_seed17/README.md) · [机制诊断](../training-runs/pd_here/query_gsd12_fusion512_decoder128_mse_grad_20ep_seed17/MECHANISM.md)

### 120mPatch-空间直接编码-光谱只更新-全局两层-256维度encoder

同冻结 2,000 TRAIN／272 VAL、MSE＋原生梯度 MSE 和 20 轮预算下，直接位置投影版完成 1,260 次更新，参数量 28,871,808，训练与验证累计 632.07 秒。最佳轮 19，VAL MSE 为 0.002304，末轮为 0.002656。240 景兼容合批前后向较逐景快 2.25 倍。第 20 轮相同 40 景 Sentinel‑2 主反射率上，去均值块内 MSE 从 GSD12 的 0.000939 降至 0.000845，低于均值参照的 0.000928。模板占比从 81.19% 降至 74.48%。六景固定 TRAIN 的块内排列扰动使新版空间 Token 相对 RMS 改变 1.24%，原版为 0.49%。Landsat 对照同时改变物理 Patch 尺寸，Sentinel‑2 均为 120 米。[训练结果、预检与预测](../training-runs/pd_here/patch120_direct_spatial_spectral_update_encoder256_ae20_seed17/README.md)

仅空间消融移除逐波段 ViT 与光谱交叉注意力。共享初始化、固定 120 米几何、损失、合批路径与 20 轮预算一致。参数量 26,301,824，训练与验证累计 441.79 秒，较光谱更新版减少 30.1%。最佳为第 20 轮，VAL MSE 0.002238，较光谱更新版最佳值低 2.9%。同一 40 景 Sentinel‑2 末轮模板能量占比从 74.48% 降至 55.89%，块内去均值 MSE 从 0.000845 降至 0.000809，跨 120 米 Patch 的梯度 MSE 从 0.000933 升至 0.000963。[仅空间消融、曲线与预测](../training-runs/pd_here/patch120_direct_spatial_only_encoder256_ae20_seed17/README.md)

### 120 m 逐波段局部编码与原生足迹光谱更新

参数量 26,296,741。真实 Sentinel‑2 的 A/B1、Landsat 8 的 B1 和 22,147,564 有效像元的大景通过 GPU 前反向检查，遮盖值替换为 NaN 后原生预测逐像元一致，单步工程检查点和 AdamW 状态可恢复。[GPU 核验](../outputs/pd_here_s60/footprint_spectral_smoke_seed17/verification.json)

RTX 5090 同权重的 80 景前反向（含 16 景尾批）从逐景 7.79 秒降至兼容合批 2.38 秒，最大父景从 23.57 秒降至 7.56 秒。选择单父最多 256 个可合批 Patch、原生像元样本组块 262,144。选择配置在代表批上的编码关键层梯度相对 L2 差异为 0.161%。2,000 TRAIN 的 A/B1 固定权重重放用时 77.49 秒，峰值分配 4.92 GiB。单有效 Patch 采用 60 m 子区遮盖的成员为 452 TRAIN 和 135 VAL。[执行预检](../outputs/pd_here_s60/footprint_spectral_execution_seed17/execution_preflight.json)

固定 2,000 TRAIN／272 VAL 的 A/B1 配对实验完成 20 轮、1,260 次 AdamW 更新。seed17、batch32，训练目标为像元 MSE＋原生梯度 MSE，最佳按 A/B1 等权验证像元 MSE 选择。第 19 轮最佳，A／B1 验证 MSE 为 0.00493377／0.00477361，末轮为 0.00536327／0.00483438。训练加逐轮验证累计 1,559.86 秒，峰值分配 5.13 GiB。[状态、曲线与权重](../training-runs/pd_here/patch120_footprint_spectral_paired20_seed17/paired) · [Viewer](../training-runs/pd_here/viewer/patch120-footprint-spectral-paired20-seed17)

同成员、同损失和相同初始权重的无遮盖 AE 随后独立完成 20 轮、1,260 次更新。第 16 轮最佳，训练 MSE＋原生梯度 MSE 为 0.00338459，验证像元 MSE 为 0.00371634，末轮验证为 0.00419678。训练加逐轮验证累计 859.09 秒，峰值分配 5.13 GiB。旧 120 m 直接编码＋光谱更新在同 AE 口径的最佳 MSE 为 0.00230438，本版高 61.3%。该比较涉及局部编码、光谱交互与读出三个 Patch 内环节。[状态、曲线与权重](../training-runs/pd_here/patch120_footprint_spectral_ae20_seed17/ae) · [Viewer](../training-runs/pd_here/viewer/patch120-footprint-spectral-ae20-seed17)

三项原生评价都用各实验的最佳权重及 272 景共同验证成员。固定图含 Sentinel‑2、Landsat 8、Landsat 9 和六个扩展传感器分层。无遮盖固定图中，Sentinel‑2 重建呈块状，Landsat 8 重建仍有条纹。[A 预测](../training-runs/pd_here/patch120_footprint_spectral_paired20_seed17/paired/native_eval_A/best_epoch_019/satellites.png) · [B1 预测](../training-runs/pd_here/patch120_footprint_spectral_paired20_seed17/paired/native_eval_B1/best_epoch_019/satellites.png) · [无遮盖 AE 预测](../training-runs/pd_here/patch120_footprint_spectral_ae20_seed17/ae/native_eval/best_epoch_016/satellites.png)

### 可变尺度-每波段64区域Token-跨波段ViT-两次分配

同一 2,000 TRAIN／272 VAL、20 轮、1,260 次更新，训练为 MSE＋原生梯度 MSE、验证为像元 MSE。区域版有 236,812 个参数，训练与验证累计 465.13 秒，峰值分配 2.08 GB。第 20 轮为最佳，MSE（验证）0.00061843，固定 120 米仅空间版为 0.00223842。同样的 40 景 S2 第 20 轮共同 120 米模板占比由 55.89% 降到 4.39%，但块内去均值 MSE 由 0.000809 升至 0.000885，原生梯度相关由 0.1219 降至 0.0702。固定 S2 B04 面板的 64 槽有效长度约为 62–860 像元，全部有效像元均计入归属。[结果、区域图和权重](../training-runs/pd_here/native_region64_two_pass_ae20_seed17/README.md)

### 64 个学习式 Query 与坐标 Decoder

从头完成同一 2,000 TRAIN／272 VAL、20 轮和 1,260 次更新。模型有 233,225 个参数，MSE＋原生梯度 MSE（训练）在第 20 轮为 0.00241941，MSE（验证）最低为 0.00236609（第 20 轮）。训练与逐轮验证累计 538.75 秒。原 64 Token 版在相同数据、损失与预算下的验证 MSE 为 0.00061843。[运行记录](../outputs/pd_here_s60/learned_query_region64_ae20_seed17/ae/history.json) · [固定预测图](../outputs/pd_here_s60/learned_query_region64_ae20_seed17/ae/native_eval/best_epoch_020/satellites.png)

在共同的 40 景 Sentinel-2 上，原生梯度相关由原模型的 0.0702 降至 0.00049，原生梯度 MSE 从 0.00049476 升至 0.00050684。预测的梯度 RMS 比从 0.221 升至 0.469，但共同 120 米模板能量由 4.39% 升至 14.21%。新版同波段 64 个 Token 的平均两两余弦为 0.985，固定预测中的规则格纹与真实边缘对不上。[逐景指标](../outputs/pd_here_s60/learned_query_region64_ae20_seed17/ae/native_eval/best_epoch_020/metrics.json)

推理时将 Decoder 读取的每波段 64 个 Token 替换成该波段平均 Token 的 64 份副本。上述 40 景的 MSE 从 0.00398803 变为 0.00398720，相对变化约 0.02%。这组固定权重对 64 个 Token 之间差异的利用有限。[平均 Token 对照](../outputs/pd_here_s60/learned_query_region64_ae20_seed17/ae/native_eval/best_epoch_020/query_mean_ablation.json)

固定坐标注意力查询和读出的 Token，仅将直接送入输出 MLP 的逐像元坐标特征替换为各波段有效像元的平均坐标特征。40 景 Sentinel-2 重建的空间 RMS 平均剩下 9.2%，MSE 从 0.00398803 变为 0.00395995。当前权重的大部分像元间变化来自直接坐标输入。[坐标输入对照](../outputs/pd_here_s60/learned_query_region64_ae20_seed17/ae/native_eval/best_epoch_020/decoder_position_ablation.json)

### 多波段自适应区域 Tokenizer（每波段 64 Token）工程预检

新架构有 1,349,252 个参数。RTX 5090 的 BF16 预检覆盖 FLAIR Sentinel‑2 无遮盖 AE 单步 AdamW、Sentinel‑2 与 Landsat 8 的 A/B1 前反向，以及独立大景的 AE 前反向。大景含 22,147,564 个 QA 有效像元。每轮归属的 64 槽质量总和与可见像元数一致，整波段遮盖时两轮观测质量为零。模型及优化器检查点可重新载入。预检权重仅用于工程核查。

固定 Sentinel‑2 与 Landsat 8 样本缓存 Key/Value 后，前反向中位耗时分别由 117、75 毫秒降至 72、59 毫秒，两种执行方式的 BF16 预测在这两景逐像元一致。大景采用 262,144 像元分块时中位前反向耗时 3.18 秒，峰值分配 0.85 GiB。将分块提高至 524,288 后为 2.98 秒和 1.29 GiB。默认使用 262,144 平衡时延和显存。[预检记录](../outputs/pd_here_s60/adaptive_region_tokenizer_v1_smoke_seed17/verification.json)

在 RTX 5090 上固定权重重放一轮无遮盖 AE，batch32。2,000 景 TRAIN 共 63 批，前反向用时 60.58 秒，272 景 VAL 用时 1.42 秒，合计 62.00 秒。首次数据装载另计 13.31 秒，训练段峰值分配 1.36 GiB，优化器更新为零。[整轮计时](../outputs/pd_here_s60/adaptive_region_tokenizer_v1_smoke_seed17/epoch_throughput.json)

### 多波段自适应区域 Tokenizer（每波段 32 Token）工程预检

32 槽版含 1,345,028 个参数，通过 2,215 万有效像元的大景前反向、Sentinel‑2 和 Landsat 8 的 A/B1 检查及 AdamW 检查点恢复。对应 64 槽历史计时，使用相同成员、seed17、batch32 和像元分块，在独立的 RTX 5090 计时中重放固定权重的 2,000 TRAIN 和 272 VAL。训练段 62.47 秒，验证段 1.33 秒，合计 63.81 秒。64 槽记录为 62.00 秒。训练段峰值分配由 1.36 GiB 降至 1.09 GiB，约下降 20%。精度和细节恢复待正式训练对照。[32 槽预检](../outputs/pd_here_s60/adaptive_region_tokenizer_v1_32slots_smoke_seed17/verification.json) · [整轮计时](../outputs/pd_here_s60/adaptive_region_tokenizer_v1_32slots_smoke_seed17/epoch_throughput.json)

固定权重和 256 景 TRAIN 交替计时，四窗口版经缓存优化、批量读取窗口长度与异步上传后由 6.77 秒降至 6.40 秒，峰值分配由 1.38 GiB 增至 2.95 GiB。固定 A、B1 和两组 AE 的 BF16 预测逐像元一致，最大的梯度相对 L2 差异为 0.015%。262,144 像元的分块大小在这组对照中固定，扩大至 524,288 的独立试测在最大景产生约 3.34% 的梯度相对差异。把跨波段窗口注意力替换为整父景 Token 注意力的计时对照用时 4.96 秒，较优化后的四窗口版少约 23%。最大单景的原四窗口、优化四窗口、整景注意力用时中位数分别为 3.10、3.47 和 3.06 秒，整景候选尚无重建精度对照。[交替计时与正确性检查](../outputs/pd_here_s60/adaptive_region_tokenizer_v1_32slots_execution_seed17/execution_and_window_ablation.json)

优化后的四窗口版独立重放 2,000 TRAIN／272 VAL，固定权重前反向与验证分别耗时 52.03 秒和 1.22 秒，合计 53.25 秒。训练段峰值分配为 2.69 GiB，首次加载另计 11.47 秒。独立整轮的运行条件存在波动，执行优化的直接收益以同批交替计时为参照。[优化版整轮计时](../outputs/pd_here_s60/adaptive_region_tokenizer_v1_32slots_execution_seed17/epoch_throughput.json)

### 同网格共享多尺度空间树工程预检

模型有 622,818 个参数。RTX 5090 BF16 检查包括一景 FLAIR Sentinel‑2 的无遮盖 AE AdamW 更新、混合 10／20 m Sentinel‑2 的 A/B1，以及 30 m Landsat 8 的 B1。将遮盖值替换为 NaN 后，固定实景的叶节点与预测逐像元一致。Sentinel‑2 的 1,024 Token 预算下记录到 181 对跨分辨率相交叶。最大景包含 22,147,564 个有效像元，按严格四兄弟规则至少需要 3,108 个波段 Token。给定 4,096 上限时实际选出 4,092 个 Token，产生 811 对相交叶，AE 前反向 8.83 秒，峰值分配 7.13 GiB。单步工程权重和 AdamW 状态均已重新载入。[工程预检](../outputs/pd_here_s60/shared_spatial_tree_smoke_seed17/verification.json)

在同一 2,000 TRAIN／272 VAL 上，以 RTX 5090 BF16、batch32 和逐父景梯度累积完成固定权重整轮计时。63 个训练批前反向耗时 126.40 秒，验证 5.06 秒，合计 131.46 秒。首次加载另计 11.87 秒，训练峰值分配 6.81 GiB，GPU 利用率采样中位数 69%。除了两景 TRAIN 分别按最低树根需求将 Token 预算提高至 2,048 和 4,096，其余使用 1,024。训练目标额外包含权重 0.1 的评分与子节点恢复损失，计时期间优化器更新为零。[整轮计时](../outputs/pd_here_s60/shared_spatial_tree_benchmark_seed17/epoch_throughput.json)

同一 RTX 5090 上对 192 景交替计时，32 槽 Tokenizer 的兼容布局合批前反向为 4.41 秒，强制逐景为 11.34 秒，共享空间树逐景为 9.58 秒。该样本的普通批次差距主要来自合批能力。单个 2,215 万有效像元的共享空间树大景用分段反向归因，Decoder 前向为 2.01 秒，Decoder 与原生损失反向为 3.39 秒，两段合计约占分段总计时的 86%。树叶预算只限制主干接收的波段 Token，原生像元重建和边缘邻区融合仍按像元数执行。[分段与配对计时](../outputs/pd_here_s60/shared_spatial_tree_benchmark_seed17/stage_comparison.json)

空间树兼容布局合批与 Decoder 线性分解后保留 622,818 个参数。192 景同权重交替前反向由 13.07 秒降至 5.21 秒，最大景的配对中位数由 5.26 秒降至 1.41 秒。完整 2,000 TRAIN／272 VAL 固定权重重放用时 51.35 秒，其中训练前反向 48.93 秒、验证 2.42 秒，峰值分配 6.81 GiB。真实 A/B1 的 FP32 预测最大绝对差为 4.47×10⁻⁷，梯度相对 L2 差异低于 2.5×10⁻⁷，配对测试的叶节点选择一致。在最大景以 FP32 Decoder 为参考，BF16 梯度相对 L2 误差由 43.80% 降至 2.31%。[配对与精度检查](../outputs/pd_here_s60/shared_spatial_tree_accelerated_seed17/paired_execution.json) · [整轮计时](../outputs/pd_here_s60/shared_spatial_tree_accelerated_seed17/epoch_throughput.json)

### 同网格共享多尺度空间树 2,000 景无遮盖 AE 20 轮

加速版从随机初始化完成 2,000 TRAIN／272 VAL、seed17、batch32、20 轮和 1,260 次 AdamW 更新，固定 lr `1e-4`、weight decay `0.04`。训练使用 Charbonnier＋原生梯度 Charbonnier＋0.1×空间树辅助损失，验证采用原生像元 MSE。模型 622,818 个参数，轮内训练与验证合计 17 分 07 秒，端到端 17 分 42 秒，峰值显存分配 6.81 GiB。第 17 轮验证 MSE 0.00293556，为最佳，第 20 轮为 0.00296240。[运行目录与命令](../training-runs/pd_here/shared_spatial_tree_ae20_seed17/README.md) · [曲线](../training-runs/pd_here/shared_spatial_tree_ae20_seed17/loss_curves.png)

最佳权重的原生梯度相关在 AE、A、B1 分别为 0.0612、0.0113、−0.0222。A 空间遮盖与 B1 整波段遮盖为无遮盖模型的零样本诊断，均覆盖 272 景，MSE 分别为 0.0219160 和 0.0312881。AE 的中心化 MSE 为 0.00132184，Bias² 为 0.00161372；整波段目标均值作为事后常数参照，MSE 为 0.00149870。原生梯度相关仍低。预测总览覆盖 12 个卫星分层，QuickBird‑2、WorldView‑2 和 WorldView‑3 的三景补充留出单列。[逐卫星与原生指标](../training-runs/pd_here/shared_spatial_tree_ae20_seed17/native_eval/best_epoch_017/metrics.json)

### 传感器与 GSD 验证

用新版 256 维第 10 轮权重在 275 Core VAL 和 1,217 个配对合格的 VAL_EXT 父观测上前向验证，共覆盖 12 个传感器分层，参数量 15,811,552，含数据核验的耗时约 56 秒，优化器更新为零。逐卫星和产品域分别记录 A、B1 和样本数，DN 用原训练域的尺度。不同辐射域的原生 MSE 分开解释。[覆盖与原生误差](../outputs/pd_here_s60/sensor_gsd_validation_seed17/evaluation.json)

预测图同时展示固定 Core VAL 的 Sentinel‑2、Landsat 8、Landsat 9 和六类扩展留出卫星，每类两景。图中标出实际入模 GSD、地面范围和米制比例尺。SpaceNet 质检移除两景低支持的 VAL_EXT，使用有效掩膜在余下八景 WorldView‑3 上重算 Query 版验证，A／B1 MSE 为 0.084462／0.104302。旧评分使用了有大量误标零填充的目标，须以校正报告解释该组表现。[A 总览](../outputs/pd_here_s60/sensor_gsd_validation_seed17/predictions_with_core/A_overview.png) · [B1 总览](../outputs/pd_here_s60/sensor_gsd_validation_seed17/predictions_with_core/B1_overview.png) · [样本和逐波段误差](../outputs/pd_here_s60/sensor_gsd_validation_seed17/predictions_with_core/prediction_examples.json) · [校正 WorldView‑3 结果](../outputs/pd_here_s60/sensor_gsd_validation_seed17/coverage_qc_revision/worldview3_rescored.json)

同一 12 景 S2、同一 1.2×1.2 km 地面范围、同样的 A/B1 遮盖与 10×10 个地理 Patch，10 m 数据经面积平均构造 20 m 和 30 m 输入，预测统一在共同 60 m 目标网格评分。10、20、30 m 的 A MSE 分别为 0.003049、0.003087、0.006032，B1 分别为 0.009244、0.012736、0.021051。该结果仅适用于固定权重与这批降采样对照。[配对逐景结果](../outputs/pd_here_s60/sensor_gsd_validation_seed17/evaluation.json)

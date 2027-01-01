# 跨卫星地表表征

## Joint v17

当前格式 17 仅使用本版本清查、门禁、导出和断点，输出位于 `outputs/pd_here_s60/stage79_joint_v17/`。沿用 v16 双流抽样与 WSD。

- 四级 FPN 在空间遮挡和波段丢弃上重建完整变换值。C2+C3 融合状态和 C3 原生状态通过统一物理响应头逐格重建。仅在丢弃波段的空间可见区域施加 0.10 权重的景内对比，有效单元数至少为 4。
- 潜在项独立升温。控制器只在升温结束后每 50 步的测量点调整对应权重，首个允许更新的实际步索引分别为 1001 和 2001。退火期保持冻结。

## 历史 Joint v16

v16 配置为 `base / single / phys`，输出仅写入 `outputs/pd_here_s60/stage79_joint_v16/`。按顺序执行 `scripts/gate79_v3.py` 的 `environment`、`census` 和 `check --arch base --entry-mode single --desc-mode phys --seed 73`。版本 15 的导出、断点和门禁不能复用。

- 掩蔽流在每批 20 景中抽取满幅多光谱 10 景、其他满幅 5 景、中网格 3 景、小网格 2 景。单景监督按空间遮挡和波段丢弃分别归约。细节分支仅读取 C0/C1。C2 和 C3 独立投影并共享物理响应头，局部项要求有效单元数至少为 4。
- `j_cj` 在配对权重非零时另取完整源 20 景，跨载荷与同载荷时相各半。每个源在该步取一条有支持的边，各方向按边数的 0.65 次幂轮换。启用 `--exclude-same-sat-landsat` 后有 17,337 条可加载边，其中 17,301 条提供监督。`u` 沿用相同掩蔽流，不构建配对流。
- `--total-steps 14000 --stop-at 4000` 保留平台期检查点。续跑用原配置和 `--resume`，不再指定 4K 停点。独立收尾对照使用新名称并指定 `--fork-decay-from <step_3000.pt> --decay-steps 1000`，总步数由断点与退火长度决定。两个潜在预测权重每 50 步按 L2、L3 末块梯度调整，退火期冻结。

## 历史记录

Joint v11 基于私有归档 `0f01e43`。以 `--entry-mode single` 复现 v10 入口，默认 `dual` 解耦共同核与差异核，另有零初始化共享像元核。两组共享同一数值描述、主干、采样、损失、优化与分级监控。所有新产物写入 `outputs/pd_here_s60/stage79_joint_v11`，格式 11 拒绝所有旧格式与另一入口的导出配置、预检和训练断点。见 [实测结果](docs/RESULTS.md)。

## Stage 79 联合物理观测描述与动态卷积入口

在 earth-representation 目录下运行。通过 `python scripts/build_sensor_physics.py` 从本地 ESA 工作簿与 Landsat 官方压缩包再生曲线。工作树缺少压缩包时从本机只读路径查找。原始数据、冻结清单、跨传感器目录、Swin 权重与 CUDA 环境仍须单独提供。

### 从真实清单开始

```bash
python scripts/gate79_v3.py environment
python scripts/gate79_v3.py census
python scripts/gate79_v3.py check --arch base --desc-mode phys --seed 73 --entry-mode single
python scripts/gate79_v3.py check --arch base --desc-mode phys --seed 73 --entry-mode dual
python scripts/gate79_v3.py equivalence
```

`census` 先冻结不可用的观测，再统计实测响应覆盖率、各方向的匹配单元、同星反演对及影像和潜在特征的监督覆盖。`stats` 仅作为兼容命令检查可用性，无训练集统计拟合。每种描述及随机种子单独验收。预检使用真实权重及数据，拟合冻结线性探针，基础模型更新数为零。任何检查失败时先查看 `s79joint_ep00_<架构>_<入口>_<模式>_<种子>/preflight.json`。只有该模式全部硬检查通过后 `passed` 才为真。

### 训练与评测命令

以下是通过真实验收后供实验使用的命令，交付时未启动训练。每个运行名须以 `s79joint_` 开头。P 和 I 各自使用相同种子下经过验收的初始权重，同一入口与描述模式内复用 1,250 步断点。两种入口从零独立开始。两个训练阶段都保持 `--total-steps 14000`，中间停点使用 `--stop-at`。恢复中断的同名任务使用 `--resume`，沿用原配置并去掉 `--init-prefix`。

```bash
python scripts/train_stage79_v3.py --name s79joint_pu --desc-mode phys --pair-mode u --seed 73 --stop-at 1250
python scripts/train_stage79_v3.py --name s79joint_pj --desc-mode phys --pair-mode j_cj --seed 73 --init-prefix outputs/pd_here_s60/stage79_joint_v7/s79joint_pu/step_1250.pt
python scripts/train_stage79_v3.py --name s79joint_pu --desc-mode phys --pair-mode u --seed 73 --resume
python scripts/train_stage79_v3.py --name s79joint_iu --desc-mode id --pair-mode u --seed 73 --stop-at 1250
python scripts/train_stage79_v3.py --name s79joint_ij --desc-mode id --pair-mode j_cj --seed 73 --init-prefix outputs/pd_here_s60/stage79_joint_v7/s79joint_iu/step_1250.pt
python scripts/train_stage79_v3.py --name s79joint_iu --desc-mode id --pair-mode u --seed 73 --resume
```

`j_nocj` 只关闭跨观测潜在预测。`--exclude-same-sat-landsat` 剔除同日同星 OLI 与 TIRS 配对，两种描述都支持。4,000 步用于观察收敛和组内差异，不能单凭这一点否决新入口。正式结果按相同源曝光量、初始化和评测协议比较。

```bash
python scripts/eval_stage79_v3.py scorecard --ckpt outputs/pd_here_s60/stage79_joint_v7/s79joint_pj/ema_last.pt --adapter stage79_v3 --name s79joint_pj --seeds 73,173,273
python scripts/eval_stage79_v3.py probe s79joint_pj
python scripts/eval_stage79_v3.py h1 s79joint_pj
python scripts/eval_stage79_v3.py temporal_delta s79joint_pj
```

正式下游评测使用导出的 EMA 编码器。`h1` 与 `temporal_delta` 使用联合训练检查点中的在线编码器和预测网络，单景组没有训练跨观测预测头。`probe` 只用于冻结后的属性估计。在方案锁定前不打开保留的观测组合。推理时只需物理模式的编码器导出。在能导入 `scripts` 与 `src` 的 Python 环境中，`load_encoder(path, device="cpu", for_inference=True)` 返回编码器和元信息，调用 `encoder.encode_views([view], [metadata])` 即得到四级空间特征。`view` 采用 `pd_here_stage68.data.View`，保留原生尺度、产品工作网格、日期和逐通道 QA。

### 历史版本及归档

- **Stage 79 v3 问题复核、用户批评与设计偏离审查报告**：[STAGE79_V3_AUDIT_AND_CRITIQUE.md](docs/PD_HERE_Stage79/STAGE79_V3_AUDIT_AND_CRITIQUE.md)
- **Stage 79 v2 / v2.1 实验现状报告**：[STAGE79_V2_STATUS_REPORT.md](docs/PD_HERE_Stage79/STAGE79_V2_STATUS_REPORT.md)
- **Stage 79 代码入口**：[`scripts/pd_here_stage79_v3/`](scripts/pd_here_stage79_v3/) · [`scripts/pd_here_stage79_v2/`](scripts/pd_here_stage79_v2/) · [`train_stage79_v3.py`](scripts/train_stage79_v3.py) · [`eval_stage79_v3.py`](scripts/eval_stage79_v3.py) · [`gate79_v3.py`](scripts/gate79_v3.py)
- **Stage 79 全套结果、探针、评测卡与诊断归档**：[`outputs/reports/pd_here_stage79/`](outputs/reports/pd_here_stage79/)

---

## 早期工作：Stage 78（内容双线性联合观测入口）与 5K/16 轮结果

此前的单源地表编码器 **Stage 78**（`scripts/pd_here/`，`joint_observation_v2` / `Bilinear`，单平面物理数值表达 + 物理描述 v2 + 同支持拆分采样测度 + 原分辨率整景 CNN + 16×16 内容双线性外积 + 跨带自注意力 + Swin-Base 四级金字塔，部署编码器 87.3M 参数，源端关闭时间信息）。已完成 Gate 0 验收、5K 子集 16 轮等量对照（`s78_ep00` / `s78_5k16_u` / `s78_5k16_f`）、全量非盲评测卡（原始+标准化）、H1 物理单位跨观测审计及独立交叉审查，当前根据审查结论暂缓进入 80 轮。

- **完整做法、实现细节与最新实验结果**：[Stage 78 设计与结果报告](docs/PD_HERE_Stage78_Bilinear_Entry/DESIGN_AND_RESULTS.md)
- **核心代码入口**：[`scripts/pd_here/`](scripts/pd_here/) · [`scripts/train_pd_here.py`](scripts/train_pd_here.py) · [`scripts/verify_pd_here.py`](scripts/verify_pd_here.py) · [`scripts/eval_pd_here_h1.py`](scripts/eval_pd_here_h1.py) · [`scripts/eval_eo_scorecard.py`](scripts/eval_eo_scorecard.py)
- **实验结果、独立审查与权重 SHA256 归档**：[`outputs/reports/pd_here_stage78/`](outputs/reports/pd_here_stage78/)

---

真实地表的光谱响应随波长变化，卫星按各自的波段响应和空间足迹采样。项目希望用一个共享 Encoder，根据观测值和源仪器物理条件反推出部分地表共同特征与观测特有信息。路线是先以 A 空间遮盖和 B1 整波段遮盖学习同源空间、波段关系，再用跨卫星配对学习共同表达，并用目标仪器条件检验跨星预测。当前登记模型处于光学 A 阶段。正式基线以 `versions.json` 的 `current_baseline` 为准：逐波段描述器生成 8×8 Patch 投影，两轮跨波段与冻结 DINOv2 空间交互，Decoder 保留波段轴，像元头六组相加。[设计与代码入口](docs/DESIGN.md) · [版本登记](configs/pd_here_s60/versions.json)

当前 QA40 全量为 **30,000 TRAIN／811 VAL**，嵌套子集为 **3,500 TRAIN／408 VAL**。每个输入波段在原生网格的 QA 有效比例至少为 40%。子集默认从头训练 80 轮、seed17、A25%。[成员、遮盖与评价口径](docs/DATA.md)

首批六组 QA40 子集对照中，浅版 Swin-L 兼顾重建、独立足迹边缘与用时，完整版按最低验证 A MSE 晋级，全量任务由用户暂停于 0/300 轮。后来完成的随机可训练四尺度全图模型取得更低的子集最佳 A MSE（0.00028382），末轮回升到 0.00046437。16×16 单尺度另按共同隐藏像元与 8×8 基线配对评价。正式架构、当时的晋级决定、后续子集成绩可分别追溯。[首批六组选型](training-runs/pd_here/full300_qa40_vit_and_subset_winner_seed17/selection.json) · [后续两组比较及完整重建](docs/RESULTS.md#qa40-子集的两个后续对照) · [全量实验交接](docs/AGENT_ROLES.md#当前实验交接)

**A 与 B1 默认分两阶段训练。** 先完成 A25%，取 A 验证 MSE 最低轮的模型权重，再以新的 AdamW 联合训练 A 95%＋B1 5%。已有两阶段联合训练结果来自合并解码版本。保留波段轴基线的已训参考权重来自 A25%。[训练协议与架构登记](configs/pd_here_s60/versions.json) · [两种初始化对照](docs/RESULTS.md#a-95b1-5-的初始化对照)

## 基线演进轨迹

各阶段均有独立的模型身份。下表均为 A25%、seed17、50 轮。前四行使用 2,000 TRAIN／272 VAL，后两行是同一 QA40 子集上的直接对照（3,500 TRAIN／408 VAL）。

| 阶段 | 相对前一阶段的结构变化 | 代表数据 | 最佳轮 | 最佳验证 MSE | 记录 |
|---|---|---|---:|---:|---|
| 基线 | 各波段共享 64→64 Patch 投影，两轮跨波段与同波段空间交互。 | 原数据版 | 44 | 0.00149997 | 权重（本地 `training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17/token_A/best.pt`） · Viewer（本地 `training-runs/pd_here/viewer_archive/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17/run.json`） |
| 新基线 | 每个波段独立生成 Patch 投影矩阵，关系描述器生成融合权重。 | 原数据版 | 50 | 0.00115796 | 权重（本地 `training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_v4_descriptor_band192-hidden256/token_A/best.pt`） · Viewer（本地 `training-runs/pd_here/viewer_archive/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_v4_descriptor_band192-hidden256/run.json`） |
| 新基线-冻结空间头 | 同波段空间层换为官方 DINOv2 第 1、2 块并冻结，跨波段层继续训练。 | 补充物理信息版 | 32 | 0.00110468 | 权重（本地 `training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_v4_descriptor_band192-hidden256_frozen-dinov2_s2_spatial_v1/token_A/best.pt`） · Viewer（本地 `training-runs/pd_here/viewer_patch8_spectral_spatial_mae/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_v4_descriptor_band192-hidden256_frozen-dinov2_s2_spatial_v1/run.json`） |
| 新基线-冻结空间头-双头相加 | 保留冻结空间层，将像元头换成两个 384→64 线性头，逐像元相加。 | 补充物理信息版 | 50 | 0.00115311 | 权重（本地 `training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_v4_descriptor_band192-hidden256_frozen-dinov2_sum_heads_s2_spatial_v1/token_A/best.pt`） · Viewer（本地 `training-runs/pd_here/viewer_archive/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_v4_descriptor_band192-hidden256_frozen-dinov2_sum_heads_s2_spatial_v1/run.json`） |
| 冻结空间层－六组相加 | 合并波段后空间解码，像元头扩至 384 输出。 | 多卫星 QA40 | 46 | 0.00053848 | 权重（本地 `training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset3500_multisat_ep50_seed17_v4_descriptor_band192-hidden256_frozen-dinov2_sum6_s2_spatial_v1_qa40/token_A/best.pt`） |
| **保留波段轴（正式）** | 每个波段各自回填；Decoder 先沿空间、再沿波段计算。 | 多卫星 QA40 | 50 | 0.00039872 | 权重（本地 `training-runs/pd_here/band_axis_six_subset3500_ep50_seed17_qa40/token_A/best.pt`） · Viewer（本地 `training-runs/pd_here/viewer_patch8_spectral_spatial_mae/band_axis_six_subset3500_ep50_seed17_qa40/run.json`） |

## 当前 PD-HERE 基线

**新基线｜逐波段描述器－冻结空间基线块×2－保留波段轴解码（六组相加）－A25%**。每个波段用自身六项物理字段生成 Patch 投影；Encoder 两轮跨波段与冻结 DINOv2 同波段空间交互；Decoder 保留波段轴，逐波段输出 8×8 像元。架构身份以 `versions.json` 的 `current_baseline` 为准。[前向与形状](docs/DESIGN.md) · [同预算结果](docs/RESULTS.md)

```powershell
python scripts/run_pd_here_with_contract.py scripts/train_pd_here_token_mae.py 2 auto --multisat --s2-spatial --v4-descriptor --gain-mode band192-hidden256 --descriptor-trial frozen-dinov2 --sum-six --native-qa40 --band-axis
```

**多卫星新实验使用多卫星补充物理信息版**（`multisat_s2_spatial_v1`）。此前 2,000 景及 10,099 景实验使用 `s2_spatial_v1`。在同版内比较模型，复现历史与元数据消融时明确使用原版。两版各完成 300 轮，补充版末轮总体 MSE 低 19.7%，原版最佳权重的独立足迹边界梯度相关更高。[两版全量对照](docs/RESULTS.md#原数据版与补充物理信息版的全量-a-对照)

原数据版全量 A 重训沿用 10,099 TRAIN／273 VAL、seed17 和 300 轮。复现命令为 `python scripts/run_pd_here_with_contract.py scripts/train_pd_here_token_mae.py 2 auto --full300 --v4-descriptor --gain-mode band192-hidden256`。运行目录（本地 `training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_full300_seed17_v4_descriptor_band192-hidden256`） · Viewer 数据集登记（本地 `configs/pd_here_s60/viewer_datasets.json`）

[结论与设计决策](docs/RESULTS.md#结论与设计决策) 按设计问题汇总比较条件、实测结果、解释和后续用法。标准 ViT-S/8 是全量重建对照。

复现补充元数据版的执行测速和 A＋B1 子集对照时，在项目目录使用项目 Python 运行下列入口。第一条生成同卡候选测速；第二条按完整训练与验证清单重放旧、新配置，各两遍，优化器零更新。后两条训练联合组并复评。

```powershell
python scripts/run_pd_here_with_contract.py scripts/benchmark_pd_here_enriched_full.py auto
python scripts/run_pd_here_with_contract.py scripts/benchmark_pd_here_enriched_full.py auto --epoch-comparison
python scripts/run_pd_here_with_contract.py scripts/train_pd_here_b1_transfer.py band192 auto --joint
python scripts/run_pd_here_with_contract.py scripts/report_pd_here_joint_transfer.py auto
```

**前代合并解码基线**逐波段生成 Patch 权重，由关系描述器生成融合权重。 六项物理属性各编码为 32 维。每个波段独立使用 192→256→GELU→4096 生成 64×64 矩阵，并用 192→64 生成偏置，供本波段所有 Patch 共用。编码后，在同一位置用关系描述器生成的 384 维系数沿波段轴融合。[版本登记](configs/pd_here_s60/versions.json) · [Patch 权重的生成方式与选型](docs/DESIGN.md#1922564096-分别来自哪里) · [实测结果](docs/RESULTS.md)

| 架构 | Patch 投影 | 已有训练 |
|---|---|---|
| 新基线-冻结空间头 | 独立波段描述器，冻结两处同波段空间块 | 补充版子集 50 轮，最佳 0.00110468 |
| 前代可训练空间层基线 `band192-hidden256` | 独立波段、256 维隐藏层、逐波段偏置 | 原数据子集 50 轮，最佳 0.00115796；原数据全量 300 轮，最佳 0.00043950；补充元数据全量 300 轮，最佳 0.00043340 |
| 上一版 `direct` | 整景关系描述码生成矩阵、共享偏置 | 子集 50 轮、全量 300 轮 |
| 早期共享投影 | 各波段共用同一矩阵和偏置 | 子集 50 轮、全量 300 轮 |

前代可训练空间层在补充物理信息版的 50 轮复现在以下历史子集命令末尾加 `--s2-spatial`，启动器会独立登记新运行。原数据子集复现用 `scripts/run_pd_here_with_contract.py scripts/train_pd_here_token_mae.py 2 auto --v4-descriptor --gain-mode band192-hidden256`。与前代模型同掩码复评用 `scripts/report_pd_here_token_contrast.py band192-hidden256 cuda:1`。多卫星固定预测图用 `scripts/render_pd_here_satellite_predictions.py cuda:1`；每个验证传感器与产品组合各留一景。子集卫星图 1（本地 `training-runs/pd_here/patch8_tokenMAE25_band192_comparison_seed17/satellites_1.png`） · 图 2（本地 `training-runs/pd_here/patch8_tokenMAE25_band192_comparison_seed17/satellites_2.png`） · [数据覆盖](docs/DATA.md)

前代可训练空间层基线已完成补充物理信息版全量 A25% 训练（10,099 TRAIN／273 VAL、seed17、300 轮）。第 110 轮最佳验证 MSE 为 0.00043340，末轮为 0.00077120。逐轮记录（本地 `training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_full300_seed17_v4_descriptor_band192-hidden256_s2_spatial_v1/token_A/history.json`） · 同卡预检与测速（本地 `training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_full300_seed17_v4_descriptor_band192-hidden256_s2_spatial_v1/token_A/preflight.json`）

组合和配权子集的训练及同景复评入口如下。原版 2×2 组合沿用原三项对照；在补充版复现时，为频率训练与组合复评命令加 `--s2-spatial`，四组使用同一目录。配权入口直接读取补充版全量 A 最佳权重。

```powershell
python scripts/run_pd_here_with_contract.py scripts/train_pd_here_frequency_pair.py auto --frozen-scale-single
python scripts/run_pd_here_with_contract.py scripts/report_pd_here_combined_trials.py auto
python scripts/run_pd_here_with_contract.py scripts/train_pd_here_b1_transfer.py band192 auto --gradient-ratio
python scripts/run_pd_here_with_contract.py scripts/report_pd_here_combined_trials.py auto --weighted
```

**已确认的子集训练改进**是在正式架构上增加块内邻接差值监督。[同预算结果](docs/RESULTS.md#冻结空间头与隐藏块内邻接差值监督)

隐藏块接缝实验已完成，接缝 MSE 下降 53.9%，独立足迹梯度相关下降 0.00597，保留块内差值配方。[配对结果](docs/RESULTS.md#相邻隐藏块接缝监督的增量对照)

接缝实验用 `--seam-supervision` 同时启用块内和接缝两项，配对复评用 `scripts/run_pd_here_with_contract.py scripts/report_pd_here_combined_trials.py auto --s2-spatial --patch-seams`。

第二次跨波段后提前合并的子集对照沿用下方块内差值配方，把 `--descriptor-trial frozen-dinov2` 改为 `--descriptor-trial frozen-dinov2-merge-before-space2`。配对复评使用 `scripts/run_pd_here_with_contract.py scripts/report_pd_here_combined_trials.py auto --s2-spatial --merge-before-space2`。[合并位置对照](docs/RESULTS.md#第二个冻结空间块前合并的子集对照)

补充版冻结空间头的块内邻接差值监督，在正式子集训练命令后追加 `--edge-supervision`；配对复评用 `scripts/run_pd_here_with_contract.py scripts/report_pd_here_combined_trials.py auto --s2-spatial --patch-edges`。[目标与对照结果](docs/RESULTS.md#冻结空间头与隐藏块内邻接差值监督)

补充版两轴共用冻结块的子集复现命令为 `scripts/run_pd_here_with_contract.py scripts/train_pd_here_token_mae.py 2 auto --v4-descriptor --gain-mode band192-hidden256 --descriptor-trial frozen-dinov2-both-axes --s2-spatial`。[结构与对照结果](docs/RESULTS.md#跨波段也使用同轮冻结空间块)

补充版“空间层冻结 × 双像元头”四组共用单头基线命令和 `--s2-spatial`，两个实验因子分别用 `--descriptor-trial frozen-dinov2` 和 `--sum-heads` 启用。训练完成后用 `scripts/run_pd_here_with_contract.py scripts/report_pd_here_combined_trials.py auto --s2-spatial --sum-heads` 复评。[设计与判据](docs/RESULTS.md#冻结空间层与两个线性像元头相加)

前代可训练空间层 Viewer 日志（本地 `training-runs/pd_here/viewer_archive/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_v4_descriptor_band192-hidden256`） 与 前代 Viewer 日志（本地 `training-runs/pd_here/viewer_archive/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_v4_descriptor_direct`） 按各自运行 ID 登记。打开当前 Viewer：

```powershell
& "$env:LOCALAPPDATA/Programs/TrainingViewerNext/TrainingViewer.exe" --data-dir (Resolve-Path 'training-runs/pd_here/viewer_state/patch8_spectral_spatial_mae').Path
```

训练和续训统一由 `scripts/run_pd_here_with_contract.py` 按实时负载自动选卡。例如从项目根目录用项目 Python 执行 `scripts/run_pd_here_with_contract.py scripts/train_pd_here_standard_vit_subset.py auto`。选卡记录、数值隔离及实批吞吐保存在对应的运行目录，模型发布的每轮指标与原始 history 核对。[启动规则](docs/AGENT_ROLES.md#pd-here-训练工作流)

Viewer 按数据集和训练预算展示当前参照及最佳验证 MSE 低于参照的已完成 A 实验。子集参照为登记的冻结空间层单头基线，原数据全量参照为标准 ViT-S/8。补充版全量的唯一完成记录、正在训练的全量模型及 B1／联合任务对照单列。历史基线演进完整保存在版本登记和归档中。完整消融、未采用的组合和探索性配方移入历史 Viewer 日志（本地 `training-runs/pd_here/viewer_archive`），可作为单独目录打开。活动与归档记录分别列在 `versions.json` 的 `viewer_runs` 和 `archived_viewer_runs`。当前与待测实验按同一运行标识映射到 Viewer 日志、权重和实时状态。已结束的运行可用 `scripts/sync_pd_here_run_catalog.py` 同步显示名。[统一登记](configs/pd_here_s60/versions.json) · [子集筛选与全量晋级](docs/RESULTS.md#子集筛选与全量晋级)

多卫星子集的六组／十二组相加读出已完成配对评价。十二组的末轮和 FLAIR-HUB S2 重建有收益，当前全量训练采用六组。[读出对照与重建图](docs/RESULTS.md#冻结空间层像元头六组与十二组相加)

六组模型的后续实验记录了[逐层边缘定位](docs/RESULTS.md#六组模型冻结读出的逐层边缘定位)、[原生尺度监督对照](docs/RESULTS.md#六组读出的原生尺度监督)和[B06 留出检验](docs/RESULTS.md#六组读出的波段留出检验)。冻结权重的后续诊断分别检验[源描述器的两条路径](docs/RESULTS.md#留出波段的源描述器分路对照)与[早层可见邻块的行列信息](docs/RESULTS.md#从早层可见-token-接续隐藏块边缘)。[描述器降采样与两级读出](docs/RESULTS.md#描述器降采样与两级拼接融合)在同一多卫星子集上与六组像元模型配对。

## 历史实验与横向对照

多卫星 30,000 TRAIN／811 VAL 的标准 ViT-S/8 全量对照已排队，A25%、seed17、300 轮。沿用六组全量的成员、QA 和固定遮盖；当前全量任务结束后自动选卡、测速、训练，完成后在全部验证景上配对复评。队列状态（本地 `training-runs/pd_here/patch8_tokenMAE25_standard_vits12_allbands_full30000_multisat_ep300_seed17/queue_state.json`） · 训练入口（本地 `scripts/train_pd_here_standard_vit_multisat.py`）

标准 ViT-S/8 全量对照将同一空间块的全部波段联合编码为一个 Token，使用 12 层共享空间 Encoder。预算为 10,099 TRAIN／273 VAL、seed17、300 轮。正式结果使用独立重训版本（第 298 轮最佳）。逐景配对统计可通过项目内 `scripts/report_pd_here_standard_vit.py --paired-only` 从评分档案复算。结构与形状（本地 `src/pd_here_s60/standard_vit_mae.py`） · 逐轮曲线数据（本地 `training-runs/pd_here/patch8_tokenMAE25_standard_vits12_allbands_full300_seed17_restart01/token_A/history.json`） · Viewer 日志（本地 `training-runs/pd_here/viewer_patch8_spectral_spatial_mae/patch8_tokenMAE25_standard_vits12_allbands_full300_seed17_restart01`）

标准 ViT-S/8 子集对照使用相同的 28,397,184 个参数和 seed17 初始权重，在原数据版 2,000 TRAIN／272 VAL 上训练 50 轮。训练前同卡测速，结束后用最佳权重与逐波段描述器基线做独立／共享足迹配对复评。训练入口（本地 `scripts/train_pd_here_standard_vit_subset.py`） · 队列状态（本地 `training-runs/pd_here/patch8_tokenMAE25_standard_vits12_allbands_subset50_seed17/queue_state.json`）

**六种 MAE 架构的中文实验索引（本地 `training-runs/pd_here/input224_value_only_six_seed17/实验索引.md`）**　按波段入口、注意力顺序和解码方式找模型。同一行并列显示编码入口“像元值＋可见图（2通道）”和“像元值（1通道）”的进度、日志、权重与固定图，上轮全量训练另列。

历史双通道六组子集实验的前两名已各完成 100 轮全量训练。卷积入口、同波段空间预读后光谱更新、合并读出的模型在第 81 轮取得最低 A／B1 验证均值 0.00115729。全量总表（本地 `training-runs/pd_here/input224_six_model_comparison_seed17/full_summary.csv`） · 最佳权重（本地 `training-runs/pd_here/input224_pixel8_preread_spectral_mae_decoder_full100_seed17/paired/best.pt`） · [同地点预测与块效应](outputs/documentation/pd_here_historical_results.md#六组晋级模型的全量-100-轮)

224 ViT 与 MAE Decoder 已完成六组 2,000 景、50 轮的结构对照。同轮 A／B1 验证均值最低的两组依次为卷积入口、关闭跨波段注意力、合并读出，以及卷积入口、空间预读后光谱更新、合并读出。六组总表（本地 `training-runs/pd_here/input224_six_model_comparison_seed17/subset_summary.csv`） · A 固定预测（本地 `training-runs/pd_here/input224_six_model_comparison_seed17/epoch50_A_completed.png`） · B1 固定预测（本地 `training-runs/pd_here/input224_six_model_comparison_seed17/epoch50_B1_completed.png`）

自研 224 ViT 与 MAE 式 Decoder 的三个 A/B1 配置均已完成 2,000 景、50 轮训练。末轮三组预测（本地 `training-runs/pd_here/input224_pixel8_independent_mae_decoder50_seed17/paired/last_epoch_050/fixed_B1_three_models.png`） · [损失、速度及块效应](outputs/documentation/pd_here_historical_results.md#自研-224-vit-与-mae-式-decoder三组-50-轮)

四共同波段 Swin-T 与连续空间读出已完成 2,000 景 A/B1 子集实验。冻结旧模型的连续读出对照、原生边缘和块效应检验见[实验结果](docs/RESULTS.md)与同场景预测图（本地 `training-runs/pd_here/swin_t_common4_continuous_seed17/paired/comparison/fixed_B1_centered.png`）。

224×224 输入的物理分块与固定 8×8 像素分块均已完成 2,000 景 A/B1 子集 20 轮。两组共用 1,321 个重切训练窗。训练和验证轨迹、原生结构指标及固定预测见[两组实验结果](docs/RESULTS.md)与对照曲线（本地 `training-runs/pd_here/input224_comparison_seed17/learning_curves.png`）。

`GSD12JointViT` 已完成 DINOv2 与随机初始化两组 A/B1 子集 20 轮。随机组第 19 轮联合最佳，A/B1 验证 MSE 为 0.012975／0.011851。两种初始化均存在明显的重复块纹理。[实验对照](outputs/documentation/pd_here_historical_results.md#gsd12jointvit-全局-vit-随机初始化对照) · 随机组运行目录（本地 `training-runs/pd_here/gsd12_joint_vits_random_seed17/paired`） · DINOv2 运行目录（本地 `training-runs/pd_here/gsd12_joint_vits_dinov2_seed17/paired_gpu0`）

| 要找什么 | 入口 |
| --- | --- |
| 模型结构、已知取舍、下一步诊断 | [DESIGN](docs/DESIGN.md) |
| 数据来源、冻结成员、QA 和评价支持 | [DATA](docs/DATA.md) |
| 实验条件、指标、曲线、预测和权重 | [RESULTS](docs/RESULTS.md) |
| 实现、加速、子集训练和交接流程 | [AGENT_ROLES](docs/AGENT_ROLES.md) |

## 目录与运行

| 路径 | 用途 |
| --- | --- |
| `src/pd_here_s60`、`scripts`、`tests/pd_here_s60` | 整景模型、训练和评价入口、回归测试 |
| `configs/pd_here_s60`、`weights/pd_here_s60` | 架构版本与历史权重索引。[版本清单](configs/pd_here_s60/versions.json) |
| `training-runs/pd_here` | 每个新实验的配置、权重、日志与评价。历史 Viewer 使用 集中日志根目录（本地 `training-runs/pd_here/viewer`） |
| `data`、`outputs/pd_here_s60`、`outputs/encoder_v4` | 原始和处理数据、冻结发布、工程预检及历史运行 |
| `outputs/documentation` | 历史文档及规格，按需追溯。本次归档索引（本地 `outputs/documentation/pd_here_handoff_archive/manifest.json`） |

从本目录使用 Python 3.12 环境。以下入口可查看参数和运行回归。历史光学发布仍通过 `scripts/run_pd_here.py` 读取，数据身份见 [DATA](docs/DATA.md#全量光学发布与外部资源)。

```powershell
$python = '../landslide-seg/.venv-use-independent/Scripts/python.exe'
$entry = "import ssl,runpy,sys; sys.path.extend(('src','scripts')); sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')"
& $python -c $entry scripts/train_pd_here_query_structure.py --help
& $python -c $entry scripts/evaluate_pd_here_query_gsd6.py --help
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
& $python -c "import ssl,sys; sys.path.extend(('src','scripts')); import pytest; raise SystemExit(pytest.main(['-o','addopts=','-q','tests/pd_here_s60']))"
```

## 当前基线与历史模型复现

早期共享投影的训练入口为 `scripts/train_pd_here_token_mae.py 2 cuda:0`，参数 2 选择两次光谱空间交替。该入口读取已登记的种子、成员和窗口，在正式运行目录已完成时直接返回。[基线运行身份](reports/pd_here_s60/token_mae25/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17/token_A/identity.json)

空间优先的 50 轮子集对照使用 `scripts/run_pd_here_with_contract.py scripts/train_pd_here_token_mae.py 2 auto --spatial-first`。训练完成后运行 `scripts/report_pd_here_token_mae.py --spatial-first --device cuda:1`，复评两种顺序的最佳及末轮权重。运行身份（本地 `training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_spatial_first/token_A/identity.json`） · Viewer 日志（本地 `training-runs/pd_here/viewer_archive/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_spatial_first`）

V4 关系描述器对照使用 `scripts/run_pd_here_with_contract.py scripts/train_pd_here_token_mae.py 2 auto --v4-descriptor`，加上 `--preflight-only` 可仅执行隔离检查和同卡前反向测速。已完成训练的两组权重可用 `scripts/report_pd_here_token_mae.py --v4-descriptor --device cuda:1` 配对评价。[结构](outputs/documentation/pd_here_historical_results.md#v4-描述器的乘性增益) · 独立运行目录（本地 `training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_v4_descriptor/token_A`）

早期共享投影派生的三组单项实验使用 `scripts/run_pd_here_with_contract.py scripts/train_pd_here_token_mae.py 2 auto --contrast <选项>`。选项 `patch-direct` 仅由 V4 描述器直接生成 Patch 权重，`heads8` 将两次跨波段交互设为 8 头，`patch16` 使用 16×16 像元块。运行 `scripts/report_pd_here_token_contrast.py <选项> cuda:1` 输出同景同遮盖的逐景指标和固定图。16×16 的对照将基线的 8×8 子块按四块成组遮盖。[实验结构与配对口径](outputs/documentation/pd_here_historical_results.md#仅生成-patch-权重跨波段-8-头与-1616-patch)

8 头全链路拓宽候选使用 `scripts/run_pd_here_with_contract.py scripts/train_pd_here_token_mae.py 2 auto --contrast heads8-wide`。Patch 输入为 64→128，空间与融合宽度为 512，像元头为 512→64。使用 `scripts/report_pd_here_token_contrast.py heads8-wide cuda:1` 与早期共享投影在同一验证遮盖上复评。运行目录（本地 `training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_heads8-wide/token_A`）

16×16 的等宽投影对照使用 `--contrast patch16-width256`，Patch Embed 为 256→256，第一次跨波段块之后接 256→384。配对复评命令为 `scripts/report_pd_here_token_contrast.py patch16-width256 cuda:1`。运行目录（本地 `training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_patch16-width256/token_A`）

### 历史复现

224×224、8×8 Patch 的自研模型可通过 `--global-init random --whole-patch --input224 pixel8 --recut-manifest outputs/pd_here_s60/input224_recut_seed17/dataset.json --mae-decoder` 训练 MAE 式 Decoder。恢复原光谱交互使用上述配置，关闭跨波段交互加 `--independent-bands`，光谱更新前读取同波段空间位置则加 `--spatial-preread`。训练入口另接 `--epochs 50 --out <新运行目录> --viewer <新日志目录>`。使用 `evaluate_pd_here_scene_adaptive.py --run <运行目录> --checkpoint last` 可重建末轮原生预测，结果进入对应运行的 `last_epoch_050`。

新建整块 ViT 子集运行时，`scripts/train_pd_here_scene_adaptive.py --whole-patch --global-init random|dinov2` 使用 `GSD12JointViT`，输出目录和日志目录分别由 `--out`、`--viewer` 指定。训练入口先做执行预检。复评入口 `scripts/evaluate_pd_here_scene_adaptive.py --run <运行目录>` 按保存的模型身份加载权重。[结构与任务](docs/DESIGN.md)

从上节加载 `$python` 和 `$entry`。核验入口支持新输出目录。已完成的运行路径、最佳权重和固定图见 [RESULTS](outputs/documentation/pd_here_historical_results.md#历史足迹模型的-20-轮子集实验)。

```powershell
& $python -u -c $entry scripts/check_pd_here_footprint_spectral.py --out outputs/pd_here_s60/footprint_smoke_new --device cuda:1
& $python -u -c $entry scripts/benchmark_pd_here_footprint_spectral.py --out outputs/pd_here_s60/footprint_preflight_new --device cuda:1
```

历史 A/B1 预算复现命令如下。确认有训练授权后使用新运行目录。已有运行的恢复沿用原路径和参数，并加 `--resume`。无遮盖 AE 用 `--run ae --task AE --footprint-pixel-chunk 262144 --packed-max-patches 256` 替换 A/B1 任务和预检参数，另设日志目录。复评用 `scripts/evaluate_pd_here_query_gsd6.py --run <实验子目录> --task A|B1|AE --checkpoint best --device cuda:1`，A、B1 分别运行。

```powershell
& $python -u -c $entry scripts/train_pd_here_query_structure.py --out training-runs/pd_here/footprint_paired_reproduction --reference outputs/pd_here_s60/query_gsd6_v1_seed17 --run paired --task paired --loss mse_grad --gradient-weight 1 --ratio .25 --patch-policy fixed120 --footprint-spectral-update --footprint-execution-preflight outputs/pd_here_s60/footprint_spectral_execution_seed17/execution_preflight.json --epochs 20 --batch 32 --device cuda:1 --viewer training-runs/pd_here/viewer/footprint-paired-reproduction
```

原数据版与补充物理信息版的全量 A 对照可在 Viewer 同时选择前代可训练空间层的两条全量运行，用训练或验证像元 MSE 对齐轮数。同轮曲线（本地 `training-runs/pd_here/band192_full_A_physics_pair_seed17/matched_epochs.png`） · [描述器缺失表示与频率监督结论](docs/RESULTS.md)


多卫星子集 100 轮多尺度对照（3,500 TRAIN／408 VAL，单尺度、两级、三级）的运行状态与实测用时见五组队列（本地 `training-runs/pd_here/scale_comparison_subset3500_ep100_seed17/queue.json`）。

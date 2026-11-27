# PD-HERE 历史实验结果

文中基线名称和结论按各实验登记时的身份保留。

## 历史基线的子集结果

正式采用 V4 两处直接生成，9,406,880 参数。2,000 TRAIN／272 VAL、50 轮，最佳第 39 轮验证 MSE 0.00118882，末轮 0.00119966。[参考权重](../../training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_v4_descriptor_direct/token_A/best.pt) · [基线登记](../../configs/pd_here_s60/versions.json)

以下历史对照表中的“正式基线”指当时的共享投影模型。其结构为**可学习位置表｜跨波段→同波段空间，交替两次｜合并解码｜A25% 整 Token MAE**，9,043,328 个参数。仅 A 任务，2,000 TRAIN／272 VAL，seed17，50 轮。最佳第 44 轮验证 MSE 为 0.00149997，第 50 轮为 0.00185266。[最佳权重](../../training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17/token_A/best.pt) · [末轮权重](../../training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17/token_A/last.pt)

历史一次跨波段、地理遮盖的 A/B1 配对参考有 7,268,864 个参数，第 48 轮联合最佳 A／B1 验证 MSE 为 0.00291310／0.00314581。[历史运行](../../training-runs/pd_here/patch8_position_subset50_seed17/paired)

### 8 头全链路拓宽

同一批 2,000 TRAIN／272 VAL 父景，seed17、A25% 整 Token、50 轮、3,150 次更新。8×8 Patch 投影 64→128，第一次跨波段后 128→512，逐通道合并、两层 Decoder 和像元头输入均为 512 维。普通 32 景批前反向用时 0.234 秒（137 景/秒，峰值 7.90 GiB），训练加验证 12.37 分钟。表中 MSE 来自训练器，独立足迹梯度相关与边缘峰位命中率来自各组最佳权重的同掩码复评。[实景隔离和测速](../../training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_heads8-wide/token_A/preflight.json) · [最佳权重](../../training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_heads8-wide/token_A/best.pt) · [三组曲线](../../training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_heads8-wide/token_A/comparison/three_way_curves.png)

| 模型 | 参数量 | 最佳轮 | 最佳验证 MSE | 第 50 轮验证 MSE | 末 10 轮验证均值 | 独立足迹梯度相关 | 正确行列峰值命中率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 正式基线 | 9,043,328 | 44 | 0.00149997 | 0.00185266 | 0.00177776 | 0.00212 | 22.54% |
| 固定宽度 8 头 | 9,043,328 | 46 | 0.00161230 | 0.00196409 | 0.00183823 | 0.00241 | 19.31% |
| 全链路拓宽 8 头 | 16,191,424 | 47 | 0.00148018 | 0.00157033 | 0.00164950 | 0.00485 | 20.53% |

拓宽组的最佳验证 MSE 比两项对照分别低 1.32% 和 8.19%。按来源分层、在同一父景上配对重采样 3,000 次，拓宽组相对正式基线的复评 MSE 差为 −0.0000196，95% 区间 [−0.0001139, +0.0000872]。第 50 轮训练 MSE 为 0.00129576。最佳权重在 6,431,035 个独立足迹像元上的块内中心化 MSE 从基线 0.00020415 降到 0.00020105，在 22,412,207 个共享足迹像元上从 0.00018572 降到 0.00018115。共享足迹梯度相关从 0.00003 升到 0.00296。372 处自然边缘的面向侧／背面响应从 1.001 到 0.991，峰位命中率低于正式基线。该单种子结果支持较低的整体误差，仍缺少边缘能接到正确行列的证据。此次同步拓宽 Encoder、Decoder 和投影，各层贡献无法拆开。[三组指标](../../training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_heads8-wide/token_A/comparison/three_way_best.csv) · [逐景配对区间](../../training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_heads8-wide/token_A/comparison/paired_differences.csv) · [Core 固定图](../../training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_heads8-wide/token_A/comparison/core_best.png) · [扩展来源固定图](../../training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_heads8-wide/token_A/comparison/extensions_best.png)

### 16×16 Patch 的 256→256 投影

新组每波段用 256 个像元生成 256 维 Token，第一次跨波段块为 256 维、4 头，再升至 384 维。维持正式基线的注意力顺序、合并和 Decoder，输出头为 384→256。2,000 TRAIN／272 VAL、seed17、A25%、50 轮、3,150 次更新。新组 9,996,416 个参数，训练加验证 6.77 分钟。第 49 轮训练器记录最佳验证 MSE 0.00181492，第 50 轮验证 0.00184466、训练 0.00167292。[权重](../../training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_patch16-width256/token_A/best.pt) · [曲线](../../training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_patch16-width256/token_A/comparison/curves.png) · [实景隔离与形状](../../training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_patch16-width256/token_A/preflight.json)

表内按各组原生验证协议选定最佳轮，再统一在 16×16 登记掩码上逐景评分。8×8 基线同时遮盖每个目标大块的四个子块。两个 16×16 组的验证掩码逐景一致。

| 模型 | 最佳轮 | 同遮盖最佳权重 MSE | 同遮盖末轮 MSE | 最佳权重独立足迹梯度相关 | 最佳权重独立足迹中心化 MSE |
|---|---:|---:|---:|---:|---:|
| 正式基线，8×8，64→64 | 44 | 0.00156031 | 0.00187676 | 0.006145 | 0.00038565 |
| 16×16，256→64 | 50 | 0.00164783 | 0.00164783 | −0.000267 | 0.00039292 |
| 16×16，256→256 | 49 | 0.00181503 | 0.00184406 | −0.000006 | 0.00039182 |

最佳点，新组相对正式基线的配对误差增幅为 16.33%，差值 +0.00025472（按来源对父景重采样的 95% 区间 [+0.00006164,+0.00050010]）。相对上一版 16×16 的增幅为 10.15%，差值 +0.00016720（区间 [+0.00004623,+0.00030306]）。末轮新组比正式基线低 1.74%，差值区间跨零。9,608,627 个独立足迹像元上的梯度相关仍接近零。本次单 seed、50 轮结果保留正式基线。[逐景分层](../../training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_patch16-width256/token_A/comparison/regions.csv) · [两项配对差](../../training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_patch16-width256/token_A/comparison/paired_differences.csv) · [最佳点 S2／L8／L9 同景图](../../training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_patch16-width256/token_A/comparison/core_best.png)

### 仅生成 Patch 权重、跨波段 8 头与 16×16 Patch

三组独立派生自登记的正式基线。每组 2,000 TRAIN／272 VAL、seed17、A25%、50 轮和 3,150 次更新。仅生成 Patch 权重组保留正式基线的位置编码、波段条件及合并方式。共享层按相同种子和初始权重复用，16×16 的不同尺寸输入／输出头重新初始化。下表取训练器的各组原生验证掩码。

| 对照 | 参数 | 最佳轮 | 最佳验证 MSE | 第 50 轮验证 MSE | 训练与验证分钟 |
|---|---:|---:|---:|---:|---:|
| 正式基线 | 9,043,328 | 44 | 0.00149997 | 0.00185266 | 15.09 |
| 仅 V4 生成 Patch 权重 | 9,388,064 | 46 | 0.00161967 | 0.00183196 | 13.72 |
| 两次跨波段各 8 头 | 9,043,328 | 46 | 0.00161230 | 0.00196409 | 10.11 |
| 16×16 Patch | 9,091,904 | 50 | 0.00164884 | 0.00164884 | 6.28 |

仅生成 Patch 权重及 8 头组在 643 万个独立足迹像元上的梯度相关分别为 0.00224 和 0.00241，基线 0.00212。372 处原有自然边缘上，正确行列峰值命中率为 20.27%、19.31%，基线 22.54%。两组共同验证掩码上的整体 MSE 均高于基线。此前两处均直接生成的候选最佳验证 MSE 为 0.00118882；初始合并函数也有差异。

16×16 在同一大块遮盖、同一损失分母上的最佳权重逐景复评为 0.00164783，8×8 正式基线为 0.00156031（+5.61%，按来源分层的配对父景重采样差值 95% 区间 [−0.00003251, +0.00023447]）。独立足迹的梯度相关为 −0.00027 对 0.00615，块内中心化 MSE 为 0.00039292 对 0.00038565。该组只比较相同像元支持上的边缘指标；原 8×8 四方向干预使用特定块内行列。正式基线继续以原登记为准，两处直接生成继续保留候选身份。

[逐组汇总](../../training-runs/pd_here/patch8_tokenMAE25_token_contrasts_seed17/summary.csv) · [训练与验证曲线](../../training-runs/pd_here/patch8_tokenMAE25_token_contrasts_seed17/curves.png) · [仅生成 Patch 权重固定图](../../training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_patch-direct/token_A/comparison/core_best.png) · [8 头固定图](../../training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_heads8/token_A/comparison/core_best.png) · [16×16 同遮盖固定图](../../training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_patch16/token_A/comparison/core_best.png)

### 三种线性权重生成方式

同一 2,000 TRAIN／272 VAL、seed17、A25% 整 Token，三组各 50 轮、3,150 次更新。表内验证 MSE 为训练器记录，梯度相关取两端均无共享原生足迹的邻接像元，先按波段再按父景等权。直接生成组移除原合并层，初始 384 个合并系数对全部波段相同；加性修正和物理字段线性增益组起步时复现正式基线。

| 结构 | 参数 | 最佳轮 | 最佳验证 MSE | 第 50 轮验证 MSE | 独立足迹梯度相关 | 训练加验证（分钟） |
|---|---:|---:|---:|---:|---:|---:|
| 正式基线 | 9,043,328 | 44 | 0.00149997 | 0.00185266 | 0.002120 | 15.09 |
| V4 乘性增益 | 9,417,120 | 44 | 0.00144358 | 0.00170836 | 0.001196 | 13.94 |
| V4 加性修正 | 9,417,120 | 46 | 0.00159326 | 0.00182531 | 0.002078 | 13.71 |
| V4 直接生成 | 9,406,880 | 39 | 0.00118882 | 0.00119966 | 0.016306 | 13.97 |
| 物理字段线性增益 | 9,356,928 | 48 | 0.00173025 | 0.00189102 | 0.002557 | 10.00 |

直接生成组最佳验证 MSE 较正式基线低 20.7%，较 V4 乘性增益低 17.6%。按父景配对的复评 MSE 相对 V4 乘性增益差值为 −0.000253，按来源重采样的 95% 区间为 [−0.000469, −0.000061]。6,431,035 个独立足迹像元上的块内中心化 MSE 从正式基线 0.00020415 变为 0.00020376；梯度相关为 0.01631。372 处边缘的指定行列峰值命中率为 19.80%，均匀猜测参照为 20.93%。整体误差改善，正确行列的方向定位仍弱。此次为单 seed 子集结果，直接生成组作为候选保留。[五组曲线](../../training-runs/pd_here/patch8_tokenMAE25_linear_gain_summary_seed17/curves.png) · [汇总](../../training-runs/pd_here/patch8_tokenMAE25_linear_gain_summary_seed17/summary.csv) · [直接生成配对差](../../training-runs/pd_here/patch8_tokenMAE25_gain_comparison_seed17_direct/paired.csv) · [三卫星固定图](../../training-runs/pd_here/patch8_tokenMAE25_gain_comparison_seed17_direct/core_best.png)

固定 S2 父景和直接生成组第 39 轮权重，依次将红波段自身中心波长、SRF、GSD 标为缺失，红波段 Patch 矩阵相对范数分别变化 0.634%、1.185%、1.546%，合并系数变化 0.344%、0.647%、0.946%。保持红波段全部元数据，仅从描述器输入移除近红外 B08，两项分别变化 0.0081%、0.0041%。这项干预只测单景权重生成的敏感性。[单景干预记录](../../training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_v4_descriptor_direct/token_A/red_weight_sensitivity.json)

### V4 描述器的乘性增益

正式基线及 V4 乘性增益组使用相同子集、A25% 遮盖、共享初始参数和 seed17，各训练 50 轮、3,150 次更新。V4 组 9,417,120 个参数，训练加验证 13.94 分钟。两组最佳均在第 44 轮，验证 MSE 从 0.00149997 降至 0.00144358（−3.76%），末轮从 0.00185266 降至 0.00170836。固定最佳权重后，按来源对父景配对重采样，逐景 MSE 差值的 95% 区间为 [−0.00014672, +0.00004866]。前 10 轮之后的验证逐轮变化量相关为 0.683。[总表](../../training-runs/pd_here/patch8_tokenMAE25_v4_descriptor_comparison_seed17/results.csv) · [曲线](../../training-runs/pd_here/patch8_tokenMAE25_v4_descriptor_comparison_seed17/curves.png) · [最佳轮同景固定图](../../training-runs/pd_here/patch8_tokenMAE25_v4_descriptor_comparison_seed17/core_best.png)

独立足迹 6,431,035 个目标像元的梯度相关从 0.002120 降至 0.001196，块内中心化 MSE 从 0.00020415 变为 0.00020430。共享足迹的梯度相关从 0.000031 升至 0.000170，中心化 MSE 从 0.00018572 升至 0.00018836。372 处 Core 红波段自然边缘的面向侧／背面响应比从 1.001 升至 1.015，指定行列命中率从 22.54% 降至 21.89%。此单 seed 结果继续保留正式基线。[分层结果](../../training-runs/pd_here/patch8_tokenMAE25_v4_descriptor_comparison_seed17/regions_summary.csv) · [边缘定位](../../training-runs/pd_here/patch8_tokenMAE25_v4_descriptor_comparison_seed17/edge_summary_best.csv)

冻结 V4 第 44 轮，272 景逐景复评 MSE 为 0.00144203，仅关闭 Patch 增益为 0.01031428，仅关闭合并增益为 0.00194079，同时关闭为 0.00903031。六字段全缺的 173 景上，仅关闭 Patch 增益使 MSE 从 0.00154871 升至 0.00712501，仅关闭合并增益为 0.00154844。全缺波段的 Patch 和合并增益 RMS 中位数分别为 20.83%、19.05%，一个全缺实景的六个缺失标记权重梯度均非零。对有元数据的 99 景，保留原 15 维条件、仅将 V4 元数据置为缺失，MSE 从 0.00125562 升至 0.00153874。该干预衡量已训练模型对物理信息和调制路径的依赖。另训基线与 V4 的比较见上表。[消融汇总](../../training-runs/pd_here/patch8_tokenMAE25_v4_descriptor_comparison_seed17/gain_ablation/summary.json) · [逐景记录](../../training-runs/pd_here/patch8_tokenMAE25_v4_descriptor_comparison_seed17/gain_ablation/parents.csv)

### 两次交替的注意力顺序对照

固定 A25% 整 Token MAE、2,000 TRAIN／272 VAL、seed17、两次交替、逐通道合并及 Decoder。两臂的初始权重、9,043,328 个参数、各深度宽度（64、384、384、384）、冻结成员和验证掩码一致。空间优先组从相同随机权重独立训练 50 轮，更新 3,150 次。下表为训练器记录。[实验总表](../../training-runs/pd_here/patch8_tokenMAE25_order_comparison_seed17/results.csv) · [训练及验证曲线](../../training-runs/pd_here/patch8_tokenMAE25_order_comparison_seed17/curves.png)

| 每次交替的顺序 | 最佳轮 | 最佳验证 MSE | 末轮验证 MSE | 末轮训练 MSE |
|---|---:|---:|---:|---:|
| 同位置跨波段 → 同波段空间 | 44 | 0.00149997 | 0.00185266 | 0.00134588 |
| 同波段空间 → 同位置跨波段 | 31 | 0.00283878 | 0.00342207 | 0.00135197 |

最佳点验证 MSE 上升 89.3%。按同一掩码逐景复评，空间优先减基线的平均差为 +0.001340，按来源对验证父景配对重采样的 95% 区间为 [+0.001215, +0.001478]。该区间描述固定权重下的验证父景变化。空间优先组在 RTX 5090 上训练加验证 9.91 分钟。预检常规 32 景前反向 0.198 秒，161.5 景／秒，峰值分配 7.23 GiB。[逐景配对差](../../training-runs/pd_here/patch8_tokenMAE25_order_comparison_seed17/paired.csv) · [预检](../../training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_spatial_first/token_A/preflight.json) · [最佳权重](../../training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_spatial_first/token_A/best.pt) · [末轮权重](../../training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_spatial_first/token_A/last.pt)

各自最佳权重下，梯度相关与块内中心化 MSE 均先按波段、再按父景等权。

| 足迹支持 | 像元数 | 梯度相关，跨波段优先 → 空间优先 | 中心化 MSE，跨波段优先 → 空间优先 |
|---|---:|---:|---:|
| 共享 | 22,412,207 | 0.000031 → −0.000054 | 0.000186 → 0.000199 |
| 独立 | 6,431,035 | 0.002120 → 0.000259 | 0.000204 → 0.000209 |
| Core 独立且 5×5 内有同波段可见像元 | 1,789,685 | 0.002445 → 0.000775 | 0.000286 → 0.000292 |

在 93 个 Core 父景的 372 处红波段自然边缘上，面向侧／背面扰动响应比从 1.001 变为 0.989，最强切向响应梯度命中指定行列的比例从 22.54% 变为 18.93%（均匀猜测参照 20.93%）。本次单 seed 对照继续采用跨波段优先基线。新地点的 Encoder 表征可读性仍需冻结探针独立评价。[分层指标](../../training-runs/pd_here/patch8_tokenMAE25_order_comparison_seed17/regions_summary.csv) · [边缘响应](../../training-runs/pd_here/patch8_tokenMAE25_order_comparison_seed17/edge_summary_best.csv) · [三卫星最佳轮固定图](../../training-runs/pd_here/patch8_tokenMAE25_order_comparison_seed17/core_best.png) · [末轮固定图](../../training-runs/pd_here/patch8_tokenMAE25_order_comparison_seed17/core_last.png)

### 整 Token 基线的遮盖边缘定位

冻结第 44 轮。93 个 Core 验证父景、372 对红波段自然边缘中，近邻整块增亮对目标块的响应是等幅远邻的 53.17 倍；隐藏块面向扰动侧与背面两侧的响应比为 0.999。局部零均值边缘刺激下，两项分别为 6.43 和 1.001，目标响应中整块常数分量占响应能量的中位数为 94.6%。独立的四方向线性探针只在 TRAIN 拟合，同一隐藏块上第一个 Decoder 块和最终输出的 VAL 方位辨认准确率分别为 40.6% 和 29.2%（随机 25%）。只在 2,000 TRAIN 上重拟合原形状 384→64 头，近边界且无共享原生足迹的 1,789,685 个目标波段像元上，梯度相关从 0.00245 升至 0.00795，同波段可见邻域均值参照为 0.35128。当前主要困难是把邻域信息落实到块内位置。该诊断不将责任独立归给最后一个线性层。[冻结权重诊断、逐阶段响应及固定图](../../training-runs/pd_here/patch8_tokenMAE25_edge_context_seed17/README.md)

### 冻结读出的行列接续对照

正式基线第 44 轮，seed17，原 272 VAL、原 A25% 掩码。一个前向同时给出原预测与按同行／同列接续可见块预测边缘的结果。两臂均为 9,043,328 个参数，优化器更新 0 次。下表分层按波段和父景等权。Core 独立近区复用上次 1,789,685 个目标波段像元。[结构](../../docs/DESIGN.md#第-44-轮冻结读出按行列接续邻块) · [逐景分层与分母](../../training-runs/pd_here/patch8_tokenMAE25_frozen_aligned_edge_seed17/regions.csv)

| 支持 | 波段像元 | 梯度相关，基线 → 接续 | 块内中心化 MSE，基线 → 接续 |
|---|---:|---:|---:|
| VAL 共享足迹 | 22,412,207 | 0.00003 → −0.00113 | 0.000186 → 0.001850 |
| VAL 独立足迹 | 6,431,035 | 0.00212 → 0.00075 | 0.000204 → 0.000562 |
| Core 独立足迹，5×5 内有同波段可见像元 | 1,789,685 | 0.00245 → 0.00100 | 0.000286 → 0.001599 |

272 景逐景复评的整体 MSE 从 0.00149869 升至 0.00270220。在同一批 372 处红波段自然边缘做 FP32 零均值扰动，面向侧／背面的 RMS 比从 1.001 增至 11.869。对干净预测，取挑选刺激时确定的同一行列相邻像元对，预测切向亮度差与真值同号的次数从 178/372 变为 190/372。接续使扰动集中到预定侧，但独立足迹上的边缘误差增加。可见块输出在原 MAE 中没有直接重建监督。用可学习读出直接读取邻块 Encoder 状态仍是另一项待测假设。[扰动与逐边缘预测](../../training-runs/pd_here/patch8_tokenMAE25_frozen_aligned_edge_seed17/edge_response.csv) · [S2／L8／L9 同景固定图](../../training-runs/pd_here/patch8_tokenMAE25_frozen_aligned_edge_seed17/core.png)

同一批 372 处自然边缘还做了行列定位复评。在挑选自然边缘时固定的目标深度上，比较沿边界方向的相邻像元对，只计两端 QA 有效且足迹独立的候选。以正负扰动差分求响应，绝对响应梯度峰值命中指定像元对的比例为 **22.54% → 26.08%**（并列峰均分，逐样本均匀猜测参照 20.93%）。指定位置的响应梯度与刺激同号为 **47.04% → 65.32%**，零响应计未命中。这个比例描述人为扰动的传播；干净输入的自然边缘同号率为 **47.85% → 51.08%**。复评沿用同一权重、成员和掩码，优化器更新 0 次。[汇总](../../training-runs/pd_here/patch8_tokenMAE25_frozen_aligned_edge_localization_seed17/summary.json) · [逐边缘数据](../../training-runs/pd_here/patch8_tokenMAE25_frozen_aligned_edge_localization_seed17/edge_response.csv)

3 个实景的隐藏值和梯度隔离通过。RTX 5090，同卡、BF16、网格已准备、波段合批上限 64，预热 1 次、后 3 次取中位数，含原模型前反向。32 景普通批由 0.197 秒变为 0.237 秒，吞吐由 162.6 降至 134.8 景／秒，峰值均为 2.26 GiB。16 景尾批由 0.101 秒变为 0.119 秒。测速排除数据读取与优化器更新。[预检与权重哈希](../../training-runs/pd_here/patch8_tokenMAE25_frozen_aligned_edge_seed17/preflight.json) · [逐景整体 MSE](../../training-runs/pd_here/patch8_tokenMAE25_frozen_aligned_edge_seed17/parents.csv)

### 同位置波段拼接与全矩阵投影

沿用两次交替、可学习位置表、A25% 整 Token MAE、2,000 TRAIN／272 VAL、seed17、50 轮和 3,150 次 AdamW 更新。对照采用已有基线权重和轨迹，新臂从相同的初始合并函数起步。全矩阵的非对角项从零学习。

| 同位置合并 | 参数量 | 第 44 轮最佳验证 MSE | 第 50 轮验证 MSE | 末十轮验证均值 | 第 50 轮训练 MSE |
|---|---:|---:|---:|---:|---:|
| 基线逐通道 | 9,043,328 | 0.00149997 | 0.00185266 | 0.00177776 | 0.00134588 |
| 波段拼接全矩阵投影 | 11,396,480 | 0.00155440 | 0.00189828 | 0.00185048 | 0.00144881 |

两组均在第 44 轮最佳。新臂最佳验证 MSE 高 3.6%，逐景复算差值 +0.00005451，按来源对父景配对重采样的 95% 区间为 [−0.00004013, +0.00016562]。末轮在 93 个 Core 父景上，重复相位模板 R² 由 0.4266 降至 0.3727，遮盖区梯度相关由 0.00209 降至 0.00134。固定 Landsat 8 红波段可见亮度偏差和块界。6,431,035 个无共享原生足迹的目标波段像元上，最佳点像元加权 MSE 由 0.00128751 升至 0.00137424。此次单 seed 实验继续选用逐通道合并作为基线。

全矩阵预检的常规批、尾批相对直接实现分别加速 2.69、2.75 倍；同卡同一批 32 景的交替计时中，基线和全矩阵的优化前反向耗时分别为 0.189、0.186 秒。全矩阵本次训练和验证为 8.63 分钟。历史基线有一次设备迁移，跨运行总时长包含不同的设备负载。[总表](../../training-runs/pd_here/patch8_tokenMAE25_dense_merge_comparison_seed17/results.csv) · [配对差](../../training-runs/pd_here/patch8_tokenMAE25_dense_merge_comparison_seed17/paired.csv) · [同卡测速](../../training-runs/pd_here/patch8_tokenMAE25_dense_merge_comparison_seed17/matched_runtime.json) · [曲线](../../training-runs/pd_here/patch8_tokenMAE25_dense_merge_comparison_seed17/curves.png) · [固定图](../../training-runs/pd_here/patch8_tokenMAE25_dense_merge_comparison_seed17/core_last.png) · [新模型权重](../../training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_dense_band_projection/token_A/best.pt)

### 25% 整 Token MAE，仅 A，两组各 50 轮

2,000 TRAIN、272 VAL，seed17，每组 3,150 次 AdamW 更新。两组分别采用一次与两次跨波段更新，使用同一可学习位置表设计。每景按有效空间 Token 随机遮盖，同位置所有波段一起隐藏。验证集共遮盖 51,264 个 Patch，评分 28,843,242 个 QA 有效的 224 网格波段像元。训练与验证均使用遮盖 Patch 的像元 MSE。下表记录训练器的验证值，独立逐景复算值另存于总表。

| 跨波段更新 | 参数量 | 最佳轮 | 最佳验证 MSE | 末轮验证 MSE | 末 10 轮均值 | 训练＋验证 |
|---|---:|---:|---:|---:|---:|---:|
| 一次 | 7,268,864 | 31 | 0.00234921 | 0.00280479 | 0.00292258 | 8.23 分钟 |
| 两次 | 9,043,328 | 44 | 0.00149997 | 0.00185266 | 0.00177776 | 15.09 分钟 |

在两个最佳检查点，验证 MSE 降低 36.1%。272 景逐景差值（两次减一次）为 −0.000851；按来源分层的父景配对重采样 95% 区间为 [−0.001007, −0.000702]，仅描述该种子下固定权重的验证样本差异。两次组增加 1,774,464 个参数。该组在第 16 轮后从完整检查点带 AdamW 状态转移至空闲 RTX 5090，复验同批前反向 0.184 秒、直接实现 0.575 秒。一次组预检常规批加速 1.70 倍，两次组换卡前 3.80 倍、换卡后 3.12 倍。

77.7% 的目标网格波段像元与可见 Token 共享至少部分原生观测，69.2% 的目标完全由也进入可见区域的原生像元贡献。134 个 FLAIR-HUB S2 验证小景的该占比均为 100%。对 6,431,035 个完全独立的目标波段像元，两次组相对一次组的像元等权 MSE 在各自最佳轮从 0.001494 降至 0.001288，末轮从 0.001158 升至 0.001239。Core 93 景末轮 224 网格的遮盖区梯度相关为 0.00252 / 0.00209，周期模板 R² 为 0.474 / 0.427。两组固定 Landsat 图仍有明显方块和亮度偏移。此次结果支持降低总体遮盖 MSE，地物边缘恢复问题仍在。

[完整报告](../../training-runs/pd_here/patch8_tokenMAE25_Aonly_comparison_seed17/README.md) · [训练曲线](../../training-runs/pd_here/patch8_tokenMAE25_Aonly_comparison_seed17/curves.png) · [S2、L8、L9 固定图](../../training-runs/pd_here/patch8_tokenMAE25_Aonly_comparison_seed17/core_last.png) · [扩展来源固定图](../../training-runs/pd_here/patch8_tokenMAE25_Aonly_comparison_seed17/extensions_last.png) · [共享足迹](../../training-runs/pd_here/patch8_tokenMAE25_Aonly_comparison_seed17/overlap_summary.csv)

### 可学习位置表，仅训练 A，沿用地理遮盖

2,000 TRAIN / 272 VAL，seed17，50 轮，3,150 次更新。两组使用同一原生地理遮盖登记与像元＋原生梯度训练损失，按原生 A 验证 MSE 选轮。

| 跨波段更新次数 | 参数量 | 最佳轮 | 最佳 A MSE | 末轮 A MSE | 末 10 轮均值 | 训练＋验证 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 7,268,864 | 30 | 0.00347406 | 0.00422479 | 0.00397172 | 15.7 分钟 |
| 2 | 9,043,328 | 47 | 0.00283443 | 0.00304394 | 0.00304951 | 24.9 分钟 |


末轮 93 个 Core 父景的原生梯度相关（各景、各波段等权）分别为 0.0407 / 0.0397，重复块内相位模板的 R² 为 0.2056 / 0.1629。第二个光谱块降低了 MSE 和预测中的周期性，梯度相关仍低。单种子结果同时包含新增深度和参数容量的影响。[总表](../../training-runs/pd_here/patch8_position_Aonly_comparison_seed17/results.csv) · [耗时](../../training-runs/pd_here/patch8_position_Aonly_comparison_seed17/timings.csv) · [曲线](../../training-runs/pd_here/patch8_position_Aonly_comparison_seed17/curves.png) · [固定完整图](../../training-runs/pd_here/patch8_position_Aonly_comparison_seed17/epoch50_A_completed.png) · [原生纹理](../../training-runs/pd_here/patch8_position_Aonly_comparison_seed17/core_texture.csv)

### 位置表加入前的参考模型

**像元值（1通道）｜直接 Patch 投影｜跨波段→同波段空间｜合并解码**，7,218,688 个参数，2,000 TRAIN／272 VAL，seed17，50 轮。按 A、B1 验证 MSE 等权均值选轮。

| 权重 | 轮次 | A 验证 MSE | B1 验证 MSE | 均值 |
|---|---:|---:|---:|---:|
| [最佳](../../training-runs/pd_here/input224_patch_embed_merged50_seed17_value_only/paired/best.pt) | 48 | 0.00289983 | 0.00317089 | 0.00303536 |
| [末轮](../../training-runs/pd_here/input224_patch_embed_merged50_seed17_value_only/paired/last.pt) | 50 | 0.00344915 | 0.00378349 | 0.00361632 |

这组保留作加入可学习位置表前的结构对照。第 50 轮固定 Landsat 8 红波段样例中，A 任务有 99.5% 的遮盖预测落在源图的 1% 显示下限及以下，亮度偏移会掩盖残余纹理。该数字仅描述这景。此前两组全量 100 轮属于双通道卷积结构。[原始轨迹](../../training-runs/pd_here/input224_patch_embed_merged50_seed17_value_only/paired/history.json) · [A 固定图](../../training-runs/pd_here/input224_patch_embed_merged50_seed17_value_only/paired/last_epoch_050/native_eval_A/completed.png) · [B1 固定图](../../training-runs/pd_here/input224_patch_embed_merged50_seed17_value_only/paired/last_epoch_050/native_eval_B1/completed.png)

### 可学习位置表与两轮光谱空间交替

两个独立对照沿用单通道直接 Patch 投影基线的 seed17 初始权重、2,000 TRAIN、272 VAL、A25%、B1 整波段遮盖、原生损失和合并解码。各训练 50 轮，3,150 次更新，按 A 与 B1 的同轮验证 MSE 均值选权重。位置组在现有地理编码上叠加零初始化可学习绝对位置表。交替组在两个同波段空间块之间加入一个 384 维六头跨波段块，包含 FFN。相对基线总参数分别增加 50,176 和 1,774,464。位置组曾在诊断中发现零表改变了 BF16 中间张量精度，早期 12 轮单独归档；修正后在 A 与 B1 原生输出逐位复现零表基线，从同一起点重新完成正式 50 轮。

| 架构 | 联合最佳轮 | 最佳 A / B1 | 最佳均值 | 第 50 轮 A / B1 | 第 41–50 轮均值 | 参数量 | 训练＋验证 |
|---|---:|---|---:|---|---:|---:|---:|
| 现行基线 | 48 | 0.00289983 / 0.00317089 | 0.00303536 | 0.00344915 / 0.00378349 | 0.00331056 | 7,218,688 | 25.79 min |
| 增加可学习位置表 | 48 | 0.00291310 / 0.00314581 | 0.00302945 | 0.00347812 / 0.00379719 | 0.00331743 | 7,268,864 | 25.32 min |
| 跨波段→空间→跨波段→空间 | 46 | 0.00329339 / 0.00300978 | 0.00315159 | 0.00300911 / 0.00351396 | 0.00346377 | 8,993,152 | 30.31 min |

在 RTX 5090 上，正式位置组和交替组的 32 景 A/B1 配对前反向分别为 1.526→0.502 秒（3.04 倍）和 1.723→0.584 秒（2.95 倍），两组尾批和最大单景也有加速。两组均在速度预检后开始训练。按每个模型的最佳及末轮权重在原生分辨率逐景核对支持；复评与循环验证在 BF16 下存在舍入差异。[训练与验证损失、参数](../../training-runs/pd_here/patch8_position_alternating_comparison_seed17/subset_summary.csv) · [曲线](../../training-runs/pd_here/patch8_position_alternating_comparison_seed17/subset_curves.png) · [测速、显存及总耗时](../../training-runs/pd_here/patch8_position_alternating_comparison_seed17/timings.csv)

在 93 个 Core 父景的联合最佳权重上，位置组的 A / B1 原生梯度相关为 0.03845 / 0.19687，基线为 0.03830 / 0.19717。交替组为 0.03873 / 0.18786；A / B1 的重复相位 R² 从基线的 0.1594 / 0.3952 升至 0.1916 / 0.4258。交替组第 50 轮的 A 网格指标优于同轮基线（0.1649 对 0.1770），B1 则更高（0.3991 对 0.3849）。联合最佳时交替组 A 像元 MSE 在 Core 平均 0.002149，比基线 0.002392 低；全部 272 景平均更高，134 个 FLAIR-HUB S2 父景贡献约 +0.000463 的全体均值差。该组的层数、容量与顺序同时改变，结果衡量这个结构方案的整体效果。单 seed，数据不支持稳定的网格或边缘收益。[Core 分层](../../training-runs/pd_here/patch8_position_alternating_comparison_seed17/core_texture.csv) · [配对区间](../../training-runs/pd_here/patch8_position_alternating_comparison_seed17/paired.csv) · [A 固定补全](../../training-runs/pd_here/patch8_position_alternating_comparison_seed17/epoch50_A_completed.png) · [B1 固定补全](../../training-runs/pd_here/patch8_position_alternating_comparison_seed17/epoch50_B1_completed.png) · [扩展 A](../../training-runs/pd_here/patch8_position_alternating_comparison_seed17/extensions_A.png) · [扩展 B1](../../training-runs/pd_here/patch8_position_alternating_comparison_seed17/extensions_B1.png)

### 冻结基线的分层空间读出

第 50 轮原模型的 A 中心化 MSE 为 0.00112093，常数参照为 0.00111775；B1 为 0.00061954，常数参照为 0.00150356。在保持 QA、空间坐标和同位置波段对应的条件下置换可见 Patch 内容，最终原生梯度相关 A 从 0.0840 降至 0.0248，B1 从 0.4842 降至 0.0024。三个阶段的轻量读出仅在 2,000 TRAIN 上拟合，272 VAL 上未观察到预期的合并后可读性下降。[条件、逐阶段及分来源结果](../../training-runs/pd_here/input224_patch_embed_merged50_seed17_value_only/paired/last_epoch_050/frozen_stage_readouts/诊断说明.md)

A 任务的距离分层复核显示，距同波段可见观测中心 ≤1.5 GSD 时，模型与八邻点反距离插值的原生 MSE 分别为 0.003358 与 0.000421。即便目标足迹对应的所有 Patch 在该波段均有可见输入，近层 137 个可评父景的平均 MSE 也逐景高于插值。该结果将问题定位到近邻观测的利用，尚不能区分具体编码或解码层。[遮盖距离、支持类型和配对结果](../../training-runs/pd_here/input224_patch_embed_merged50_seed17_value_only/paired/last_epoch_050/mask_distance_A/诊断说明.md)

在可于同一编码 Patch 内构成两组相邻可见／隐藏像元的 101 个 VAL 父景上，分别微调一个可见像元。相邻和较远的同波段预测平均响应系数分别为 0.01175 和 0.01172，八邻点插值为 0.30804 和 0.03554。两个不同输入位置的局部响应在 Patch 投影后余弦中位数为 0.472，两层空间 FFN 各自的残差写回后为 0.921 和 0.989。该条件下，共同响应的放大超过了位置差异响应；171 景不满足几何条件。[微扰方法、响应矩阵与分层结果](../../training-runs/pd_here/input224_patch_embed_merged50_seed17_value_only/paired/last_epoch_050/within_patch_impulse_A/诊断说明.md)

同批 101 景的完整前向局部雅可比分解显示，两层 FFN 写回路径分别占各自层分解下最终近、远平均响应的 63.6% 和 62.7%，两条写回路径的近减远贡献区间均跨零。Decoder 末端局部状态的位置差异与两目标有效读出权重之差的绝对余弦中位数为 0.0285。[分解与读出对齐](../../training-runs/pd_here/input224_patch_embed_merged50_seed17_value_only/paired/last_epoch_050/within_patch_impulse_A/诊断说明.md)

冻结第 50 轮基线的 Encoder、Decoder 和波段条件后，仅用 2,000 TRAIN 重拟合同容量 384→64 像元头。A 验证 MSE 下降 7.0%，其中约 93% 的降幅来自均值偏移减小；A 梯度相关 0.0840 → 0.0831。101 景的精确近减远响应由 0.0000350 至 0.0000637，但相邻点响应更强的比例仅从 53.5% 至 54.0%。B1 梯度相关从 0.4842 至 0.4869。正式基线沿用原权重。[等容量读出、固定图与诊断权重](../../training-runs/pd_here/input224_patch_embed_merged50_seed17_value_only/paired/last_epoch_050/frozen_pixel_head/诊断说明.md)

冻结第 50 轮基线，用 1,492 个合格 TRAIN 父景拟合等容量探针，在 101 个 VAL 父景中判断同一 Patch 内两个可见候选像元中哪一个被加亮。探针读取单次扰动相对干净参考的 Token 响应方向。光谱更新后和空间 ViT 后均答对 202/202 次，波段合并后为 196/202，Decoder 末端为 193/202。末端同景置换训练标签 499 次的平均为 49.9%。该辨认成绩描述受控扰动的位置可读性；相同地点的自然边缘恢复和原像元头的近／远响应另行评分。[位置辨认条件、对照及分来源结果](../../training-runs/pd_here/input224_patch_embed_merged50_seed17_value_only/paired/last_epoch_050/within_patch_location_probe/诊断说明.md)

在同一冻结基线上，只给 384→64 像元头增加平滑 TRAIN 邻域的位置配对损失。101 个固定 VAL 父景的近减远响应从 0.00006366 增至 0.00008269，相邻点绝对响应更强的比例从 53.96% 变为 53.47%。272 景的 A 梯度相关为 0.08311 → 0.08310；A 遮盖边界附近中心化 MSE 略升，B1 的 Core 重复网格相位 R² 从 0.3711 升至 0.3821。该监督使局部响应略有变化，未改善自然纹理恢复。[条件、推导与固定图](../../training-runs/pd_here/input224_patch_embed_merged50_seed17_value_only/paired/last_epoch_050/smooth_pair_pixel_head/诊断说明.md)

同批 A 扰动的等容量分层线性读出显示，达到指定 TRAIN 平均近减远响应所需的最小权重范数，在同波段空间输出、本波段乘源权重、全波段求和、Decoder 第二个 FFN 后、末端 LayerNorm 后分别为 3.82、6.13、6.06、4.74、26.79。按每层 TRAIN 扰动的整体均方根幅度校准后，末端归一化前后的所需范数为 2.093、2.095。101 景验证上，归一到同等扰动幅度和读出范数后，源波段加权前后的平均近减远响应从 0.00450 降至 0.00326；合并其他波段项后为 0.00318。Core S2 的源加权下降明显，L8 的均值接近，L9 的均值上升。测量范围为块内同波段的两处局部扰动。[逐层条件、验证分层与图](../../training-runs/pd_here/input224_patch_embed_merged50_seed17_value_only/paired/last_epoch_050/stage_location_gain/诊断说明.md)

## 可见图是否需要作为编码输入

六种架构均从配对的 seed17 起点重训 50 轮。旧版对每波段第一层同时输入像元值和二值可见图，新版只输入已遮盖的像元值。两版共用 QA、A 的 25% 空间遮盖、B1 整波段遮盖、波段条件、原生评分支持和损失。2,000 TRAIN、272 VAL，每组 3,150 次 AdamW 更新。A、B1 先在同一轮取验证像元 MSE 均值，再各自选出 50 轮内最低值。每个新版本在 RTX 5090 上通过等价性和速度预检，普通批前反向相对各自直接执行路径加速 2.35–3.49 倍。以下为单种子配对结果。[中文索引及六组总表](../../training-runs/pd_here/input224_value_only_six_seed17/实验索引.md) · [训练损失、耗时和参数](../../training-runs/pd_here/input224_value_only_six_seed17/subset_summary.csv)

| 波段入口 | 注意力顺序 | Decoder | 旧版均值（2通道） | 新版均值（1通道） |
|---|---|---|---:|---:|
| 整图卷积 | 仅同波段空间 | 合并 | 0.00241785 | 0.00287796 |
| 整图卷积 | 跨波段→同波段空间 | 合并 | 0.00261813 | 0.00322459 |
| 整图卷积 | 空间预读→跨波段→同波段空间 | 合并 | 0.00258767 | 0.00305707 |
| 直接 Patch 投影 | 跨波段→同波段空间 | 合并 | 0.00303519 | 0.00303536 |
| 直接 Patch 投影 | 跨波段→同波段空间 | 逐波段 | 0.00655736 | 0.00928471 |
| 整图卷积 | 跨波段→同波段空间 | 逐波段 | 0.00429825 | 0.00473664 |

移除可见图输入后，直接 Patch 投影＋合并解码的均值基本持平，另五组的误差增加 10.2%–41.6%。在各自最佳权重的逐景复评中，134 景 FLAIR-HUB S2 的 B1 在六个新版本上均变差；其余 138 景中，三个整图卷积＋合并解码模型的 A、B1 均有改善。单一验证总体不能代表所有来源。[逐来源配对结果](../../training-runs/pd_here/input224_value_only_six_seed17/paired_by_source.csv)

在同一批 93 景 Core S2／L8／L9 的末轮原生预测上，移除可见图后，四个整图卷积模型的 A 重复纹理相位 R² 均降低，两个直接 Patch 投影模型的 A 相位 R² 均升高。B1 的六组相位 R² 仍在 0.275–0.385 之间。直接 Patch 投影＋合并解码的 A 掩码接缝误差从 0.001295 增至 0.002280。接缝误差在一端可见、一端隐藏且两端 QA 有效的原生邻接对上，用补全图和源图的一阶差分计算。显式可见图影响了部分模型的纹理，但单独移除该通道未能普遍消除网格。[A 接缝与周期纹理](../../training-runs/pd_here/input224_value_only_six_seed17/paired_core_A_edges.csv) · [B1 梯度及块效应](../../training-runs/pd_here/input224_value_only_six_seed17/paired_summary.csv) · [六种架构的配对补全图](../../training-runs/pd_here/input224_value_only_six_seed17/paired_fixed)

## 六组晋级模型的全量 100 轮

两组分别从 seed17 随机初始状态训练，初始模型 SHA‑256 各自与对应子集的起点一致。每组 10,099 TRAIN、273 VAL、31,600 次 AdamW 更新。表中最佳轮按同轮 A、B1 验证像元 MSE 的均值选择。训练目标为像元与原生梯度 MSE 之和。耗时包含数据装载、预检、训练、逐轮验证及保存。两组各用一张 RTX 5090 并行运行。[完整训练与验证总表](../../training-runs/pd_here/input224_six_model_comparison_seed17/full_summary.csv) · [100 轮曲线](../../training-runs/pd_here/input224_six_model_comparison_seed17/full_curves.png)

| 模型 | 最佳轮 | 最佳 A／B1 验证 MSE | 均值 | 第 100 轮 A／B1 | 参数 | 总耗时 |
|---|---:|---:|---:|---:|---:|---:|
| 卷积、空间预读后跨波段光谱更新、合并 | 81 | 0.00157522／0.00073936 | 0.00115729 | 0.00181726／0.00099385 | 7,401,600 | 5.74 小时 |
| 卷积、关闭跨波段注意力、合并 | 91 | 0.00173541／0.00107390 | 0.00140466 | 0.00186438／0.00113177 | 7,351,616 | 5.25 小时 |

空间预读后光谱更新在子集六组中排名第二，全量最佳均值比关闭跨波段注意力组低 17.61%。普通 32 景 A/B1 配对前反向分别由 1.697→0.613 秒、1.390→0.561 秒。第 100 轮两组的 A、B1 原生预测支持逐像元相同，分别有 3,149,721 和 1,773,930 个目标像元。[空间预读模型权重及实测预检](../../training-runs/pd_here/input224_pixel8_preread_spectral_mae_decoder_full100_seed17/paired) · [关闭跨波段注意力组](../../training-runs/pd_here/input224_pixel8_independent_mae_decoder_full100_seed17/paired)

在子集、全量共有的 272 景上，用各自最佳权重逐景复评。空间预读模型的 A／B1 从 0.00292837／0.00224762 降到 0.00150454／0.00072133，均值下降 57.0%；关闭跨波段注意力组从 0.00265542／0.00218246 降到 0.00166320／0.00105198。训练样本数和优化步数同时增加。这些数值衡量单次 seed17 遮盖重建。[共有父景、传感器与来源配对](../../training-runs/pd_here/input224_six_model_comparison_seed17/matched_native_validation.csv) · [273 景分来源统计](../../training-runs/pd_here/input224_six_model_comparison_seed17/full_by_source.csv)

在相同的 93 景 Core B1 上，空间预读组从子集第 50 轮到全量第 100 轮，原生梯度相关由 0.204 增至 0.540，重复纹理相位 R² 从 0.370 降至 0.093。关闭跨波段注意力组分别为 0.204→0.467 和 0.354→0.125。源图的相位 R² 为 −0.015。固定 Landsat 8 蓝波段在末轮空间预读组中仍可见周期纹理。[块效应与跨边界统计](../../training-runs/pd_here/input224_six_model_comparison_seed17/full_core_B1_texture.csv) · [A 固定整幅补全](../../training-runs/pd_here/input224_six_model_comparison_seed17/epoch100_A_completed.png) · [B1 固定整幅补全](../../training-runs/pd_here/input224_six_model_comparison_seed17/epoch100_B1_completed.png)

在共有 272 个验证父景的 A 末轮原生预测上，按输入观测足迹补做分层。以相同 93 个 Core 景比较子集第 50 轮与全量第 100 轮，空间预读后跨波段组的 A 原生梯度相关从 0.083 升至 0.193，90 景提高；重复相位 R² 从 0.162 降至 0.011。关闭跨波段注意力组分别为 0.079→0.167（86 景提高）和 0.153→0.041。对目标足迹覆盖的每个 Patch 均有同波段可见输入、且距最近可见像元中心 ≤1.5 原生 GSD 的位置，两组梯度相关分别为 0.125→0.257 和 0.118→0.227。对目标足迹涉及的所有 Patch 均无任何波段可见观测的位置，两组分别为 0.004→0.096 和 0.002→0.077（91 景有可配对的梯度相关）。各层只取两端同属该层的合法原生相邻像元，先按波段再按父景等权。分层按实际观测几何，卷积和注意力仍可读取邻块上下文。四套归档预测均已逐像元验证目标支持一致，逐景复现 A 像元 MSE。结果仅针对双通道卷积模型。[A 分层统计](../../training-runs/pd_here/input224_six_model_comparison_seed17/matched_A_patch_visibility/summary.csv) · [逐景结果](../../training-runs/pd_here/input224_six_model_comparison_seed17/matched_A_patch_visibility/parents.csv)

在同一 93 个 Core 父景上，对空间预读卷积模型的子集／全量末轮和当前单通道直接投影基线的子集末轮做冻结推理干预。所有正常前向在 A、B1 的合法原生像元上逐像元复现归档。只改空间注意力系数，分别让 Encoder、Decoder 或两端只读本位置，并额外测量两端对所有合法位置等权读取。Encoder 包括已有的同波段空间预读及两个空间 ViT 块，Decoder 包括两个空间块。保留 V 投影、输出投影、FFN、残差、卷积、波段交互和遮盖规则。只读自身时，无合法自身键的注意力取零值，等权模式仍遵循可见键支持。

空间预读卷积模型正常前向的 A 梯度相关从 0.0827 升至 0.1930；两端只读自身为 0.0293→0.0288，两端等权为 0.0625→0.0865。正常相对两端只读自身的 A 增益，在全量比子集多 0.1108（来源分层父景配对区间 [0.0969, 0.1248]）。全量模型仅限制 Encoder 时 A 梯度相关降至 0.0509、重复相位 R² 从 0.0106 升至 0.1647；仅限制 Decoder 时梯度相关降至 0.0570，但 R² 降至 0.0039，中心化 MSE 从 0.000621 升至 0.013060。全量 B1 在正常、两端只读自身、两端等权下的梯度相关为 0.540、0.268、0.509。当前直接投影基线的 A 在正常与仅 Encoder 只读自身时为 0.0391 与 0.0330，重复相位 R² 为 0.1770 与 0.1687。以上为在已训练权重上的功能依赖；干预会改变中间特征分布，不能分离训练规模与步数，也不能单独判定 Token 容量不足。[逐条件结果](../../training-runs/pd_here/input224_six_model_comparison_seed17/spatial_attention_counterfactual/summary.csv) · [配对差](../../training-runs/pd_here/input224_six_model_comparison_seed17/spatial_attention_counterfactual/paired.csv) · [固定 A 补全](../../training-runs/pd_here/input224_six_model_comparison_seed17/spatial_attention_counterfactual/full_A_fixed.png)

## 六种 224 ViT 与 MAE Decoder 的同条件选择

六组各训练 50 轮、3,150 次 AdamW 更新，均用 seed17、2,000 个 TRAIN 父景和相同的 272 个 VAL 父景。冻结成员、重切训练窗和逐景 A/B1 目标哈希一致。每组先在同一轮内平均 A 与 B1 验证 MSE，再取最佳轮作为晋级成绩。A 的空间遮盖目标为 25%，B1 隐藏一个合格波段。下表使用训练入口记录的批量验证值，逐景单独前向的数值可能有 BF16 舍入差异。[训练、验证、参数与耗时总表](../../training-runs/pd_here/input224_six_model_comparison_seed17/subset_summary.csv) · [六组学习曲线](../../training-runs/pd_here/input224_six_model_comparison_seed17/subset_curves.png)

| 排名 | 波段入口／交互／读出 | 最佳轮 | A MSE | B1 MSE | 均值 |
|---:|---|---:|---:|---:|---:|
| 1 | 卷积／关闭跨波段注意力／合并 | 35 | 0.00265362 | 0.00218209 | 0.00241785 |
| 2 | 卷积／空间预读后光谱更新／合并 | 38 | 0.00292760 | 0.00224775 | 0.00258767 |
| 3 | 卷积／光谱更新／合并 | 35 | 0.00273151 | 0.00250476 | 0.00261813 |
| 4 | Patch Embedding／光谱更新／合并 | 32 | 0.00334073 | 0.00272965 | 0.00303519 |
| 5 | 卷积／光谱更新／逐波段解码 | 49 | 0.00319959 | 0.00539691 | 0.00429825 |
| 6 | Patch Embedding／光谱更新／逐波段解码 | 37 | 0.00400528 | 0.00910945 | 0.00655736 |

保留原光谱层时，卷积入口和 Patch Embedding 入口在逐波段解码后，最佳轮 B1 MSE 分别达到对应合并模型的 2.15 倍、3.34 倍。B1 波段全隐藏，其逐波段查询只能从光谱层引入其他波段内容，合并模型还会在空间 ViT 之后读取可见波段。这个差异检验了两种完整读出路径，单次种子不能确定差距由哪一步单独造成。第一名仍在读出时合并可见波段。

对第 50 轮 93 景 Core S2/L8/L9 的 B1 原生预测，用一组地理块的块内梯度相位模板去预测另一组。源图的平均交叉验证 R² 为 −0.015；同为卷积入口＋光谱交互，合并和逐波段读出分别为 0.366 和 0.284，梯度相关分别为 0.203 和 0.215。Patch Embedding 下的对应 R² 从 0.386 降到 0.298，梯度相关从 0.205 降到 0.187。逐波段读出减弱了相位重复，绝对像元重建仍有损失。本次晋级依照 A／B1 验证 MSE。[按来源统计的块内、跨边界与相位诊断](../../training-runs/pd_here/input224_six_model_comparison_seed17/subset_core_B1_texture.csv)

## 自研 224 ViT 与 MAE 式 Decoder，三组 50 轮

对卷积入口、保留光谱交互、合并波段的第 50 轮固定预测，按训练口径复算 272 景损失。A 的原生像元 MSE 为 0.00295515，原生相邻梯度 MSE 为 0.00041269，两项之和为 0.00336784。B1 对应为 0.00297863、0.00021268、0.00319130。复算沿用原生 QA、隐藏目标和产品尺度，分别对波段、父景平均。同一权重去掉梯度项时，只会改变计分；只用像元 MSE 训练的性能仍须独立对照。[A 逐景逐波段原始量](../../training-runs/pd_here/input224_pixel8_spectral_mae_decoder50_seed17/paired/last_epoch_050/native_eval_A/metrics.json) · [B1 逐景逐波段原始量](../../training-runs/pd_here/input224_pixel8_spectral_mae_decoder50_seed17/paired/last_epoch_050/native_eval_B1/metrics.json)

第 50 轮的整幅重建图并列显示原始波段、遮盖后的可见观测、预测区域和三组模型的补全结果。可见像元保留原始值，遮盖像元填入模型预测，QA 无效位置留空。各行采用同一源图色阶。[A 空间遮盖整幅重建](../../training-runs/pd_here/input224_pixel8_independent_mae_decoder50_seed17/paired/last_epoch_050/fixed_A_three_models_completed.png) · [B1 整波段重建](../../training-runs/pd_here/input224_pixel8_independent_mae_decoder50_seed17/paired/last_epoch_050/fixed_B1_three_models_completed.png)

三组共用 seed17、2,000 TRAIN、272 VAL、原生 QA、训练窗、成员顺序和遮盖，均完成 3,150 次 AdamW 更新。A 遮盖目标为 25%，B1 隐藏一个合格波段。每组用自己的第 50 轮权重逐景复评，导出 A 的 3,011,201 个和 B1 的 1,705,025 个原生目标像元。三组逐景逐波段评分掩码相同。训练损失包含像元与原生梯度 MSE，验证 MSE 按波段、父景依次等权。各模型的 `last_epoch_050/native_eval_A` 和 `native_eval_B1` 中保留固定图、原生预测数组和逐父景指标。[末轮 A 同色阶对照](../../training-runs/pd_here/input224_pixel8_independent_mae_decoder50_seed17/paired/last_epoch_050/fixed_A_three_models.png) · [末轮 B1 同色阶对照](../../training-runs/pd_here/input224_pixel8_independent_mae_decoder50_seed17/paired/last_epoch_050/fixed_B1_three_models.png) · [三组学习曲线](../../training-runs/pd_here/input224_pixel8_independent_mae_decoder50_seed17/paired/spectral_learning_curves.png)

| 模型及运行目录 | 参数 | 最佳轮 | 最佳轮训练 A／B1 | 最佳轮逐景验证 A／B1 | 末轮训练 A／B1 | 第 50 轮逐景验证 A／B1 | 50 轮含验证 |
|---|---:|---:|---|---|---|---|---:|
| [关闭跨波段交互](../../training-runs/pd_here/input224_pixel8_independent_mae_decoder50_seed17/paired) | 7,351,616 | 35 | 0.001965／0.001327 | 0.002655／0.002182 | 0.001841／0.001324 | 0.002813／0.002347 | 35.62 分钟 |
| [恢复光谱交互](../../training-runs/pd_here/input224_pixel8_spectral_mae_decoder50_seed17/paired) | 7,351,616 | 35 | 0.001954／0.001307 | 0.002733／0.002505 | 0.001803／0.001274 | 0.002955／0.002979 | 34.63 分钟 |
| [同波段空间预读，再光谱更新](../../training-runs/pd_here/input224_pixel8_preread_spectral_mae_decoder50_seed17/paired) | 7,401,600 | 38 | 0.001877／0.001330 | 0.002928／0.002248 | 0.001787／0.001263 | 0.002746／0.002966 | 36.52 分钟 |

同为 20 轮预算且关闭跨波段交互，旧坐标 Decoder 与 MAE 式 Decoder 的联合最佳 A／B1 循环验证分别为 0.014476／0.013178 和 0.003172／0.003158。93 景 Core B1 的原生梯度相关由 0.054 升至 0.166，跨块重复相位 R² 由 0.659 降至 0.458。该对照包含更换像元输出方式和增加两层 Decoder 容量。到第 50 轮，三组的 Core B1 梯度相关依次为 0.204／0.203／0.204，重复相位 R² 为 0.354／0.366／0.370。新增空间预读改善了恢复光谱组的末轮 A，B1 改善很小；两种光谱配置都保留周期纹理。固定 L8 场景上还有明显的波段亮度偏差。结论限本次种子和子集。[同预算 Decoder 对照](../../training-runs/pd_here/input224_pixel8_independent_mae_decoder50_seed17/paired/core_B1_decoder_comparison.json) · [末轮逐景配对与分层](../../training-runs/pd_here/input224_pixel8_independent_mae_decoder50_seed17/paired/core_B1_spectral_last50.json) · [去均值固定图](../../training-runs/pd_here/input224_pixel8_independent_mae_decoder50_seed17/paired/fixed_B1_spectral_last50.png)

三组正式训练均选择较大上限的兼容合批。RTX 5090 普通 32 景 A/B1 成对前反向依次由 1.610／1.521／1.915 秒降到 0.669／0.628／0.725 秒。第一组第 5 轮后因设备争用，从已核验的模型、优化器与随机状态迁移至另一张 5090。表中耗时为完成的 50 个训练与验证轮次之和。[关闭交互预检](../../training-runs/pd_here/input224_pixel8_independent_mae_decoder50_seed17/paired/preflight.json) · [光谱预检](../../training-runs/pd_here/input224_pixel8_spectral_mae_decoder50_seed17/paired/preflight.json) · [空间预读预检](../../training-runs/pd_here/input224_pixel8_preread_spectral_mae_decoder50_seed17/paired/preflight.json)

## 四共同波段 Swin-T 与连续空间读出

同一批 2,000 TRAIN、272 VAL，20 轮、seed17、batch32、A 目标遮盖率 25%，B1 隐藏一个合格共同波段。原 8×8 模型使用历史多波段训练权重，在本轮四个固定输入通道和相同原生目标上复评。仅改读出的诊断冻结全部旧权重，用块的坐标无关分量在相邻块中心间双线性插值。新模型采用随机初始化的四通道 Swin-T，在四级特征上学习连续读出。两种已训练模型的训练输入合同和架构不同。[运行及权重](../../training-runs/pd_here/swin_t_common4_continuous_seed17/paired) · [汇总](../../training-runs/pd_here/swin_t_common4_continuous_seed17/paired/comparison/summary.json)

| 272 景逐景验证 | A MSE | B1 MSE |
|---|---:|---:|
| 原 8×8 Encoder、原坐标 Decoder | 0.01170032 | 0.01751114 |
| 相同旧权重、连续插值读出 | 0.01149383 | 0.01733141 |
| 四共同波段 Swin-T、连续读出（最佳第 12 轮） | 0.01781830 | 0.00534659 |

Core L8 的 B1 块内梯度中，按同一 8 像元格网相位从一半块预测另一半块的 R²，三种方案分别为 0.688、0.000、−0.010；原生梯度相关为 0.020、0.268、0.254，梯度 RMS 与源图之比为 2.31、0.096、0.400。连续插值足以压低旧格网纹理，但冻结旧模型的边缘幅度很弱。新模型在 B1 下恢复较多幅度，细边缘仍偏软。A 的 134 景 FLAIR S2 MSE 从 0.008154 升至 0.032432，其余 138 景从 0.015144 降至 0.003628。[同色阶 B1 固定图](../../training-runs/pd_here/swin_t_common4_continuous_seed17/paired/comparison/fixed_B1_centered.png) · [A 原生固定图](../../training-runs/pd_here/swin_t_common4_continuous_seed17/paired/comparison/swin/fixed_A.png)

Swin 实验共有 27,526,666 个参数。普通 32 景成对前反向从逐任务执行的 2.315 秒降至微批 16 的 0.211 秒。20 轮训练含验证耗时 310.16 秒。最佳轮训练损失 A／B1 为 0.006066／0.006072，训练循环验证 MSE 为 0.017840／0.005347。末轮训练损失为 0.004174／0.004062，验证 MSE 为 0.023305／0.008025。[实测预检](../../training-runs/pd_here/swin_t_common4_continuous_seed17/paired/preflight.json) · [曲线](../../training-runs/pd_here/swin_t_common4_continuous_seed17/paired/learning_curves.png)

## 重复网格的 Decoder 定位与 Encoder 光谱消融

使用两个 224 模型的最佳权重，在 272 景相同 A/B1 目标上复评。B1 的 93 景 Core 另作读出干预。把每景所有位置的联合状态替换为该景的空间均值后，Token 的空间差异完全消失，Decoder 仍画出规则纹理。8×8 模型中，预测与该模板的块内原生梯度相关中位数在 Core S2／L8／L9 上为 0.987／0.983／0.992，源图与模板的相关为 0.003／−0.001／0.006。将模板梯度从预测梯度中减去，93 景的块内梯度 MSE 全部下降，三组中位数降至原值的 41.5%／44.6%／46.1%。单独关闭 Decoder 正余弦项、保留线性坐标，三组的块内梯度 RMS 中位比值为 29.2%／34.0%／36.1%。完全关闭块内坐标则每块输出常数。该测试定位了周期纹理的直接生成环节，Encoder 特征的细节可读性需另作验证。[固定图，逐景去均值](../../training-runs/pd_here/input224_grid_diagnosis_seed17/pixel8/fixed_B1_centered.png) · [完整干预数据](../../training-runs/pd_here/input224_grid_diagnosis_seed17/comparison.json)

| 模型和干预 | 最佳权重逐景复评 A／B1 MSE |
|---|---|
| GSD12 原模型 → 同权重仅允许波段关注自身 | 0.010530／0.009298 → 0.010631／0.009460 |
| 8×8 原模型 → 同权重仅允许波段关注自身 | 0.010900／0.011716 → 0.009185／0.008821 |
| 8×8 从第 1 轮仅允许关注自身，训练 20 轮 | **0.014470／0.013171**（第 19 轮） |

同条件独立波段训练保留 Decoder 联合读出，3,782,273 参数，2,000 TRAIN／272 VAL、seed17、同一初始化和目标。代表性 32 景前反向由 1.506 降至 0.728 秒，20 轮含验证耗时 912.32 秒。最佳轮训练 A／B1 为 0.003072／0.002498，末轮训练为 0.002860／0.002316，末轮验证为 0.015290／0.015288。重训后预测与平均状态模板的块内梯度相关中位数为 0.991／0.986／0.993。标准 Swin-T 本轮仅核对四级特征形状。[训练、权重及原生图](../../training-runs/pd_here/input224_pixel8_independent_bands_seed17/paired) · [Swin-T 前向形状](../../training-runs/pd_here/input224_grid_diagnosis_seed17/swin_t_shapes.json)

## 224×224 输入：物理分块与固定像素分块

两组使用相同的 2,000 TRAIN、272 VAL、seed17 随机初始化、3,782,273 参数和 1,260 次更新。A 遮盖率为 25%，B1 遮一个完整合格波段。最佳轮取两个任务验证 MSE 均值最低的一轮。下表为同一训练循环记录，训练损失含像元和原生梯度两项。耗时含 20 次逐轮验证。[对照曲线](../../training-runs/pd_here/input224_comparison_seed17/learning_curves.png) · [逐组结果和测速](../../training-runs/pd_here/input224_comparison_seed17/comparison.json)

| Encoder 分块 | 最佳轮 | 该轮训练 A／B1 | 该轮验证 A／B1 | 第 20 轮验证 A／B1 | 20 轮耗时 |
|---|---:|---|---|---|---:|
| 12 倍最细原生 GSD | 19 | 0.003476／0.003309 | 0.010539／0.009304 | 0.013715／0.011648 | 780.05 秒 |
| 8×8 输入像元 | 20 | 0.002726／0.002143 | 0.010901／0.011709 | 0.010901／0.011709 | 951.68 秒 |

最佳权重逐景复评的 A／B1 MSE 分别为 0.01053017／0.00929840 和 0.01089978／0.01171589。8×8 分块在 134 景 FLAIR S2 上将 B1 原生梯度相关从 −0.029 提高至 0.219，块数从 1 变为 784。该组平均中心化 MSE 从 0.001863 降至 0.001545，平均亮度偏差平方从 0.013677 升至 0.020295。其余 138 景 B1 MSE 从 0.003237 降至 0.001886。Core S2、L8、L9 的 B1 梯度相关分别从 0.017／0.010／0.012 升至 0.077／0.051／0.066。固定样例的 Landsat 残差仍有规则纹理。结论限于这次随机种子和子集。[物理分块固定图](../../training-runs/pd_here/input224_gsd12_joint_random_seed17/paired/native_eval_B1/source_qa_predictions.png) · [像素分块固定图](../../training-runs/pd_here/input224_pixel8_joint_random_seed17/paired/native_eval_B1/source_qa_predictions.png)

两张 RTX 5090 各运行一组。实测 32 景 A/B1 成对前反向，物理分块从 1.485 降至 0.571 秒，像素分块从 1.576 降至 0.720 秒。最大父景成对前反向分别为 2.680 和 0.165 秒。两组均通过原生遮盖值与梯度隔离、执行路径损失与梯度对齐、尾批及优化器恢复核验。[物理分块权重与日志](../../training-runs/pd_here/input224_gsd12_joint_random_seed17/paired) · [像素分块权重与日志](../../training-runs/pd_here/input224_pixel8_joint_random_seed17/paired)

## GSD12JointViT 全局 ViT 随机初始化对照

2,000 TRAIN／272 VAL，seed17，A 25% 地理遮盖、B1 整波段遮盖，20 轮／1,260 次更新。两组的冻结成员和每个验证目标相同。复算了两次正式运行的初始权重哈希，只有两个空间 ViT 块的 28 个张量不同，剩余 39 个张量完全相同。全模型 3,782,273 参数，包括 17,665 个 Decoder 参数。[初始化核验](../../training-runs/pd_here/gsd12_joint_vits_random_seed17/paired/initialization_control.json) · [两组验证曲线](../../training-runs/pd_here/gsd12_joint_vits_random_seed17/paired/initialization_validation_curves.png)

| 初始化与权重 | A 训练损失 | B1 训练损失 | A 验证 MSE | B1 验证 MSE |
| --- | ---: | ---: | ---: | ---: |
| 随机，第 19 轮联合最佳 | 0.00392257 | 0.00365869 | 0.01297490 | 0.01185118 |
| 随机，第 20 轮 | 0.00308726 | 0.00309451 | 0.01508288 | 0.01315438 |
| DINOv2，第 18 轮联合最佳 | 0.00623022 | 0.00593723 | 0.01627135 | 0.01419280 |

两组按同一规则选最佳轮。随机组 A/B1 总体验证 MSE 下降 20.3%／16.5%。逐景复评显示 Core L8 的 B1 MSE 从 0.004875 升到 0.005551。固定 B1 例各有 100 个完整有效块，按 Sentinel‑2 B06、Landsat 8 SR_B2、Landsat 9 SR_B2 的顺序，随机组的重复块内纹理能量占比为 98.1%、96.9%、96.4%，DINOv2 组为 97.7%、93.9%、96.1%，源图为 0.48%、0.82%、0.80%。更换全局层初始化改善了本次总 MSE，两组仍有严重重复纹理。[逐源对照](../../training-runs/pd_here/gsd12_joint_vits_random_seed17/paired/initialization_comparison.json) · [固定 A 图](../../training-runs/pd_here/gsd12_joint_vits_random_seed17/paired/native_eval_A/source_qa_predictions.png) · [固定 B1 图](../../training-runs/pd_here/gsd12_joint_vits_random_seed17/paired/native_eval_B1/source_qa_predictions.png)

正式路径使用几何缓存、NCHW 卷积和 4,194,304 个原生波段像元的合批上限。普通批 1.326→0.352 秒，尾批 0.541→0.166 秒，最大单景 3.324→3.148 秒。20 轮含逐轮验证共 533.52 秒，其中第 6 轮受 GPU 争用影响。随后在另一张 RTX 5090 上从第 378 次更新恢复 AdamW、模型及 RNG 状态。首次进程启动到最终训练状态落盘共 756.68 秒，包括预检和迁卡。原生逐景复评第 19 轮得到 A/B1 MSE 0.01296358／0.01184502。[正式预检](../../training-runs/pd_here/gsd12_joint_vits_random_seed17/paired/preflight.json) · [运行与权重](../../training-runs/pd_here/gsd12_joint_vits_random_seed17/paired) · [迁卡记录](../../training-runs/pd_here/gsd12_joint_vits_random_seed17/device_transition.json)

## GSD12JointViT 同位置联合投影，DINOv2 初始化

冻结 2,000 TRAIN／272 VAL，seed17，batch32，20 轮共 1,260 次更新。A 使用 25% 目标地理遮盖率，B1 隐藏一个完整合格波段。全空间 ViT 的前两块载入 DINOv2 ViT-S 权重。与旧整块 DINOv2 实验核对了训练及验证成员、全部验证目标、优化器和初始化来源。两个实现同时改变了 Encoder 分块和 Decoder 读出，因此这次比较只能判断整体结构。[运行身份](../../training-runs/pd_here/gsd12_joint_vits_dinov2_seed17/paired_gpu0/identity.json) · [权重和日志](../../training-runs/pd_here/gsd12_joint_vits_dinov2_seed17/paired_gpu0)

| 权重 | A 训练损失 | B1 训练损失 | A 验证 MSE | B1 验证 MSE |
| --- | ---: | ---: | ---: | ---: |
| 联合最佳，第 18 轮 | 0.00623022 | 0.00593723 | 0.01627135 | 0.01419280 |
| 末轮，第 20 轮 | 0.00523675 | 0.00486730 | 0.01631252 | 0.01546931 |
| 旧整块 DINOv2 联合最佳，第 16 轮 | 0.00244885 | 0.00619380 | 0.00408169 | 0.00921075 |

训练损失含原生梯度 MSE。新模型参数量 3,782,273。20 轮训练耗时 447.04 秒，含逐轮验证 456.99 秒，本次完成的进程含数据准备及预检 566.52 秒。显存峰值 14.87 GiB。逐父景复评第 18 轮得到 A/B1 MSE 0.01627620／0.01419551，与训练中的 BF16 合批验证存在末位差异。[曲线](../../training-runs/pd_here/gsd12_joint_vits_dinov2_seed17/paired_gpu0/learning_curves.png) · [逐轮损失](../../training-runs/pd_here/gsd12_joint_vits_dinov2_seed17/paired_gpu0/history.json) · [逐景复评](../../training-runs/pd_here/gsd12_joint_vits_dinov2_seed17/paired_gpu0/evaluation_summary.json)

正式训练采用兼容形状合批，每组上限 2,097,152 个原生波段像元。单卡 RTX 5090 上，32 景普通批的两任务前反向从 1.304 秒降为 0.512 秒，16 景尾批从 0.512 秒降为 0.182 秒，最大单景从 3.288 秒降为 3.172 秒。另卡复测了保留 NCHW 卷积、缓存几何、提高合批上限的路径。两轮热态各重放相同的 8 个打乱批，正式路径用时 2.47／2.79 秒，候选路径用时 2.14／2.10 秒；这些复测未计入正式训练加速。第 8 轮权重上的普通批和尾批逐景损失一致，梯度相对差异低于 0.09%。[正式预检](../../training-runs/pd_here/gsd12_joint_vits_dinov2_seed17/paired_gpu0/preflight.json) · [打乱批重放](../../training-runs/pd_here/gsd12_joint_vits_dinov2_seed17/shuffled_replay_gpu1.json) · [已有权重一致性](../../training-runs/pd_here/gsd12_joint_vits_dinov2_seed17/trained_weight_execution_parity.json)

**块重复仍然严重。** 固定 B1 图中，各取 100 个完整且 QA 全有效的块。每块减去自身均值后，计算跨块平均纹理的能量占比。Sentinel‑2 B06、Landsat 8 SR_B2、Landsat 9 SR_B2 的预测分别为 97.7%、93.9%、96.1%，源图分别仅为 0.48%、0.82%、0.80%。三张预测的大部分块内变化都在相同块内位置重复。B1 在三个 Core 组的像元 MSE 均优于旧模型，但组均原生梯度相关只有 0.0083、0.0044、0.0066。134 景单块 FLAIR-HUB S2 的 B1 MSE 从 0.01037 升至 0.02392。上述结果不支持进入全量训练。[固定纹理计算](../../training-runs/pd_here/gsd12_joint_vits_dinov2_seed17/paired_gpu0/fixed_B1_repeated_texture.json) · [分组及边界误差](../../training-runs/pd_here/gsd12_joint_vits_dinov2_seed17/paired_gpu0/paired_comparison.json) · [A 源图与 QA](../../training-runs/pd_here/gsd12_joint_vits_dinov2_seed17/paired_gpu0/native_eval_A/source_qa_predictions.png) · [B1 源图与 QA](../../training-runs/pd_here/gsd12_joint_vits_dinov2_seed17/paired_gpu0/native_eval_B1/source_qa_predictions.png)

## 历史足迹模型的 20 轮子集实验

**120mPatch-逐波段局部编码-原生足迹光谱更新-全局两层**是当时的结构基线。两次运行共享冻结的 2,000 TRAIN／272 VAL 和相同的 seed17 初始权重，分别从头训练。使用单卡 RTX 5090、batch32、BF16 自动混合精度、AdamW、固定 lr `1e-4`、weight decay `0.04`，各完成 20 轮／1,260 次更新。训练损失为像元 MSE＋原生邻接梯度 MSE，验证为像元 MSE。A/B1 按两任务等权选最佳轮，AE 按其自身验证 MSE 选最佳轮。[遮盖身份](../../training-runs/pd_here/patch120_footprint_spectral_paired20_seed17/paired/identity.json) · [AE 身份](../../training-runs/pd_here/patch120_footprint_spectral_ae20_seed17/ae/identity.json)

| 任务 | 最佳轮／末轮 | 最佳轮训练损失 | 最佳轮验证 MSE | 末轮验证 MSE | 参数量 | 训练＋验证 |
| --- | ---: | --- | --- | --- | ---: | ---: |
| A 约 25% 空间遮盖／B1 整波段遮盖 | 19／20 | A 0.00427830／B1 0.00409309 | A 0.00493377／B1 0.00477361 | A 0.00536327／B1 0.00483438 | 26,296,741 | 25:59.86 |
| 无遮盖 AE | 16／20 | 0.00338459 | 0.00371634 | 0.00419678 | 26,296,741 | 14:19.09 |

A/B1 和 AE 的端到端耗时分别为 26:51.57 和 15:13.03，GPU 峰值分配均约 5.13 GiB。轮内耗时包含逐轮验证。[遮盖状态](../../training-runs/pd_here/patch120_footprint_spectral_paired20_seed17/paired/status.json) · [AE 状态](../../training-runs/pd_here/patch120_footprint_spectral_ae20_seed17/ae/status.json)

| 任务 | 曲线和权重 | 固定留出预测 |
| --- | --- | --- |
| 遮盖 | [曲线](../../training-runs/pd_here/patch120_footprint_spectral_paired20_seed17/paired/learning_curves.png) · [best](../../training-runs/pd_here/patch120_footprint_spectral_paired20_seed17/paired/best.pt) · [last](../../training-runs/pd_here/patch120_footprint_spectral_paired20_seed17/paired/last.pt) · [逐轮记录](../../training-runs/pd_here/patch120_footprint_spectral_paired20_seed17/paired/history.json) | [A 图](../../training-runs/pd_here/patch120_footprint_spectral_paired20_seed17/paired/native_eval_A/best_epoch_019/satellites.png) · [A 指标](../../training-runs/pd_here/patch120_footprint_spectral_paired20_seed17/paired/native_eval_A/best_epoch_019/metrics.json) · [B1 图](../../training-runs/pd_here/patch120_footprint_spectral_paired20_seed17/paired/native_eval_B1/best_epoch_019/satellites.png) · [B1 指标](../../training-runs/pd_here/patch120_footprint_spectral_paired20_seed17/paired/native_eval_B1/best_epoch_019/metrics.json) |
| 无遮盖 | [曲线](../../training-runs/pd_here/patch120_footprint_spectral_ae20_seed17/ae/learning_curves.png) · [best](../../training-runs/pd_here/patch120_footprint_spectral_ae20_seed17/ae/best.pt) · [last](../../training-runs/pd_here/patch120_footprint_spectral_ae20_seed17/ae/last.pt) · [逐轮记录](../../training-runs/pd_here/patch120_footprint_spectral_ae20_seed17/ae/history.json) | [AE 图](../../training-runs/pd_here/patch120_footprint_spectral_ae20_seed17/ae/native_eval/best_epoch_016/satellites.png) · [AE 指标](../../training-runs/pd_here/patch120_footprint_spectral_ae20_seed17/ae/native_eval/best_epoch_016/metrics.json) |

固定图覆盖 Sentinel‑2、Landsat 8、Landsat 9 等九个卫星分层。AE 的 Core Sentinel‑2 40 景原生梯度相关为 **0.056**，低于同面板 60 m 单空间 ViT 的 **0.195**。在这些 Sentinel‑2 样本上，最佳 AE 权重的逐景逐波段中心化 MSE 为 0.001539，块内中心化 MSE 为 0.000939，逐块真值均值参照为 0.000928。重复模板占比约 79.3%，目标约 1.4%，该指标有效父景 39。固定 Landsat 8 图也可见条纹，成因需对照原图与 QA。低 MSE 可能主要反映均值接近，细节恢复以中心化误差、梯度和相同色标的预测共同判断。[当前逐卫星指标](../../training-runs/pd_here/patch120_footprint_spectral_ae20_seed17/ae/native_eval/best_epoch_016/metrics.json) · [60 m 细节参照](../pd_here_s60/spatial60_unmasked_2000_ep10_seed17/predictions/last_epoch_010/native_metrics.json)

## 工程验证和加速

真实 Sentinel‑2、Landsat 8 和约 2,215 万有效像元的大景完成 GPU 验证。隐藏值换成 NaN 后原生预测一致，检查点和 AdamW 状态可恢复。在 RTX 5090 上以固定权重和 80 景（含 16 景尾批）测前反向，兼容合批将 7.79 秒降到 2.38 秒，大景从 23.57 秒降到 7.56 秒。代表批关键层梯度相对 L2 差异为 0.161%。最终使用单父最多 256 个可合批 Patch 和 262,144 像元分块。固定权重重放 2,000 个 TRAIN 的 A/B1 批次为 77.49 秒，峰值 4.92 GiB。[GPU 核验](../pd_here_s60/footprint_spectral_smoke_seed17/verification.json) · [执行预检](../pd_here_s60/footprint_spectral_execution_seed17/execution_preflight.json)

## 历史对照与停训状态

以下是同一 2,000 TRAIN／272 VAL 上用于结构诊断的 AE 参照。表中的轮数、目标和实际训练路径有差异。仅在控制这些条件后归因到具体结构。

| 模型 | 最佳轮／总轮 | 最佳验证 MSE | 参数量 | 训练＋验证 | 证据 |
| --- | ---: | ---: | ---: | ---: | --- |
| 原始 64 区域 Token，两次分配 | 20／20 | 0.00061843 | 236,812 | 7:45 | [运行](../../training-runs/pd_here/native_region64_two_pass_ae20_seed17/README.md) |
| 60M地理Patch-单空间ViT | 10／10 | 0.00129223 | 33,095,362 | 3:18 | [运行](../pd_here_s60/spatial60_unmasked_2000_ep10_seed17/findings.md) |
| 120M地理Patch-单空间ViT | 10／10 | 0.00186856 | 128,857,952 | 1:06 | [运行](../pd_here_s60/spatial120_unmasked_2000_ep10_seed17/findings.md) |
| Query GSD6，融合 512／Decoder 512 | 18／20 | 0.00199043 | 27,502,816 | 21:50 | [运行](../../training-runs/pd_here/query_gsd6_fusion512_decoder512_mse_grad_20ep_seed17/README.md) |
| 120 m 空间直接编码，仅空间 | 20／20 | 0.002238 | 26,301,824 | 7:22 | [运行](../../training-runs/pd_here/patch120_direct_spatial_only_encoder256_ae20_seed17/README.md) |
| 120mPatch-空间直接编码-光谱只更新-全局两层-256维度encoder | 19／20 | 0.00230438 | 28,871,808 | 10:32 | [运行](../../training-runs/pd_here/patch120_direct_spatial_spectral_update_encoder256_ae20_seed17/README.md) |
| 同网格共享多尺度空间树 | 17／20 | 0.00293556 | 622,818 | 17:07 | [运行](../../training-runs/pd_here/shared_spatial_tree_ae20_seed17/README.md) |

当前足迹版比直接编码＋光谱更新的同预算、同损失 AE 验证 MSE 高 61.3%。两版在多个 Patch 内环节有差异。下一步先量化波段更新贡献和纹理在哪一层衰减。空间树的 AE 原生梯度相关为 0.061，作为历史细节参照。历史全量 100 轮运行的 A／B1、参数、耗时和预测见 [60 m 单空间 ViT](../pd_here_s60/native512_full13020_mae_batch32_ep100_seed17) 及 [256 维卷积分组加权＋光谱 ViT](../pd_here_s60/native512_spectral_conv256_full13020_mae_batch32_ep100_seed17)。

**60 m 单空间 ViT 的全量 25% 遮盖运行仍暂停**。13,020 TRAIN／273 VAL，93,456,982 参数，完成 97 轮／39,479 次更新，累计训练＋验证 6:00:03。第 98 轮中断，最佳第 88 轮的 A／B1 训练 MSE 为 0.00088015／0.00023873，验证 MSE 为 0.00111491／0.00071169。第 97 轮的 A／B1 验证 MSE 为 0.00112971／0.00072408。[状态](../pd_here_s60/full_native_ae_selection_seed17/s60-wholescene-spatialvit-mask25/status.json) · [曲线](../pd_here_s60/full_native_ae_selection_seed17/s60-wholescene-spatialvit-mask25/loss_curves.png) · [最佳权重](../pd_here_s60/full_native_ae_selection_seed17/s60-wholescene-spatialvit-mask25/best.pt) · [恢复断点](../pd_here_s60/full_native_ae_selection_seed17/s60-wholescene-spatialvit-mask25/last.pt) · [A 图](../pd_here_s60/full_native_ae_selection_seed17/s60-wholescene-spatialvit-mask25/best_predictions/epoch_088/A_overview.png) · [B1 图](../pd_here_s60/full_native_ae_selection_seed17/s60-wholescene-spatialvit-mask25/best_predictions/epoch_088/B1_overview.png)

更早的 R3、S60、各代 Encoder/USE、原生 QA 和任务冲突研究按原运行身份保留。需要追溯时使用 [文档归档索引](pd_here_handoff_archive/manifest.json)。

## 同源表征的冻结诊断和五轮结构短训

第 19 轮 A/B1 和第 16 轮 AE 权重在相同的 272 个 VAL 父景和原生评分支持上复评。关闭光谱残差使 A、B1、AE 的训练尺度验证 MSE 分别上升 **0.56%、2.98%、6.89%**，核心卫星的原生梯度相关绝对变化均小于 0.003。采样裁窗中，门控残差约为局部特征范数的 2.0%–2.6%。同网格且 QA 相同的两波段交换像元内容后，关门时 Patch Token 的 RMS 差异约为 10⁻⁹–10⁻⁸，开门后约为 10⁻⁵。现有光谱支路影响误差和波段身份，训练所得更新对边缘恢复的影响很小。[分波段消融](../../training-runs/pd_here/hierarchical_diagnosis_seed17/frozen/gate_summary.json) · [受控输入与裁窗](../../training-runs/pd_here/hierarchical_diagnosis_seed17/frozen/counterfactuals.json) · [分层读出与输出头容量](../../training-runs/pd_here/hierarchical_diagnosis_seed17/frozen/stages.json)

| 五轮 AE | 参数 | 训练＋验证（秒） | 第 5 轮验证 MSE | FLAIR S2／Core S2／L8／L9 梯度相关 |
| --- | ---: | ---: | ---: | --- |
| 原足迹结构 | 26,296,741 | 见原逐轮记录 | 0.00996518 | — |
| 仅缩窄全局块 | 2,263,717 | 211.26 | 0.00874566 | −0.019／0.027／0.044／0.052 |
| 层级接口，单内容状态 | 26,344,901 | 267.12 | 0.00754350 | 0.009／0.065／0.113／0.132 |
| 层级接口，多位置状态 | 26,344,901 | 268.21 | 0.00712699 | 0.145／0.158／0.203／0.235 |
| 多位置，区域光谱更新 | 26,344,901 | 258.42 | 0.00712107 | 0.145／0.157／0.200／0.232 |
| 多位置，窄全局块 | 2,434,757 | 261.54 | 0.00727598 | 0.143／0.153／0.180／0.208 |

单状态与多位置对照的 119 个初始参数张量逐项一致。仅保留各位置自己的内容后，FLAIR S2 的原生梯度相关增加 0.136，逐父景重采样的 95% 区间为 [0.118, 0.156]。Core S2、L8、L9 也有增加。区域光谱与逐像元光谱相比，四组相关差异均小于 0.004，五轮训练加验证缩短约 3.7%。多位置版本上进一步缩窄全局层显著减少参数，五轮耗时变化较小，Landsat 细节退化。正式候选因此选择多位置和区域光谱组合，使用原训练损失。所有消融使用同一个 seed17。[短训选择及配对对照](../../training-runs/pd_here/hierarchical_diagnosis_seed17/pilot_selection.json) · [CUDA 模块剖析](../../training-runs/pd_here/hierarchical_diagnosis_seed17/frozen/module_profile.json)

第六组在区域光谱结构上仅增加权重 1 的块内中心化 MSE。第五轮 Core S2、L8、L9、FLAIR S2 的块内误差分别下降约 3.6%、5.0%、6.2%、3.5%，总体验证 MSE 从 0.00712107 升至 0.00723042，训练＋验证从 258.42 秒增至 293.71 秒。梯度诊断记录了训练初始化时三项损失分别传到原生卷积的范数。正式配对和 AE 实验使用原像元 MSE＋原生梯度 MSE。[损失对照原生指标](../../training-runs/pd_here/hierarchical_diagnosis_seed17/pilots/centered/native_eval/last_epoch_005/metrics.json) · [损失梯度](../../training-runs/pd_here/hierarchical_diagnosis_seed17/pilots/centered/loss_gradients.json)

### 正式 20 轮同条件对照

候选为 **120m遮盖-多位置局部状态-局部单元光谱更新-全局1024**，共 26,344,901 个参数。配对和 AE 各使用同一 2,000 TRAIN／272 VAL、seed17、batch32 和 1,260 次更新。配对 A 保持 25% 目标遮盖，B1 保持整带隐藏。两组验证目标文件与原基线逐字节一致。

| 任务 | 候选最佳轮 | 最佳轮训练损失 | 原最佳验证 MSE | 候选最佳验证 MSE | 候选第 20 轮验证 MSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 18 | 0.00486457 | 0.00493377 | 0.00597315 | 0.00725954 |
| B1 | 18 | 0.00404636 | 0.00477361 | 0.00460338 | 0.00461441 |
| AE | 20 | 0.00279390 | 0.00371634 | 0.00304850 | 0.00304850 |

配对和 AE 的训练＋验证耗时分别为 **30:04.95** 和 **16:42.57**，端到端分别为 **31:33.26** 和 **17:55.06**。配对普通 32 景前反向预检由 2.592 秒降至 0.896 秒，AE 由 1.592 秒降至 0.326 秒，投影梯度余弦均高于 0.99999。两组预检均核验隐藏输入与梯度隔离和 AdamW 恢复。[配对预检](../../training-runs/pd_here/hierarchical_diagnosis_seed17/formal/paired/preflight.json) · [AE 预检](../../training-runs/pd_here/hierarchical_diagnosis_seed17/formal/ae/preflight.json) · [正式摘要](../../training-runs/pd_here/hierarchical_diagnosis_seed17/formal_summary.json)

固定权重原生复评中，135 个单块父景的 A MSE 为 0.004715→0.004595，137 个多块父景为 0.005149→0.007335。A 回退集中在完全遮盖地理块的场景。候选被整块遮盖的位置只接收父块级上下文，无法直接读取其他父块的细粒度状态。AE 的 FLAIR S2 中位可见位置由 1 增至 9，梯度相关由 −0.030 增至 0.161，块内中心化 MSE 从 0.001469 降至 0.000912。Core S2、L8、L9 原生梯度相关分别由 0.056／0.122／0.121 升至 0.188／0.241／0.275。三组 Core 的预测梯度 RMS 高于源图，仍有过强边缘。固定 L8 B4 的源图 QA 有效率为 100%，源图重复模板为 0.063%，预测从 79.97% 降至 78.50%，仍可见与模型网格同步的条纹。[A 固定图](../../training-runs/pd_here/hierarchical_diagnosis_seed17/fixed_A_comparison.png) · [B1 固定图](../../training-runs/pd_here/hierarchical_diagnosis_seed17/fixed_B1_comparison.png) · [AE 固定图](../../training-runs/pd_here/hierarchical_diagnosis_seed17/fixed_AE_comparison.png)

同源表征验收仍有缺口。FLAIR 裁窗匹配 R@1 为 0.328，同结构随机初始化也是 0.328。Core 三组裁窗匹配没有持续收益。排除与预训练地点相交的检查通过后，WorldCover 弱标签宏 IoU 两版均约 0.149，六类中只有森林类别有非零 IoU。现有证据支持局部重建与原生边缘改善，地物语义和视图变化下的稳定匹配仍待验证。[冻结表示探针](../../training-runs/pd_here/hierarchical_diagnosis_seed17/formal/ae/representation.json) · [阶段读出](../../training-runs/pd_here/hierarchical_diagnosis_seed17/formal/ae/readouts.json)

权重与曲线分别见 [配对实验](../../training-runs/pd_here/hierarchical_diagnosis_seed17/formal/paired) 和 [AE 实验](../../training-runs/pd_here/hierarchical_diagnosis_seed17/formal/ae)。60 m 全量遮盖实验仍处于第 97 轮暂停状态。

## 自适应整景光谱—空间 ViT 的 A/B1 子集结果

**逐波段整景卷积-自适应地理分块-块内光谱更新-跨块空间ViT** 共 170,308 个参数。使用筛选补齐的 2,000 TRAIN 与冻结 VAL 272，batch32、seed17、BF16、20 轮 1,260 更新，训练目标为原生像元 MSE＋梯度 MSE。逐样本验证目标哈希与此前配对模型一致。以下比较同时包含训练产品构成与结构变化。[模型设计](../../docs/DESIGN.md#自适应地理分块的整景光谱空间-vit) · [训练身份](../../training-runs/pd_here/native_scene_adaptive_spectral_spatial_vit_seed17/paired/identity.json) · [训练尺寸审计](../../training-runs/pd_here/native_scene_adaptive_spectral_spatial_vit_seed17/paired/training_size_audit.json)

| 任务 | 最佳轮／末轮 | 该轮训练损失 | 验证 MSE | 上一层级候选最佳验证 MSE |
| --- | ---: | ---: | ---: | ---: |
| A 空间遮盖 | 20／20 | 0.00225923 | 0.00535986 | 0.00597315 |
| B1 整带遮盖 | 20／20 | 0.00522483 | 0.01063152 | 0.00460338 |

训练＋逐轮验证耗时 32:58.12，端到端 33:57.28，训练 GPU 利用率中位数 18%。272 个 VAL 父景在 A 和 B1 均有多个可见空间状态。固定 L8 的 A 红光预测重复模板占比从上一层级候选的 46.40% 降至 0.29%，但该景梯度相关仅 0.008。B1 绝对误差明显回退，A 和 B1 的固定预测仍存在细节过平滑。[A 原生指标](../../training-runs/pd_here/native_scene_adaptive_spectral_spatial_vit_seed17/paired/native_eval_A/metrics.json) · [B1 原生指标](../../training-runs/pd_here/native_scene_adaptive_spectral_spatial_vit_seed17/paired/native_eval_B1/metrics.json) · [曲线](../../training-runs/pd_here/native_scene_adaptive_spectral_spatial_vit_seed17/paired/learning_curves.png)

[训练目录](../../training-runs/pd_here/native_scene_adaptive_spectral_spatial_vit_seed17/paired) 保存逐轮日志、最佳与末轮检查点、八条实景张量轨迹，以及 Sentinel‑2、Landsat 8、Landsat 9 和扩展来源的固定预测。60 m 全量运行继续暂停。

### 训练执行路径加速

同一 RTX 5090 上固定第 20 轮最佳权重和全部训练成员，重放一轮 2,000 景／4,000 个 A/B1 视图的前反向。兼容合批覆盖原生卷积、足迹积分、光谱与空间注意力、原生回填和损失；不兼容视图及超过合批显存预算的超大景逐景执行。重放不做优化器更新。

| 执行路径 | 前反向 | 父景／秒 | GPU 利用率中位数 | 峰值分配 |
| --- | ---: | ---: | ---: | ---: |
| 正式运行使用的逐景执行 | 93.53 秒 | 21.38 | 17% | 3.74 GiB |
| 整模型兼容合批 | 26.65 秒 | 75.06 | 24% | 3.74 GiB |

吞吐提高 3.51 倍。代表批梯度相对 L2 差异低于 0.09%，完整重放的 A、B1 平均损失绝对差分别约 0.00000017、0.00000019。正式的 20 轮结果保留原执行路径；后续训练入口会在逐景与整模型合批之间按实际预检结果选择。合批预算以像元数约束工作显存，地理块尺度仍由输入决定。[完整重放](../../training-runs/pd_here/native_scene_adaptive_spectral_spatial_vit_seed17/paired/full_epoch_acceleration.json) · [普通批、尾批及大景对照](../../training-runs/pd_here/native_scene_adaptive_spectral_spatial_vit_seed17/paired/full_batch_acceleration.json) · [训练入口](../../scripts/train_pd_here_scene_adaptive.py)

## 全空间 ViT 与原生像元读出子集对照

沿用已补齐的 2,000 TRAIN、272 VAL 与同一 A 25% / B1 整波段目标。两组均为 3,669,185 参数、batch32、seed17、20 轮和 1,260 次更新，最佳轮按 A 与 B1 验证 MSE 算术平均选择。仅两层全空间块的初始化不同，其他 40 个张量初值逐项相同。全空间块占 3,550,464 参数。官方组使用 Meta DINOv2 ViT-S/14 前两个块，全部参数微调。

| 初始化与轮次 | A 训练目标 | B1 训练目标 | A 验证 MSE | B1 验证 MSE |
|---|---:|---:|---:|---:|
| 随机，第 20 轮 best/last | 0.002540 | 0.005047 | 0.003529 | 0.008346 |
| DINOv2，第 11 轮 best | 0.003405 | 0.006957 | 0.004124 | 0.008474 |
| DINOv2，第 20 轮 last | 0.002563 | 0.004941 | 0.003581 | 0.011398 |

两张 RTX 5090 分别运行。随机与官方组各自的训练加验证耗时为 535.4 秒和 528.8 秒，含准备与预检分别为 603.3 秒和 594.7 秒。普通 32 景 A/B1 前反向从 1.653 / 1.671 秒降至 0.640 / 0.626 秒，16 景尾批从 0.660 / 0.688 秒降至 0.240 / 0.232 秒。最大单景的常驻逐景执行约为 1.29 / 1.31 秒，此样本的合批计时为 1.44 / 1.75 秒。单景测量次数有限。随机与官方组的合批损失和梯度均通过预检，正式训练显存峰值约 5.36 GiB。逐景单独复评与合批验证存在 BF16 舍入差异。[随机运行](../../training-runs/pd_here/global_native_vits_random_seed17/paired) · [官方初始化运行](../../training-runs/pd_here/global_native_vits_dinov2_seed17/paired) · [损失曲线](../../training-runs/pd_here/global_native_vits_comparison_seed17/learning_curves.png)

随机组的验证 MSE 在两个任务上都优于此前的轴向四控制值基线，Core 三类卫星的平均原生梯度相关在两个任务上均下降。B1 的 Core S2 / L8 / L9 分别为 0.0060 / 0.0052 / 0.0029，官方组分别为 0.0040 / 0.0043 / 0.0016。随机组 Core S2 A 的跨自适应块边界与块内梯度 MSE 比为 2.29，旧模型为 1.18，官方组为 2.44。固定图的坐标重复纹理明显。在独立诊断中，以每波段场景平均 Token 替换各块 Decoder 输入、保留真实坐标，两幅固定 Landsat 的 A/B1 预测梯度与原预测仍有 0.98–0.99 的相关。这为坐标读出可以复现纹理提供了证据，Encoder 信息仍需独立探针判断。此次 seed 与预算下没有观察到官方初始化的综合收益。全空间结构、宽度和读出一起变化，旧模型与新模型的差异属于整套架构对照。[逐景、边界与反事实结果](../../training-runs/pd_here/global_native_vits_comparison_seed17/comparison.json) · [A 固定图](../../training-runs/pd_here/global_native_vits_comparison_seed17/fixed_A.png) · [B1 固定图](../../training-runs/pd_here/global_native_vits_comparison_seed17/fixed_B1.png)

## 整块有序投影与 384 维直接解码

相同的 2,000 TRAIN、272 VAL、seed17、batch32、A25% / B1、20 轮和 1,260 次更新。两组参数均为 3,770,369。除全局 ViT 的两个块外，36 个初始张量逐项相同。最佳按两项验证 MSE 的均值选择。[架构](../../docs/DESIGN.md#整块有序-patch-投影与全宽读出) · [随机组](../../training-runs/pd_here/whole_patch_vits_random_seed17/paired) · [官方权重组](../../training-runs/pd_here/whole_patch_vits_dinov2_seed17/paired)

| 初始化与轮次 | A 训练目标 | B1 训练目标 | A 验证 MSE | B1 验证 MSE |
|---|---:|---:|---:|---:|
| 随机，第 16 轮 best | 0.002773 | 0.007196 | 0.003937 | 0.009454 |
| 随机，第 20 轮 last | 0.002426 | 0.005997 | 0.004473 | 0.009990 |
| DINOv2，第 16 轮 best | 0.002449 | 0.006194 | 0.004082 | 0.009211 |
| DINOv2，第 20 轮 last | 0.002346 | 0.005104 | 0.004994 | 0.015653 |

两组分别使用 RTX 5090。普通 32 景批次前反向由 1.69 / 1.75 秒降至 0.84 / 0.85 秒；16 景尾批为 0.25 秒，最大单景约 2.33 / 2.27 秒。训练加验证耗时 725.7 / 729.8 秒，含数据准备和预检耗时 785.5 / 790.3 秒，训练显存峰值约 14.8 GiB。逐景单独复评与日志的合批验证有 BF16 舍入差异。

上一版随机初始化的最佳 A / B1 为 0.003529 / 0.008346。新版同时更换整块投影与 Decoder 宽度，两者贡献未分离。在 Core S2、L8、L9 上，随机初始化新版的 B1 平均原生梯度相关分别约为 0.0157、0.0079、0.0011。固定 Landsat B1 图中，把同波段各块的解码输入替换为场景平均 Token 后，两种初始化的预测梯度仍与原预测相关 0.970–0.982。整块纹理对地物内容的响应仍弱。此结果支持继续子集诊断，全量维持暂停。[曲线](../../training-runs/pd_here/whole_patch_vits_comparison_seed17/learning_curves.png) · [A 固定图](../../training-runs/pd_here/whole_patch_vits_comparison_seed17/fixed_A.png) · [B1 固定图](../../training-runs/pd_here/whole_patch_vits_comparison_seed17/fixed_B1.png) · [逐来源与固定景对照](../../training-runs/pd_here/whole_patch_vits_comparison_seed17/comparison.json)

## 冻结 Encoder 的等形状 Decoder 对照

冻结整块投影随机初始化组第 16 轮的 Encoder，限定真实地理边界与原生网格精确对齐、同时为 16 行和 16 列的地理块。完整父景继续参与编码，单波段的整景空间序列保留在 Decoder 输入。全部训练轮次固定 seed17、曝光序号 0 的 A25% 与 B1 整波段掩码。精确形状筛选后 A 的 TRAIN / VAL 为 1,282 / 99 景，B1 为 668 / 82 景；VAL 分别含 667,009 / 735,706 个评分像元。每景先平均波段 MSE，再平均父景。固定图优先沿用此前父景，B1 的 Core S2 原固定景缺符合形状的目标波段，按固定规则替换。[评分支持与传感器分层](../../training-runs/pd_here/frozen_decoder_patch16_seed17/support.json)

三个 Decoder 从头训练 20 轮，各 4,720 次更新。线性与 MAE 式模型的 384→256 整块输出头初值相同。MAE 式 Decoder 在完整的同波段场景序列中增加一层 384 维、6 头自注意力和宽度 1536 的 FFN，沿用 Encoder 中已有的位置和具有可见证据的隐藏波段查询。该实验考查冻结表征的读出，单 seed。原端到端坐标权重作为额外的同支持复评参照。

| 读出 | 最佳轮 | A / B1 训练目标 | A / B1 验证 MSE | A / B1 原生梯度相关 | 训练参数 | 20 轮训练与验证 |
|---|---:|---|---|---|---:|---:|
| 原端到端坐标头复评 | — | — | 0.001727 / 0.011803 | 0.0051 / 0.0029 | — | — |
| 重新训练坐标头 | 20 | 0.002603 / 0.005572 | 0.002692 / 0.011817 | 0.0084 / 0.0080 | 5,761 | 27.9 s |
| 整块线性头 | 19 | 0.003080 / 0.005956 | 0.003089 / 0.012868 | 0.0036 / 0.0062 | 98,560 | 16.3 s |
| 一层 MAE 式 Decoder | 17 | 0.002519 / 0.004618 | 0.001929 / 0.005779 | −0.0049 / 0.0021 | 1,873,024 | 26.4 s |

MAE 式 Decoder 的 B1 总 MSE 下降，逐景逐波段去均值后的 MSE 为 0.001216，整块线性头为 0.001173。对同一最佳 MAE 式权重，仅在推理时让每个 Token 只能关注自己，A / B1 变为 0.002699 / 0.005768，说明解码阶段的跨块读取主要影响本面板的 A。所有训练臂的边缘相关都接近零。固定目标和匹配形状的选择限制了指标外推范围。两个阶段的开销分开记录：冻结特征只需计算一次，在两张 RTX 5090 上训练前分别实测兼容合批，普通 30 条波段序列含前反向及损失从约 75–147 ms 降至 2.4–3.8 ms。所有比较使用相同 Token、合法像元与邻接边。[逐任务、逐来源及对角注意力复评](../../training-runs/pd_here/frozen_decoder_patch16_seed17/comparison.json) · [曲线](../../training-runs/pd_here/frozen_decoder_patch16_seed17/learning_curves.png) · [A 固定图](../../training-runs/pd_here/frozen_decoder_patch16_seed17/fixed_A_qa.png) · [B1 固定图](../../training-runs/pd_here/frozen_decoder_patch16_seed17/fixed_B1_qa.png)

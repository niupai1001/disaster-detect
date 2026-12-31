# 数据来源、准入与评价支持

## Joint v11 辐射产品记录

格式 11 从原始 train/val 重建十份分区。每个通道独立记录基础物理量、辐射参照、大气处理、BRDF 归一化、波段调整与目标响应。未知字段保留 unknown。处理状态只参与审计，不进入神经相位。S2Hand 为 L1C，MADOS 为 Rayleigh 校正，HLS S30 保留 MSI 实测族曲线与 30 m 网格，并记录 OLI-like 调整。DN 不继承同平台其他通道的定标语义。

`census.json` 的 processing 按平台、物理量和状态统计通道观测数。评分卡按任务与分区记录同物理量下完整状态匹配的训练通道数和各字段单独支持数，未知字段的支持数为 null。完整状态匹配要求所有字段一致，不能将某一处理步骤的训练支持解释为完整产品已见。

## Stage 79 的观测输入与监督范围

本次保留 `outputs/pd_here_s60/stage79_v2/manifest.json` 内已登记的 3,000 个训练位置，以及独立的拟合和保留区域。EO-30K 的全量设计不能直接作为本次训练样本数。清单沿用原有筛选与配准，不重新裁片或替换数据。`pd_here_stage79_v2.data.Inputs` 仍负责存储格式、QA 与单位解码，新的 `data.py` 负责模型变换和可见掩膜，旧统计表不再参与。每个位置选一幅源图、最多两个目标。单景组和联合组共享源图抽样与遮挡。

### Joint v10 的通道血缘

训练与验证都由 `descriptors.py` 按名称装配。平台优先使用父产品标识。35 条载荷标为 L8_OLI 的记录有 LC09 父产品，曲线绑定按 LC09 处理，冻结配对清单保持原样。六波段 OLI 取 B2 至 B7，七波段包含 B1。四波段 S2 按旧归档读取器的蓝、绿、红、近红外顺序映射。九波段 opt_s 按各条缓存中的工作簿列名识别，存在两种存储顺序。无法从观测标识确认 S2 平台时使用 A/B 实测均值。

NAIP 两类训练归档的读取器分别在 Stage 76 的 OPT 表与 Stage 68 的配对读取逻辑中声明红、绿、蓝、近红外顺序（660、550、480、830 nm），NPZ 本身没有逐通道标签。按这一已有顺序对齐 Chesapeake 命名数据集，统一名义中心 665、560、490、842 nm 和带宽 60、60、65、115 nm，原生 1 m，维持 DN 语义。SpaceNet MS 缓存仅含 data、bbox，TreeSatAI 抽查影像无通道说明且第四通道标为 alpha，无法确认近红外，均保留未知波长。

HLS 文件名需有 S30 或 L30 标识。S30 采用 S2 家族实测均值及 30 m 产品支持。MADOS 根据 11 个文件的波长组合识别平台，绑定 rhorc 后按名称排除 B01。Sen1Floods11 按 GeoTIFF 通道说明识别。仅 train/val 缓存保存每景平台与布局。Stage 68 的 s2_hls 旧配对分支沿用旧规格，不适用于本版 HLS 验证，Joint 直接从分区读取器装配。

### 数据字段

| 来源 | 单位与约定 | 缺失处理 |
| --- | --- | --- |
| `View.x`、`View.q` | 通道、高、宽。保留定标值和逐像元有效性。预训练使用居中的正方形裁片，边长最多 224 | 空支持记录进 `availability.json`，不把无效值当作真实零值 |
| `Band.physics` | 中心与带宽用 µm，实测 SRF 节点为波长、零、响应值、积分步长。PSF 节点为横纵偏移、响应值、面积权重 | 仅 `observed` 样本进入曲线求积。名义中心、带宽、PSF 尺度分别存储 |
| `Band.quantity`、收发极化 | 区分反射率、辐亮度、线性散射功率、反演温度和未定标数字量。SAR 载波波长统一用 µm | 缺失状态保留。地表温度产品没有等效的单通道实测 SRF |
| `native_bands`、`gsd`、`native`、`pitch` | 逐通道原生尺度优先，其次为文档提供的 GSD、视图原生尺度。`pitch` 是当前输入网格。单位 m | 工作网格不替代 PSF。下游整幅缩放至 224 后按实际覆盖宽高更新网格间距 |
| `View.date`、`window_days` | ISO 获取日期或产品参考日期，合成窗长用 d | 时间缺失单独标识，禁止把参考日解释成每个像元的真实过境日 |
| 可选 `temporal_samples` | 每行含相对参考日的时间偏移和非负质量 | 只有 `temporal_response=uniform_centered` 且窗口长度为正时执行均匀窗积分 |
| 可选 `joint_response` | 按通道原始索引登记，行格式为 `[wavelength_um, x_m, y_m, day_offset, mass]` | 若有联合节点则直接积分，不重复使用独立时间权重。无联合样本时仅可检验乘积近似 |
| 可选几何 | `incidence_deg`、观测和太阳天顶角及方位角，单位为度 | 未知标志与真实 0° 分开 |

`census.json` 的 `coverage` 按载荷给出时间、实测曲线、名义中心和联合节点的可用量。覆盖量按实际记录计数。某项实现即使通过合成测试，只要实际覆盖为零，就不能在论文中宣称已从该项得益。

### 数值与掩蔽

单景输入与重建共用 $f(x)=\operatorname{asinh}((x-o)/s)-\operatorname{asinh}((r-o)/s)$。$(r,s,o)$ 为参考值、软尺度和偏移。反射率和 TOA 反射率采用 $(0.10,0.02,0)$，线性散射功率采用 $(0.10,0.01,0)$，地表温度采用 $(300,20,300)$ K，辐亮度采用读取器统一单位下的 $(50,10,0)$。这些是可复核的实验取值，并非由量纲唯一推导的物理常数，不能保证任意地区的像元均值为零。变换在暗目标附近保留较高斜率。未定标 DN 只按本景可见值的中位数和第 16、84 百分位差的一半缩放，退化分布依次回退到标准差和单位尺度。DN 可参加单景学习，有空间支持时可提供教师目标，不作定标物理量的目标。

有多个通道时，等概率选择遮挡整波段或部分空间区域。整波段遮挡从有效通道随机抽取，遵守既有三通道盲测约束。空间遮挡在有观测的 16 × 16 像元区域内随机选半数，只有一个区域时改用像元子集。只有一个有效样本且无法形成自监督时拒绝构造该训练样本。所有模式均由源标识和步数确定掩蔽，目标选择不参与。

### 跨观测匹配与独立性

原数据读取器提供同中心、轴对齐的局部地面坐标。不同产品保持自己的网格和裁片范围，不能把未经配准的任意两景直接交给匹配函数。地面单元步长不小于清单登记的匹配尺度和参与观测的有效尺度。两侧 QA 共同有效面积达到单元的 80% 且遮挡后仍有可见源信息才计算误差。潜在预测另行检查目标 C2、C3 的真实地面支持，源特征网格更粗时跳过对应层。值监督可用时仍保留。`ledger` 分别记录各类监督的边数及有效单元数。

不同载荷的近同期观测要求间隔和窗口均不大于 7 d，同载荷时序允许更长间隔，沿用最长 16 d 的产品窗口限制。S2 MSI 与 Landsat TIRS、MODIS 43A4 与 S1 SAR、OLCI EFR 与 VIIRS LST 按原清单双向保留。L8 OLI 与 TIRS、L9 OLI2 与 TIRS2 的同日配对另列 `landsat`，可在训练时整体剔除。约 36.9% 为此前审计中的比例，重构后必须用实际 `near_landsat / near` 及训练日志中的方向计数复核。跨星热产品另列，不能仅凭跨星认定其处理链完全独立。

### v10 时间与分区契约

沿用 v6–v9 时间与划分规则，所有分区按版本 10 从原始 train/val 重建并写入 `stage79_joint_v10`，严格拒载 v5–v9 旧产物。极化辅助分支保持收发任一端具非零 Stokes 坐标即激活（`any(tx[:3]) or any(rx[:3])`）。光谱、空间与时间的积分节点保持原样。清查仍为 19,381 条合法边，覆盖 1,769 个训练站。

冻结清单的定量候选保留方向与网格。日期冲突、缺日期和未知窗不进入有时间限制的配对。默认浮点零无法证明瞬时曝光。index.json 保存原始日期、父产品解析值、冲突与方向差异。时间合成参考日不解释为过境日。反演 LST 的上游波长仅用于追踪。逐通道原生尺度在切目标之前解析，保留横纵分量，方格面积匹配以较大原生边长设下限。

验证仅请求 train、val。S1/S2 按官方事件 CSV，MADOS 按 ROI 清单，HLS 按训练区既有划分，Chesapeake 取重新构建的训练区和独立 valid HDF5。各 split 在 partitions 目录单独保存输入文件哈希。Gate 不读取旧混合张量缓存。正式测试调用保留原有默认读取方式。登记缺失时使用同物理量训练嵌入均值，无同量纲记录时退回全词表均值。闭集仅报告所有通道都唯一匹配的配置。

### 本地资产

真实数据入口仍需原服务器的 `LOCALAPPDATA/pd_here_mmap`、Stage 6/65/75/76 的历史清单和观测缓存、光学注册脚本 `evaluate_retrieval_300` 及其依赖。官方评测沿用 `eval_pd_here_stage68` 和 `eval_pd_here_stage74` 的波段映射，使用 PANGAEA、Chesapeake 和 Sen1Floods11 本地数据。`weights/pd_here_s60/swin_base_patch4_window7_224_22k/official.pth` 须通过已登记的 SHA-256 校验。`environment` 提供关键依赖清单，完整可用性仍以真实读取和预检为准。独立推理不读取这些训练资产。

## 原生 QA 40% 版本

在任何重采样和遮盖前，每个输入波段分别检验 `5 × 原生 QA 有效像元数 ≥ 2 × 原生窗口像元数`。任一波段低于门槛即替换整景。全量按旧版各来源、传感器和 TRAIN／VAL 原名额补齐，子集从同划分全量内按原配额选取。优先保留原合格成员和已有同源库存，缺额另行采集。Aqua 的七个波段均参与检验。按原生 QA 搜寻可用窗口会改变云量及有效观测分布，跨版本评价应列出共同验证成员。

已替换全量 4,139 TRAIN／105 VAL、嵌套子集 499 TRAIN／52 VAL。全量 30,000／811 与子集 3,500／408 均已验收。与各自上一版直接配对的验证成员分别为 706 景、356 景，沿用相同 A 遮盖及评分像元。旧 273／272 景共同面板分别保留 264／263 景。新实验在多卫星训练入口加 `--native-qa40`。全量验收（本地 `../outputs/pd_here_s60/full30000_native_seed17_qa40/DATA_READY.json`） · 子集验收（本地 `../outputs/pd_here_s60/subset3500_multisat_seed17_qa40/DATA_READY.json`） · 全量替换明细（本地 `../outputs/pd_here_s60/full30000_native_seed17_qa40/replacements.json`）

### 8×8 与 16×16 的共同评分支持

8×8 单尺度参照和随机四尺度沿用 QA40 子集冻结的 408 景、原 8×8 遮盖和六项波段物理资料。在 56×56 的四尺度入口，先隐藏同一 8×8 目标中的四个 4×4 子块，然后编码可见观测。16×16 组沿用成员、QA、224×224 网格和 A25%，按 16×16 重新抽取整块。全有效景从 196 个位置中隐藏 49 个，各波段共享这 49 个位置。

配对评价以 16×16 组的隐藏区域为准，把每个隐藏位置映射至 8×8 对照中对应的四个子块，两组均按隐藏 16×16 块内 QA 有效像元求 MSE，再按块、按父景等权汇总。各自训练曲线保留原遮盖定义。408 景遮盖已逐景从 8×8 QA 网格独立核对。16×16 逐景遮盖（本地 `../training-runs/pd_here/global_random_and_patch16_qa40_subset80_seed17/patch16_validation_targets.json`） · 共同支持复评入口（本地 `../scripts/report_pd_here_six_native_trials.py`）

## 逐波段 QA 门槛引入前的子集 3,500 TRAIN／408 VAL

以已验收的 30,000 个训练父景为母集，按实际卫星用最大余数法分配 3,500 个名额。平台未注明的 S2 与 SPOT 6/7 各自成组。每组优先保留已抽到的父景，按产品占比分配余下名额。此前 3,000 个训练父景保留 2,999 个。全量中能确认是 SPOT 6 的只有 4 景，对应 0.47 个子集名额，本次取整为 0；SPOT 7 有 1 景，平台未区分的 SPOT 6/7 有 21 景。验证沿用同一 408 景和固定遮盖，其中包含全部共同 272 景。各卫星全量与子集配额（本地 `../outputs/pd_here_s60/subset3500_multisat_seed17/dataset.json`） · 冻结成员（本地 `../outputs/pd_here_s60/subset3500_multisat_seed17/members.json`） · 固定遮盖（本地 `../outputs/pd_here_s60/subset3500_multisat_seed17/token_targets.json`）

## 多卫星扩充前的 3,000 TRAIN／408 VAL 原生足迹试排

从取消尺寸过滤前的 2,000 个 TRAIN 和共同 272 个 VAL 出发，按产品与产品内卫星构成分别放大 1.5 倍，seed17。整数配额按最大余数分配，优先保留同来源旧成员。TRAIN 中保留尺寸过滤版 1,977 景，其余 23 个 Core S2 名额随原来源配比恢复而调整。FLAIR-HUB S2 为 656 TRAIN／201 VAL。408 景的前 272 景复用历史成员、QA、尺度和固定遮盖，新增 136 景来自原发布验证角色。TRAIN、VAL 和封存 TEST 成员按发布角色隔离。

本版从已发布光学数据读取原生父景，取消 30×30 尺寸、训练窗重切、子集阶段的 SpaceNet 最低覆盖比和 A/B1 同时合格的筛选。保留逐像元 QA 及实际任务有效目标。所有 3,408 景均在 A 入口读取并核验，原 272 景的固定掩码与参与评分的像元数逐景一致。物理目录仍为补充版。FLAIR-HUB S2 自本版起衡量同产品留出验证表现。成员（本地 `../outputs/pd_here_s60/subset3000_native_seed17/members.json`） · 408 景掩码（本地 `../outputs/pd_here_s60/subset3000_native_seed17/token_targets.json`）

历史全量 A25% 整 Token 的三组 300 轮实验均使用既有 224 网格全量发布，10,099 TRAIN／273 VAL。每父景按相同 seed、曝光轮次和有效空间位置采样；273 景包含子集全部 272 景。训练父景沿用 30×30 尺寸过滤、QA 与重切规则。传感器和产品域的两侧计数随清单冻结。成员和覆盖（本地 `../outputs/pd_here_s60/input224_full_recut_seed17/members.json`）

## 全量扩充至 30,000 TRAIN／811 VAL

扩容优先加入新的光学卫星与产品。全量保留旧 273 个验证父景，新子集保留旧 272 个共同验证父景。两个规模均取消尺寸下限与重切要求，逐波段 QA、定标、采集身份、地理隔离和实际 A 遮盖支持随成员核验。EnMAP 保留作未见产品测试。30,000 指训练父景数，验证另计。

四个新增平台各占 1,500 个全量训练名额；验证中 Landsat 5、7 各 41 景，Terra、Aqua 各 40 景。四个平台在 3,000 景试排子集中各占 150 TRAIN／20 VAL，在正式 3,500 景子集中各占 175 TRAIN／20 VAL。原产品在其余名额按取消尺寸过滤前的来源与平台比例分配。FLAIR-HUB S2 占全量 5,377 TRAIN／318 VAL、3,000 景试排子集 525 TRAIN／162 VAL。全量各产品配额（本地 `../outputs/pd_here_s60/full30000_native_seed17/dataset.json`） · 子集各产品配额（本地 `../outputs/pd_here_s60/subset3000_multisat_seed17/dataset.json`）

全量保留旧训练 9,997／10,099 景。另 102 景触及下游留出区域的地理缓冲区，按原产品配额替换。逐景 A 读取另发现 39 个训练候选的有效空间位置少于两个，已由 39 个同产品候选补足；该检查在 QA 和 224 网格投影后执行。历史 273 个验证父景全部保留。地理冲突明细（本地 `../outputs/pd_here_s60/full30000_native_seed17/historical_train_exclusions.json`） · A 任务有效位置不足的候选（本地 `../outputs/pd_here_s60/full30000_native_seed17/invalid_a.json`）

| 产品 | 影像、描述器和质量 |
| --- | --- |
| USGS Landsat 5 TM、Landsat 7 ETM+ Collection 2 L2 SR | 6 个 30 m 反射率波段，按产品元数据的尺度和偏置转为反射率，两星分别读取 USGS 的逐波段实测 SRF，并据此计算中心及半高全宽。逐波段检查饱和，移除填充、云、阴影、雪及缺行像元。平台选择参考 SSL4EO-L，自 USGS 产品独立采样。[论文](https://arxiv.org/abs/2306.09424) · [USGS QA](https://www.usgs.gov/landsat-missions/landsat-collection-2-quality-assessment-bands) |
| Terra MOD09A1.061、Aqua MYD09A1.061 | 7 波段八日合成反射率，分别登记平台和合成时段。按 QA 状态与逐波段质量位取有效像元。波段 1、2 的仪器采样为 250 m，波段 3–7 为 500 m，另存合成产品实际仿射与网格。从 NASA 的 Terra、Aqua 各自逐探测器响应计算波段平均 SRF、响应加权中心及半高全宽。Terra 另有发射前 Nyquist 频率处的沿扫与跨扫 MTF。[NASA 产品](https://modarch.gsfc.nasa.gov/data/dataprod/mod09.php) · [波段与质量位](https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MOD09A1) |

### 多卫星六项物理信息

六项按实际读取的场景波段统计。同一仪器在多景中的同一波段分别计数。中心波长取 SRF 的响应加权中心，带宽取半高全宽；技术资料推导出的值计作估计。BigEarthNet-L 按发布论文绑定到 Landsat 8 OLI。FLAIR-HUB S2、平台未指明的 S2 配准通道用 S2A/B 等权系列参考。VENµS 回归匹配到 MSI 的通道保留目标中心和带宽估计；有效 SRF 取决于原回归过程。Landsat 5 空间响应来自 TM 发射前资料，PSF 宽度为高斯近似。Terra 的 MTF 为仪器 Nyquist 处两轴测量。92 条响应与来源（本地 `../data/physics/multisat_v1/catalog.json`） · [USGS 光谱资料](https://landsat.usgs.gov/spectral-characteristics-viewer) · [NASA MODIS 标定](https://mcst.gsfc.nasa.gov/calibration/parameters)

| 场景波段 | 波段数 | 中心波长 | 带宽 | SRF | 原生 GSD | PSF | MTF | 六项齐全 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 全量 TRAIN | 252,494 | 252,494 | 252,494 | 250,828 | 252,494 | 212,541 | 223,041 | 212,541 |
| 全量 VAL | 6,817 | 6,817 | 6,817 | 6,782 | 6,817 | 5,748 | 6,028 | 5,748 |
| 子集 TRAIN | 29,460 | 29,460 | 29,460 | 29,264 | 29,460 | 24,805 | 26,030 | 24,805 |
| 子集 VAL | 3,438 | 3,438 | 3,438 | 3,424 | 3,438 | 2,924 | 3,064 | 2,924 |

所有波段六项齐全的父景占全量 23,994／30,000 TRAIN、649／811 VAL，子集为 2,800／3,500 TRAIN、330／408 VAL。训练中 150,801 个场景波段的 SRF 标为 observed，100,027 个标为 estimated；全部 PSF 均标为 estimated。训练及验证缺 SRF 的分别为 1,666 与 35 个场景波段。各字段逐卫星的来源状态可独立复核。分项覆盖（本地 `../outputs/pd_here_s60/full30000_native_seed17/descriptor_coverage.json`）

候选槽位有两项在全量 259,311 个场景波段上都可取得。第一项是产品网格的横纵间距，单位为米，可直接输入权重生成器；现有模型已在生成 Patch 权重之后，把这两个数用作 Token 的附加波段条件。第二项是辐射量及处理类型，用跨卫星共用的类别区分存储 DN、地表反射率、经 BRDF 校正或跨传感器回归的反射率等。两项均来自几何或产品元数据。另收录 Terra、Aqua 共 14 个波段的 NASA C7 波段太阳辐照度作为候选参考；本轮 C6.1 反射率模型使用原六项。

## 当前基线的数据范围

既有基线结果使用冻结的 2,000 景 TRAIN、272 景 VAL，seed17。30×30 下限按训练父景的最细产品网格判定，验证保留小图。原生 QA 有效像元按足迹对齐到 224 网格，在有效空间 Token 上共同遮盖各波段，只评价遮盖 Patch 中 QA 有效的波段像元。[成员](../reports/pd_here_s60/token_mae25/patch8_tokenMAE25_Aonly_spectral1_subset50_seed17/token_A/members.json) · [验证遮盖索引](../reports/pd_here_s60/token_mae25/patch8_tokenMAE25_Aonly_comparison_seed17/token_targets.json)

冻结读出逐景核对登记的隐藏索引和有效像元数。共享层含任何与可见 Token 有交叠的原生足迹，独立层的交叠面积为零。独立近区还要求同波段 5×5 窗内有可见 QA 像元。两端均落在同一评价层的水平、垂直相邻目标用于梯度相关。块内中心化 MSE 先在每个 8×8 块、波段和所选支持内去掉残差均值，再按支持像元平均。分层指标先波段等权、再父景等权；没有可定义梯度相关的项跳过。整体 MSE 沿用隐藏 Patch 和父景等权。逐景分层（本地 `../training-runs/pd_here/patch8_tokenMAE25_frozen_aligned_edge_seed17/regions.csv`）

### S2 空间响应补充发布 v1

两版使用相同父景、重切、像元、QA 和遮盖。原版全量与补充版全量的独立 A 训练用于衡量增加物理信息的影响。原版的冻结空间层 × 频率目标四组沿用原版三项已有对照；A＋B1 梯度配权与等权对照共用补充版 A 的第 110 轮起点。各组数据身份见数据集登记（本地 `../configs/pd_here_s60/viewer_datasets.json`）。

新全量 A 与后续 B1 子集从同一份补充目录读取元数据。Core S2 的父景和波段通过冻结索引匹配 S2A、S2B、S2C 各自的 MSI 波段。按官方 L1B 33×33 PSF 的中心和五倍采样率换算为米，保留源矩阵的带符号系数，归一化后沿矩阵两轴计算二阶中心矩，开方得到两个 PSF 宽度。MTF 取同一矩阵两个轴向投影的归一化傅里叶幅值，每轴从零到该波段原生 Nyquist 频率采样九点。方向使用仪器坐标。两项均标记为 estimated，表示仪器级响应。产品处理链和 224 网格重采样还会影响最终像元。原始 ZIP 和哈希随目录保存。目录与源文件（本地 `../data/physics/s2_spatial_v1/catalog.json`） · [Copernicus 仪器定义](https://sentiwiki.copernicus.eu/web/s2-mission)

Core Sentinel‑2 的 GSD 按源波段读取。B02、B03、B04、B08 为 10 m，B05、B06、B07、B8A、B11、B12 为 20 m。例如验证景 `obs_4c3b7741f9d3d5317b1bf54d` 覆盖 1,280 m × 1,280 m。两组原图分别为 128×128 和 64×64，对齐到 224×224 后公共网格间距约为 5.71 m。描述器仍按波段读 10 m 或 20 m，每个波段的全部 Patch 共用该值。单个输入格的原生像元编号和面积重采样权重未作为 Patch 通道输入。[源波段 GSD](../src/encoder_v4/expansion.py) · 网格对齐（本地 `../src/pd_here_s60/input224_joint.py`）

从实际训练读取路径复核，六项字段都可用的父景和场景波段如下。新增记录来自 Core S2，全量 5,340 TRAIN／40 VAL，子集 1,265 TRAIN／40 VAL。逐景核对（本地 `../training-runs/pd_here/patch8_tokenMAE25_descriptor_coverage_seed17_s2_spatial_v1/parents.csv`） · 分层汇总（本地 `../training-runs/pd_here/patch8_tokenMAE25_descriptor_coverage_seed17_s2_spatial_v1/coverage.csv`）

| 集合 | 全部波段完整的父景 | 完整的场景波段 |
|---|---:|---:|
| 全量 TRAIN | 7,384 / 10,099 | 67,708 / 86,636 |
| 全量 VAL | 83 / 273 | 701 / 2,425 |
| 子集 TRAIN | 1,579 / 2,000 | 14,848 / 17,789 |
| 子集 VAL | 83 / 272 | 701 / 2,417 |

### 原发布的描述器六项输入覆盖

完整指同一个父景的同一波段同时具有中心波长、带宽、SRF、GSD、PSF、MTF 六项数值（有效摘要或曲线），状态为 observed 或 estimated。全景完整要求该景所有输入波段均完整。计数单位为父景、父景×波段；同一传感器在不同景重复计数。通过训练数据读取路径逐景提取实际输入，各字段边际计数已与对应训练日志交叉核对。

| 集合 | 全部波段完整的父景 | 完整的场景波段 |
|---|---:|---:|
| 当前基线子集 TRAIN | 314 / 2,000（15.70%） | 2,198 / 17,789（12.36%） |
| 当前基线子集 VAL | 43 / 272（15.81%） | 301 / 2,417（12.45%） |
| 冻结全量 TRAIN | 2,044 / 10,099（20.24%） | 14,308 / 86,636（16.52%） |
| 冻结全量 VAL | 43 / 273（15.75%） | 301 / 2,425（12.41%） |

以上完整记录全部为 Core Landsat 8 OLI，每景 7 个波段；本批中“至少一波段完整”的景数与“全景完整”相同。若要求六项都标记为 observed，则上述四组均为 0。L8 的 SRF 为观测曲线，中心波长、带宽由曲线计算；二维 PSF 和 MTF 由官方线扩散测量重建并标为 estimated。逐景记录（本地 `../training-runs/pd_here/patch8_tokenMAE25_descriptor_coverage_seed17/parents.csv`） · 按产品与卫星统计（本地 `../training-runs/pd_here/patch8_tokenMAE25_descriptor_coverage_seed17/coverage.csv`） · [USGS OLI 空间响应测量](https://www.usgs.gov/landsat-missions/spatial-performance-landsat-8-instruments)

### 可补充的物理信息

| 数据 | 当前缺口与可用来源 |
|---|---|
| Sentinel‑2A/B/C MSI | Core 已在空间响应 v1 中按平台补齐。FLAIR-HUB S2 的 134 个 VAL 父景仍需核实平台、原产品和波段映射。[传感器和产品文档](https://sentiwiki.copernicus.eu/web/s2-documents) |
| VENµS | SEN2VENUS 的 VENµS 分支目前 129 TRAIN／2 VAL 景六项均缺。CESBIO 提供 B1–B12 的波长与响应数表，可建立源 SRF 并计算中心波长、带宽。当前产品含光谱拟合波段，须按实际混合系数和重采样处理建立有效响应。[CESBIO 实测资料与曲线下载](https://www.cesbio.cnrs.fr/multitemp/ven%C2%B5s-characteristics/) |
| SPOT 6/7 | 已识别平台的 WorldStrat 产品目前只有中心波长。Airbus 手册含光谱响应、成像与恢复后 MTF 的区别；按平台、波段、处理级别核对后可计入对应字段。FLAIR SPOT 未区分 6/7，不能直接指定其中一台的参数。[Airbus SPOT 图像用户手册](https://storage.googleapis.com/p-ssp-iep-prod-8ff-strapi-uploads/SPOT_User_Guide_2021_09_low2_d145a2a31b/SPOT_User_Guide_2021_09_low2_d145a2a31b.pdf) |
| WorldView‑2/3、GeoEye‑1、QuickBird‑2 | 可从原始影像元数据核实波段、采样间距与厂家 effectiveBandwidth。其定义需和项目按半高宽定义的带宽对齐，适合优先追溯逐波段响应曲线。融合、正射和重采样产品分别登记处理方式。[DigitalGlobe 星座定标说明](https://csda-maxar-pdfs.s3.amazonaws.com/ABSRADCAL_FLEET_2016v0_Rel20170606.pdf) |
| Landsat 9 OLI‑2 | Core L9 的 524 TRAIN／10 VAL 景已有四项，缺 PSF、MTF。OLI‑2 已发布空间性能测量，所核实的边缘斜率指标不足以唯一还原逐波段二维 PSF。L8 的空间响应仅用于 OLI。[NASA OLI‑2 发射前表征](https://ntrs.nasa.gov/api/citations/20205007874/downloads/08898362_002.pdf) |

候选资料未写回冻结数据发布。BigEarthNet‑L 的 1,753 TRAIN／36 VAL 景未解析到具体 Landsat 平台，需先追溯源产品。图像展示中的产品像元间距与描述器读取的原生 GSD 分开记录；已重采样产品可能只具备前者。


16×16 组复用相同的 224 像元网格、QA 和 2,000 TRAIN／272 VAL 冻结成员。其 272 景验证遮盖覆盖 28,832,299 个有效波段像元。8×8 对照在同一 16×16 隐藏区域内屏蔽所有有效子块；两组共同评分范围中，9,608,627 个像元的原生足迹独立，19,223,672 个与可见区域共享。分层中心化误差统一在 16×16 目标块内计算，和常规 8×8 掩码的分母及块内中心化支持不同。共同支持及逐景结果（本地 `../training-runs/pd_here/patch8_tokenMAE25_Aonly_spectral2_subset50_seed17_patch16/token_A/comparison/regions.csv`）

## 224×224 全量 A／B1

全量比较冻结 10,099 景 TRAIN、273 景 VAL。既有全量候选中，2,917 景的最细产品网格至少一边小于 30 像元，另 4 景 SpaceNet 3 未通过原有边缘填充 QA 规则。训练集有 5,914 景从同一来源重切，4,161 景保留原始范围，24 景缺少同采集连续训练覆盖而保留原窗。子集的 2,000 个父景都在全量 TRAIN 中。

按仪器计，TRAIN 有 Sentinel‑2 MSI 5,489 景、Landsat 8 OLI 2,044 景、Landsat 9 OLI‑2 525 景、未细分平台的 Landsat OLI 1,753 景。其余为 VENµS、SPOT、WorldView、QuickBird、GeoEye。全量 VAL 沿用 272 景子集验证的原位置、范围与 QA，A 和 B1 共 544 个目标掩码的 SHA‑256 均逐项复核；额外的 1 景 fMoW WorldView‑2 提供 138,520 个 A 目标像元和 68,905 个 B1 目标像元。成员、排除原因及传感器与产品构成（本地 `../outputs/pd_here_s60/input224_full_recut_seed17/members.json`） · 重切清单（本地 `../outputs/pd_here_s60/input224_full_recut_seed17/dataset.json`） · 验证目标（本地 `../outputs/pd_here_s60/input224_full_recut_seed17/validation_targets.json`）

四通道 Swin-T 实验沿用 224 两组的成员和训练窗。各产品取蓝、绿、红、近红外；VENuS 采用发布中对应的拟合波段，宽近红外 Sentinel‑2 采用 B08。不同传感器仍有响应差异。四波段原生 QA 决定 A 的面积支持和 B1 合格候选。B1 在 272 景验证中保留了 137 景的历史隐藏波段，另 135 景按共同集合重选；训练在合格共同波段内轮换。旧权重和新权重的四通道复评均核对相同目标掩码哈希。波段对照（本地 `../training-runs/pd_here/swin_t_common4_continuous_seed17/paired/band_mapping.json`） · 原生验证目标（本地 `../training-runs/pd_here/swin_t_common4_continuous_seed17/paired/validation_targets.json`）

## 224×224 两组共用的训练窗

沿用随机初始化 GSD12 实验的 2,000 个 TRAIN 父景。1,323 景的原最细波段为 128×128，其中 Core Sentinel‑2 的 1,131 景、Core Landsat 8 的 91 景、Core Landsat 9 的 80 景均从同一采集的父产品重切。SEN2VENµS 的 19 景可由同日期、同波段配置、同原生网格的相邻 TRAIN 切片覆盖。另有 2 景缺少连续覆盖，保留原范围。其余 677 景用原范围。重切保留原窗中心像元的值和 QA，检查新足迹与验证、测试区域的交叠。两组对全部输入按可见面积映射到 224×224。

验证沿用固定 272 景原始地理范围、原生 QA 和 A/B1 目标，以便和原实验逐像元复评。各来源重切、保留数和缓存摘要见两组共用清单（本地 `../outputs/pd_here_s60/input224_recut_seed17/dataset.json`）。Core 取窗（本地 `../scripts/prepare_pd_here_224_windows.py`） · 连续切片覆盖核查（本地 `../scripts/complete_pd_here_224_windows.py`）

## 历史 120 m 足迹实验的冻结子集

120 m 足迹基线的 A/B1 和无遮盖 AE 共用 **2,000 个 TRAIN 父观测与 272 个开发 VAL 父观测**。`data_split()` 从质量筛查后的 275 景候选 VAL 中取与既有 60 m 实验可评分成员的交集。实验身份记录两个候选清单和最终成员的 SHA-256。TEST 与 TEST_EXT 保持隔离，开发选择使用 VAL。成员绑定（本地 `../scripts/train_pd_here_query_gsd6.py`） · [TRAIN 候选](../outputs/pd_here_s60/sensor_gsd_validation_seed17/coverage_qc_revision/screened_train2000_candidate.json) · [VAL 候选](../outputs/pd_here_s60/sensor_gsd_validation_seed17/coverage_qc_revision/screened_val275_candidate.json)

下表为实际 272 景预测的卫星和产品构成。相同卫星不同产品分别保留物理域和实际输入网格。GSD 值按发布登记，单景以其仿射和几何记录为准。卫星与产品清单（本地 `../outputs/pd_here_s60/sensor_gsd_validation_seed17/coverage_qc_revision/satellite_inventory.csv`） · 实际验证分层与有效数（本地 `../training-runs/pd_here/patch120_footprint_spectral_ae20_seed17/ae/native_eval/best_epoch_016/metrics.json`）

| 卫星或仪器 | VAL 父景 | 入模波段与采样 |
| --- | ---: | --- |
| Sentinel‑2 MSI | 177 | Core 40 景，10 波段，10/20 m。FLAIR 134 景，10 波段，10.24 m 派生网格。SEN2VENµS 3 景，8 波段，10/20 m 配准网格。 |
| Landsat 8 OLI／Landsat 9 OLI-2 | 43／10 | Core 各 7 波段，30 m |
| Landsat OLI，平台未确认 | 36 | BigEarthNet-L，7 波段，30 m，DN 域 |
| SPOT 6／SPOT 7／未区分 SPOT 6/7 | 1／1／1 | 各 4 波段。WorldStrat 6 m，FLAIR SPOT 1.6 m |
| VENuS | 2 | SEN2VENµS，7 个拟合波段，5 m |
| GeoEye‑1 | 1 | fMoW，4 波段，约 1.78 m，DN 域 |

新的子集及全量划分按实际卫星和仪器分层，核对 TRAIN 与 VAL 的比例覆盖、稀有来源和每项任务有效数。数据集名登记为产品来源。平台无法核实的成员单列，同时按原采集、血缘、地点和内容检查角色隔离。现有对照继续使用已经冻结的成员与质量规则。

## 当前输入和评价合同

- 每景登记产品与物理域、波段、中心波长、各轴 GSD、CRS、仿射、定标和逐波段 QA。共用北向、轴对齐的米制几何，不同网格仍按各自坐标打包、对齐与回填。原生网格与产品自带的派生网格分别标记。[资源清单](../data/datasets.json) · [物理目录](../data/physics/sensor_physics.json)
- 已定标地表反射率直接读取。`stored_dn` 按冻结 TRAIN 的 `dn_scales` 适配训练尺度，预测复评按发布单位分别报告。比较逐卫星 MSE 时使用共同物理域和合法支持。
- QA 有效、任务可见和目标支持分别跟踪。新的配对队列保留同时满足 A 与 B1 的成员。无有效像元、无合格目标及过低有效覆盖的成员在冻结前记明原因。仅凭黑色显示无法判断像元有效性，检查原值、QA、色标和实际评分掩码。
- A 约遮盖 25% 合法地理组，单 120 m Patch 父景使用 60 m 子区，涉及 452 TRAIN／135 VAL。B1 遮盖一个合格波段，AE 监督全部 QA 合法像元。逐项比较时固定遮盖和共同支持，原生梯度仅使用两端均合法的邻接边。归约按像元、波段、父景，报告实际有效计数。损失实现（本地 `../src/pd_here_s60/query_gsd6_loss.py`）
- 固定 120 m Patch 中，完整 10 m 和 30 m 单波段规则网格分别约有 12×12 与 4×4 个位置。给定同一地理幅面，Patch 分区由米制边界确定；实际有效 Token 数还受 QA 和覆盖影响。不同传感器的场景大小可能不同，应同时量化 Token 数、有效像元/Token 和单位面积的重建细节。

## 全量光学发布与外部资源

- PD-HERE 整景历史全量队列使用 **13,020 TRAIN／273 VAL**。60 m 单空间 ViT 的 25% 遮盖运行仍为暂停，成员和布局以该实验身份为准。全量遮盖运行身份（本地 `../outputs/pd_here_s60/full_native_ae_selection_seed17/s60-wholescene-spatialvit-mask25/identity.json`）
- 历史光学发布 `pd_here_full_optical_v4` 独立冻结 7,908 TRAIN／275 VAL／298 TEST，包含 S2 和 Landsat 8/9。更早的冻结研究发布含每种传感器配置 400 TRAIN、100 VAL、100 TEST。各清单适用各自的训练合同。全量光学发布（本地 `../outputs/encoder_v4/pd_here_full_optical_v4/release.json`） · 研究发布（本地 `../outputs/encoder_v3/data_download_plan/research_dataset_v2/release.json`）

### PD-HERE 扩展光学发布

`pd_here_optical_expansion_v6` 冻结扩展 5,158 TRAIN／1,228 VAL_EXT／1,665 TEST_EXT。SEN2VENµS、FLAIR、WorldStrat、BigEarthNet、SpaceNet、HLS、fMoW 各自保留官方产品、质量证据、角色和物理域。数据准入与模型输出能力分别核验。EnMAP、Sentinel‑1 和高分摄影影像另有历史或独立合同。扩展数据交接（本地 `../outputs/encoder_v4/pd_here_optical_expansion_v6/DATA_READY.json`） · 准入与拒绝记录（本地 `../outputs/encoder_v4/pd_here_optical_expansion_v6/acceptance.json`）

### 自适应整景模型的 2,000 景训练子集

以原 2,000 TRAIN 为基底，按父观测最细原生波段的高、宽各至少 30 像元筛选。437 个 FLAIR-HUB S2 父观测均为 10×10，从 TRAIN 移出。全部缺额由冻结 TRAIN 发布中通过 A/B1 目标支持核验的 Core Sentinel-2 父观测补齐，按 seed17 哈希排序确定。仍保留 5 个 BigEarthNet-S2 父观测，其最细网格为 120×120，部分 60 m 波段为 20×20。Core Sentinel-2 从 828 增至 1,265 景，合并后的卫星与仪器分布逐项相同。开发 VAL 仍为原 272 景，含小图以便检验适应性。任务目标逐景 SHA-256 与原配对基线一致。[成员与产品替换清单](../reports/pd_here_s60/token_mae25/patch8_tokenMAE25_Aonly_spectral1_subset50_seed17/token_A/members.json) · 固定验证支持（本地 `../training-runs/pd_here/native_scene_adaptive_spectral_spatial_vit_seed17/paired/validation_targets.json`）

### 整 Token MAE 子集

整 Token A25% 沿用经尺寸筛查和同卫星补齐的 2,000 个 TRAIN 父景、原 272 个 VAL 父景及原训用重切清单。每景从共同 28×28 网格的 QA 有效空间位置中抽样，各波段共用。索引、QA 后评分值数及掩码哈希保存在每组的 `token_A/token_targets.json`。训练和验证 MSE 均按被遮盖 Patch 计。模型输出值与真值使用训练域的同一尺度，预测归档附固定索引；历史 A 的原生掩码登记单独保留。


### FLAIR-HUB S2 的描述器输入

冻结扩展清单将该产品的仪器登记为 `S2A/B unresolved`。按仪器与波段匹配资料目录时落到 `physical_id=unknown`，该条目的六个字段均标为缺失。扩展产品的有效 SRF、PSF、MTF 按来源标为未知；GSD 来自清单的原生采样间距字段，此产品为 null。例景 B02 的存储网格约 10.24 m，网格间距有记录。补充目录匹配已确认平台的 Core S2。冻结验证集 134 个 FLAIR 父景、1,340 个波段的六项缺失统计来自实际模型输入。目录匹配（本地 `../scripts/pd_here_expansion_physics.py`） · 波段清单构建（本地 `../scripts/build_pd_here_expansion.py`） · 输入统计（本地 `../training-runs/pd_here/full_A_enriched_band192_vs_standard_vit_seed17/flair_descriptor_audit.json`）


### 逐波段原生 QA 至少 50%

TRAIN 与 VAL 都按每个输入波段各自的完整原生窗口计算。对所有波段检验 `2 × QA有效像元数 ≥ 窗口像元数`，任一波段不足即剔除整景。统计在 QA 足迹裁切、插值和 MAE 遮盖前执行。复建入口 `scripts/build_pd_here_qa50.py`；PD-HERE Token MAE 使用历史多卫星参数加 `--native-qa50` 读取独立筛选版本。保留父景沿用原固定 A 遮盖；新实验按实际保留景数登记。

全量保留 25,450 TRAIN／694 VAL，剔除 4,550／117；嵌套子集保留 2,951 TRAIN／352 VAL，剔除 549／56。这里仅筛选当前成员，没有补采。全量 Aqua MODIS 的 1,500 TRAIN／40 VAL 全部被剔除，当前输入中的第 6 波段在 1,540 景里的最高原生有效率为 42.97%。全量分来源清单（本地 `../outputs/pd_here_s60/full30000_native_seed17_qa50/qa50_summary.json`） · 子集分来源清单（本地 `../outputs/pd_here_s60/subset3500_multisat_seed17_qa50/qa50_summary.json`）

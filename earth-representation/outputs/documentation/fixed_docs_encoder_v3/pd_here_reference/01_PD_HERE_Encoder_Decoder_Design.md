# 01\_PD\_HERE\_Encoder\_Decoder\_Design

# PD-HERE V1：Encoder–Decoder 实现设计

**状态：架构实施候选；未实现、未训练、未完成性能验证。**
**审查基线：** `niupai1001/disaster-detect`，分支 `dev/encoder-v3-sensor-memory-v1`，提交 `d330714874274c69eb07bf2466f1d8b74f708661`。
**范围：** 纯光学；可变波段、原生空间网格、缺失物理信息；首先开展独立空间遮盖 A 和波段遮盖 B1，跨传感器 B2 及教师学习不进入第一阶段。

## 0. 证据边界

直接审阅了 `src/encoder_v3/shared_mae`、`hierarchical`、`hierarchical_revised` 的模型、元数据、几何、任务及数据关键文件，并阅读了最新 `outputs/encoder_v3/patch_latent/mit_global_ab30_v1/review/REPORT.md`。

最新报告描述 7×7/stride4 动态卷积、40m 公共格、40/80/160m 主干及共享8维解码场；但在本次检查的 `src/encoder_v3`、旧兼容目录及 `configs` 中未定位该实验对应的 `patch_latent` 模型与配置。该实验的结构只能归为“报告证据”，不能冒充逐行源码审计。没有访问用户本地未提交文件，没有运行仓库测试、训练或 GPU 基准，没有修改 GitHub。

本文将用户已确定的结构与本次提出的实施默认值分开。具体数值是可执行实现的起点，不是已经证明最优的参数。

## 1. 设计约束

1. Encoder 是表征学习主体；Decoder 只负责把表征读成目标观测。
2. 模型不接收卫星身份、固定波段序号嵌入。数据读取器可用传感器名称查公开参数、做定标及追踪来源，但名称不进入可学习网络。
3. 核心物理属性同等对待：中心波长、带宽、SRF、GSD、PSF、MTF；已知就输入，缺失显式记录，不设“基础/高级”准入层级。
4. 光谱和空间描述并行编码，各自内部交互后进行有限联合交互，多路输出。
5. 光谱与空间图像分支并行。各自使用一套跨波段共享的轻量卷积；分支之间不共享卷积；不产生动态卷积核。
6. 物理信息控制特征门控和注意力关系，不替代内容特征。
7. 每个位置保留1个空间槽位和K个光谱槽位；先位置内交互，再窗口空间交互。
8. 层次主干逐级空间合并、通道增加；初始版本K不随Stage变化，不建立平行高分辨率分支。
9. 不硬拆共同/独有表征，不要求正交，不承诺任意有限维压缩可无损恢复所有波段。
10. 空间与光谱遮盖采用不同视图；可交替更新同一Encoder。第一阶段允许混合多个光学传感器的单份观测，但不使用跨传感器配对损失。

## 2. 总体信息流

```text
OpticalObservation（不同波段、不同原生网格）
  ├─ 物理属性 → 分组Descriptor → C_spec / C_spatial / C_joint / C_scale
  └─ 构造A或B1视图 → 在任何内容卷积前移除隐藏值
       ├─ SpectralStem：共享轻量卷积 + 光谱残差门控
       │    → 原生特征/支持范围 → 样本级工作网格
       │    → 波段集合交互 + K-query读取 + FFN（同一模块）
       └─ SpatialStem：独立共享轻量卷积 + 空间残差门控
            → 原生特征/支持范围 → 样本级工作网格
            → 内容/空间物理条件加权 → 1个空间Token
                           ↓
                   Z0：[H0,W0,K+1,C0]
                           ↓
            Stage1：位置内SA → W/SW空间SA → FFN
                           ↓ 同槽位2×2 PatchMerging
            Stage2：位置内SA → W/SW空间SA → FFN
                           ↓ 同槽位2×2 PatchMerging
            Stage3：位置内SA → W/SW空间SA → FFN
                           ↓
                   EncoderPyramid
                           ↓
      小型多尺度投影Adapter + 目标波段查询 + 原生坐标MLP
                           ↓
                   原生目标观测预测
                           ↓
             外部Loss（仅隐藏且质量合格的目标）
```

第一层Stage的位置内SA就是前端联合交互，不额外重复一个等价的Joint-SA块。后续位置内SA用于重新混合已有槽位，不重新读取原始波段、重新运行Descriptor或构建第二套前端。

## 3. 输入、几何与权限契约

### 3.1 数据对象

建议独立类型如下：

```python
BandObservation:
    values                 # float tensor [H_b, W_b]
    valid                  # 数据有效/QA；不是训练隐藏标志
    grid                   # CRS、完整affine、shape、物理单位
    physics                # 六类属性及状态、坐标、单位和来源

VisibleBand:
    clean_values           # where(observed, values, 0)，不能保留隐藏真值
    observed               # valid & ~training_hidden
    valid                  # QA含义保持独立
    grid
    physics

TargetRequest:
    target_physics
    native_grid
    target_locations       # 需预测的位置/像元足迹

TargetTruth:
    values                 # 只供Loss层，Encoder/Decoder均不可接收

EncoderPyramid:
    stages                 # 每级 [H_l,W_l,T,C_l]，T=K+1
    domain_valid           # 域/padding有效性
    support_summary        # 可见观测支持，不等于Token应删除
    geometry               # 每级坐标、网格间隔、覆盖范围
    physics_context        # 可选只读条件，不含原始观测数值
```

目标波段描述可以在Decoder端使用；它不是影像真值。B1隐藏波段不得留下卷积缓存、统计特征、内容Key/Value或原始数值旁路。基础网格可以使用完整产品的几何元信息，以免隐藏一个高分辨率波段就改变坐标系。

### 3.2 原生网格与工作网格的区别

Swin需要规则空间索引；不能同时声称“不构造任何公共特征网格”并使用常规窗口划分。解决方式：

- 原始波段不统一插值，先在各自网格进行共享卷积。
- 每份观测构建自己的规则工作网格，跨波段在特征层映射。
- 工作网格由原生几何和可配置的相对步长决定，不对所有卫星固定40m、80m或128m。
- 建议工程起点 `token_stride_native=2`，即工作间隔为 `2×g_ref`；`g_ref`是该观测有效产品几何中的最细已知采样间隔，按轴计算。10m和30m数据对应20m、60m工作间隔，而不是都变40m。
- 必须保留 `stride=1` 对照。若几何往返与细节评价表明stride2不合适，则使用stride1，而不是指望Decoder补回被压掉的信息。
- 此数值只控制计算网格，不保证真实有效空间分辨率，也不是已经验证的最优Patch大小。
- 基础网格在生成训练mask前确定，对同一产品的A/B1保持不变。无效边缘padding不参与注意力。

跨网格映射先使用真实坐标和足迹交叠建立候选，随后以空间物理条件调节候选权重。只缓存几何/邻接，不跨任务视图缓存学习特征或可见性相关权重。

V3-H现有矩形面积映射只适合其假定的轴对齐、共投影条件。首版可以明确只支持该条件，遇到旋转、剪切、CRS不一致时拒绝并要求适配，不能忽略affine的非对角项。相对米制坐标计算使用float64构图，学习张量按验证后的精度执行。

PSF/MTF提供观测空间响应信息，但并不把面积对齐自动变成严格的成像等价变换。不得因为两波段GSD相同就判定PSF相同；网络特征也不得被标成拥有某个精确的物理PSF。

## 4. Physical Descriptor

### 4.1 属性组织与编码

- 每个波段自己的波长、带宽、SRF；空间属性实例按真实适用波段关联，可共享存储。
- 标量：统一单位后的连续特征，经共享小MLP编码。GSD与带宽可取对数；不存在的数值用占位值加显式状态，不作为实测0。
- SRF：保留 `(wavelength, response)` 采样，使用带积分权重的坐标感知集合编码。不得把任意采样点数量当成光谱信息量。
- PSF：保留2D空间坐标、响应值、单位与支持范围；MTF保留频率坐标、方向和采样值。只有Nyquist点或FWHM摘要时，记录“摘要表示”，不虚构完整曲线。
- 状态区分 `observed / missing / estimated`，必要时有 `not_applicable`；缺失训练不把估计值升级成观测真值。
- 来源与适用关系作为审计元数据，不编码仪器名称字符串。

光谱属性先在波段内融合，再进行共享的集合关系建模；空间属性在空间组内建模；联合层根据显式band→spatial-group映射交互。分组不是优先级。

### 4.2 残差控制

基本形式：

`control = learned_base + available_physics_residual`

`F_out = F + gate(control) * F`

`attention_logits = content_logits + learned_relation + physics_relation`

建议门控采用有界残差，LayerScale初值1e-3，避免初始化时巨大物理偏置。基础学习能力在属性缺失时仍存在；已知属性继续提供作用。完全未知波段的物理位置不可唯一恢复，不能用“可学习”宣称观测信息凭空存在。

关系偏置必须真正依赖query/key配对或相对位置。仅给某个query的所有key加同一常数会被softmax抵消，应设置针对这一错误的单元测试。

### 4.3 多输出与Latent解释

`C_spec`只用于光谱处理；`C_spatial`用于空间处理；`C_joint`用于槽位联合；`C_scale`用于空间层次关系。

K个Spectral Latent不是K个实测波段，不给它们伪造固定中心波长或SRF。联合注意力使用槽位角色、共享物理上下文以及可选的源描述注意力加权摘要。这些摘要是“条件摘要”，不是新的真实传感器响应函数。每级更新Token几何，不把原生PSF简单乘2。

## 5. 轻量并行前端

### 5.1 两个Stem

建议各分支一层 `Conv2d(2, 32, kernel=3, stride=1, padding=1) + GELU`。

两个输入通道是遮盖后数值与observed标志；它们不含真实隐藏值。不同波段作为batch运行同一Stem，而不是固定光谱维的分组卷积。光谱Stem和空间Stem各有一套参数。使用LayerNorm/通道归一化时，明确不能根据隐藏真值计算统计；首版不引入跨波段BatchNorm。

光谱Stem后接光谱条件残差门控，空间Stem后接空间条件残差门控。物理描述不生成kernel。共享的是函数参数，不是输出特征；两个不同输入也不保证一定产生不同输出，这不影响索引独立性。

### 5.2 光谱交互融合模块

首个忠实实现保留本轮确定的计算：

1. 取每个工作网格位置的可见波段特征及支持标志。
2. 一层物理条件化的band-set attention。
3. K个全局共享、带槽位身份的learned queries读取该集合。
4. 输出槽位上的FFN与残差。

此四步组成一个SpectralFusion模块，不保留多套长期band-feature旁路。FFN只变换通道，集合聚合由query attention完成。

建议K=16起步；对32/8/4做容量消融。查询参数跨地物位置共享，输出内容随输入变化。首版不引入复杂动态Query生成器。

**效率界限：** band-set attention仍有波段数平方项，按空间位置分块可降低峰值但不改变总复杂度。为高光谱准备 `latent_only` 候选：直接K-query读取可见波段并FFN，成本随 `K×N_band` 增长。它省去显式band-to-band更新，是需要单独验收的结构简化，不得偷偷替换成默认并宣称完全等价。

### 5.3 空间Token

每个位置p，先利用几何支持取得各波段空间特征s\_i，再计算：

`w_i,p = softmax_i(content_score(s_i,p) + spatial_physics_score(i,p))`

`P_p = Σ_i w_i,p * value(s_i,p)`

支持不足的band不参与；全部无观测但处于有效训练域的位置使用learned mask group，不返回NaN。只有一个空间Token，不增加另一套空间latent Transformer。

### 5.4 中间特征生命周期

允许Stem与band交互特征用于当前前向及反向，但不把它们作为默认Decoder输入。Encoder公共输出只有多尺度联合Token及必要元数据。是否增设高信息量band skip必须单独消融；“保留传感器特有信息”不等于永久保留每个像元每个波段的高维副本。

## 6. Group-Swin：具体而非笼统的Group-aware

设T=K+1；Stage输入为 `[B,H,W,T,C]`。

### 6.1 一个Block

```text
X ← X + PositionSlotAttention(LN(X))
X ← X + SameSlotWindowAttention(LN(X), window_or_shifted_window)
X ← X + FFN(LN(X))
```

- PositionSlotAttention：reshape到`[B*H*W,T,C]`，位置内全部槽位交互。
- WindowAttention：每个槽位独立作空间窗口注意力，reshape到`[B*T*n_windows, M*M, C]`；QKV参数跨槽位共享。轮流使用普通窗口与移位窗口。
- 跨位置不同槽位的信息经两步间接传递，例如`(位置q,槽b)→(位置q,槽a)→(位置p,槽a)`。
- 这不是一次全连接所有`M*M*T`个Token，表达形式与全连接不完全相同，但符合“位置内→跨位置”的分工。
- 窗口只沿H/W移位，不沿槽位轴移位。padding mask与shift mask组合，不能把图像左右边缘循环连成邻居。

若窗口包含m个位置、总位置P，注意力score数量级为：

`factorized: P*T^2 + P*T*m`

`fully flattened windows: P*m*T^2`

这是score数量比较，不含QKV/FFN/内存访问，不可直接当吞吐倍数。

### 6.2 Patch Merging

同槽位在2×2相邻位置的特征，按固定空间顺序拼接为4C，归一化与共享线性层投影为2C；槽位轴不参与空间拼接。奇数H/W先padding并传递有效性，后恢复正确几何。

不要求第k个槽位具备人工命名的固定物理意义，只需要模型中槽位索引由共享queries和一致处理维持。K初版不变，总Token因H/W减半而每次降至约1/4。通道增加不保证原信息无损，需重建与表征探针检验。

### 6.3 候选数值

| 参数 | 初始候选 |
| --- | --- |
| Descriptor width | 64 |
| 每个Stem输出 | 32 |
| K | 16；消融32/8/4 |
| Stage widths | 64 / 128 / 256 |
| Stage depths | 2 / 2 / 4 |
| Heads | 4 / 4 / 8 |
| Window side / shift | 8 / 4；小图适应窗口，padding有mask |
| FFN ratio | 4 |
| Merge | 2×2，4C→2C |
| Token stride | 2起步，1为必要质量/容量对照 |
| 额外前端Joint-SA | 无，由Stage1首个位置内SA承担 |

可借鉴官方Swin的partition/reverse、shift mask、PatchMerging与归一化写法，但不能把普通Swin原封不动接到`K+1`展平Token后。

## 7. 遮盖与主干必须共同设计

采用规则网格mask-token方式，而不是照搬可见Token-only MAE：

- A：在所有相关波段上移除同一地理区域的观测值，先遮盖再卷积；仅隐藏位置作为重建监督。
- B1：完整目标band内容移除，不额外空间遮盖；可见band仍提供空间信息。
- 被训练mask遮住的网格位置仍属于有效空间域，插入learned mask group并参与Swin空间传播。
- QA无效、padding与训练mask不同。`domain_valid`控制存在性，`observed_support`记录输入证据。
- 如果把隐藏位置从所有Encoder运算中删除，同时Decoder只做点MLP，它将缺少恢复大空洞的上下文通路。必须避免这种不兼容组合。

同位置所有bands都被隐藏时，不能从未遮盖卷积缓存取得特征。对于跨边界原生像元，采用明确保守的隐藏规则；面积覆盖、有效性与loss权重分别存储。

## 8. 解耦的轻量Decoder

### 8.1 公共接口

```python
pyramid = encoder(visible_observation)
predictions = decoder(pyramid, target_requests)
losses = objective(predictions, target_truth, task_metadata)
```

Decoder不接收原始影像、IDW基线、可见原生数值、内部Swin窗口状态或隐藏truth；不负责创建mask/计算最终loss，不调用`encoder.forward()`或私有方法。

### 8.2 一个读出器服务A/B1，后续B2复用

1. 三个Stage各自Linear到64维，按各自几何上采样到Fine工作格，保留T槽位；学习尺度权重后相加。仅使用通过Encoder主干的stage输出，不连接Stem。
2. 目标波段的物理属性通过共享的属性编码接口生成查询；在每个Fine位置读取T个联合Token，得到64维目标条件特征。该读取按目标band和工作格位置计算一次，不对每个原始像元重复读取全部Encoder memory。
3. 在目标原生像元位置采样相邻网格特征，附相对坐标、像元足迹尺寸/工作间隔及目标物理条件；两层小MLP预测标量。
4. 原生像元足迹跨多个工作格时按几何权重/少量积分点聚合，保留分块执行。不是简单把每个Fine格的一个常数复制到所有原生像元。

目标读出的属性编码可以与Encoder Descriptor共享公共模块/权重，由外部训练系统持有；Decoder使用声明的条件接口，不能依赖`encoder.memory['output']`等内部对象。

这仍是学习式条件重建，不是完整辐射传输或SRF物理模拟。首版不反演连续高光谱场，不把共享8维线性输出场当硬约束。小MLP也不能产生没有证据的真实高频细节。

### 8.3 保持训练压力与解耦

原生IDW、最近邻与线性光谱回归保留为独立baseline，不并入主预测。fine stage可供读出不是原始像素捷径，但需测试去掉coarse/middle后性能及梯度变化，以确认深层确实参与。另用固定的轻量探针比较Encoder，避免“更强Decoder”混淆表征好坏。

## 9. 第一阶段训练

### 9.1 两任务独立，不是两套Encoder

A/B1使用不同视图；建议起点为更新批次1:1交替。它是工程起点，不宣称最优；按任务分开报告损失和验证指标。单通道样本只能进入A，不用补造目标band。

A训练mask起点比例0.55、block边长4个工作Token；B1起点随机隐藏约25%可用bands，至少1个并至少保留1个。与旧结果严格对比时必须使用同一冻结mask面板，而不是直接比较上述新分布的loss。连续波长区间遮盖作为后续消融。

训练主损失先采用同一Huber（统一规范化尺度下δ=1），按目标像元→band→观测等权归约。梯度损失初版关闭，纹理/梯度指标强制记录；后续在明确可预测性及相同mask下加入，不能把不可预测的隐藏纹理当确定性真值要求。

### 9.2 数据单位与泛化协议

先做可追溯的定标和物理单位统一。新未见传感器不能依赖其TEST观测计算逐band均值方差。建议主实验使用固定物理尺度或由TRAIN估计的共享规范化；旧逐仪器band统计只用于相同旧协议对照，转换必须可逆且记录清楚。

当前`shared_mae/data.py`显式将EnMAP并入TRAIN，因此旧实验不能称为“仅多光谱训练→未见高光谱”。建立两个互斥身份：

- `ms_only_to_hsi`：所有高光谱样本、拟合统计、生成虚拟训练的高光谱底本均不参与训练；目标测试集不调参。
- `hsi_assisted`：可以用高光谱生成虚拟多光谱，但不得沿用前一结论。

### 9.3 A+B+C的可执行边界

A用真实光学观测。B在多光谱严格协议下，只进行已有波段子集、合法响应加权组合及空间退化；在共同物理支持/单位下，`R_new = Σ a_b R_b`与`x_new = Σ a_b x_b`配对生成。不能仅改元数据，把宽波段伪造成任意窄波段真观测。使用高光谱进行任意SRF积分属于另一协议。

C进行属性缺失增强、曲线采样鲁棒性及物理条件敏感性；可在真实已知曲线中隐藏部分样本作自监督，但不把“仅中心波长+带宽唯一确定整条SRF”当监督前提。增广空间响应时影像与GSD/PSF必须同步更新，不能单独随机改GSD标签。

### 9.4 第二阶段条件

待A/B1均通过单任务学习和验证门禁后再启用B2。保留时间、共注册、地物变化、QA、划分隔离的准入；目标任务记录中区分可比响应与不可从源观测唯一确定的部分。教师学习另行启动，不塞入首版Decoder。

## 10. 必要的理论边界

- 相同物理状态的多源观测也不要求latent逐维完全一致；共同可比内容与独有证据共同存在。
- 缺失物理参数下网络仍能处理特征，不等于恢复了参数真值或保持完整参数时的同样准确率。
- 同一GSD不等于相同PSF；MTF幅值一般不能唯一恢复带相位信息的完整PSF。
- K-query是有损容量选择，不保证保留全部高光谱细节；提高K必须有实证，而不是以“多Query”自动等同信息完整。
- 位置内加同槽位空间attention是结构化替代，不与全展开attention数学等价。
- 原生输出网格更细不等于真实信息分辨率更细。
- 重建下降不是地物表征或灾害迁移有效的充分证据；后续需要冻结Encoder探针与外部地域/传感器测试。

## 11. 参考证据

所有仓库引用固定在基线提交；源码证据与报告证据分开。

- [R1 SharedMAE物理元数据](https://github.com/niupai1001/disaster-detect/blob/d330714874274c69eb07bf2466f1d8b74f708661/earth-representation/src/encoder_v3/shared_mae/metadata.py)
- [R2 SharedMemory与ConditionalConvolution](https://github.com/niupai1001/disaster-detect/blob/d330714874274c69eb07bf2466f1d8b74f708661/earth-representation/src/encoder_v3/shared_mae/model.py)
- [R3 V3-H并行三尺度与主干](https://github.com/niupai1001/disaster-detect/blob/d330714874274c69eb07bf2466f1d8b74f708661/earth-representation/src/encoder_v3/hierarchical/model.py)
- [R4 原生IDW残差Decoder](https://github.com/niupai1001/disaster-detect/blob/d330714874274c69eb07bf2466f1d8b74f708661/earth-representation/src/encoder_v3/hierarchical/simple_decoder.py)
- [R5 面积映射与分区](https://github.com/niupai1001/disaster-detect/blob/d330714874274c69eb07bf2466f1d8b74f708661/earth-representation/src/encoder_v3/hierarchical/geometry.py)
- [R6 值隔离TaskView](https://github.com/niupai1001/disaster-detect/blob/d330714874274c69eb07bf2466f1d8b74f708661/earth-representation/src/encoder_v3/hierarchical_revised/tasks.py)
- [R7 现有数据装载与EnMAP并入](https://github.com/niupai1001/disaster-detect/blob/d330714874274c69eb07bf2466f1d8b74f708661/earth-representation/src/encoder_v3/shared_mae/data.py)
- [R8 最新全图注意力结果报告：非源码证据](https://github.com/niupai1001/disaster-detect/blob/d330714874274c69eb07bf2466f1d8b74f708661/earth-representation/outputs/encoder_v3/patch_latent/mit_global_ab30_v1/review/REPORT.md)
- [R9 任务计划及跨源准入](https://github.com/niupai1001/disaster-detect/blob/d330714874274c69eb07bf2466f1d8b74f708661/earth-representation/src/encoder_v3/tasks.py)
- [P1 Swin Transformer，原论文入口](https://openaccess.thecvf.com/content/ICCV2021/html/Liu_Swin_Transformer_Hierarchical_Vision_Transformer_Using_Shifted_Windows_ICCV_2021_paper.html)
- [P2 SimMIM，轻量重建头参考](https://openaccess.thecvf.com/content/CVPR2022/html/Xie_SimMIM_A_Simple_Framework_for_Masked_Image_Modeling_CVPR_2022_paper.html)
- [P3 PyTorch SDPA接口](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)

Swin提供窗口/移位/层次化参考；SimMIM支持轻量重建头的研究选择，但不证明本设计对异构遥感一定有效。本文的双分支、物理路由、槽位因子分解与目标读出均为针对本项目提出的实施设计。

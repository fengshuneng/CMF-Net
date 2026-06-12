# YOLOMM 多模态配置说明

本文档说明 `ultralytics/cfg/models/mm` 目录下的多模态模型配置文件，并重点补充 `change` 目录、`extraction` 目录、检测尺度/融合层级变化、`Neck` 颈部实验对模型可能带来的提升，以及不同改进适合的应用场景。

说明：下面的“提升”主要基于 YAML 结构、模块命名和配置注释进行归纳，属于结构设计层面的预期收益；真实效果需要结合相同数据集、训练策略和消融实验验证。

## 目录整体定位

`mm` 是一套 RGB+X 二元模态 YOLO 配置库。这里的 `X` 可以理解为热红外、深度、事件图、SAR、低照增强图等与 RGB 配准的辅助模态。大多数配置保持 YOLO 的 `backbone + neck/head` 写法，通过第 5 字段如 `'RGB'`、`'X'`、`'Dual'` 标记模态输入路由。

主要配置数量如下：

| 分组 | 数量 | 功能定位 |
| --- | ---: | --- |
| 根目录基础配置 | 15 | YOLO11 多模态基础融合范式、检测尺度变化、任务头变化、RD/对比学习等 |
| `change` | 20 | 跨模态融合模块、注意力模块、频域/门控增强的消融实验 |
| `extraction` | 92 | 替换 C2/C3k2 等特征提取模块的特征增强消融实验 |
| `Neck` | 3 | 多模态融合后的颈部/FPN/PAN 增强实验 |
| `Head` | 3 | 检测头或分割头轻量化/增强实验 |
| `v5`、`v8`、`v9`、`v10` | 9 | YOLOv5/v8/v9/v10 的多模态迁移基线 |
| `yolomm` | 3 | 常用 YOLOMM 配置副本或整理入口 |

## 基础融合范式

| 配置文件 | 功能 | 预期优势 | 适用场景 |
| --- | --- | --- | --- |
| `yolo11n-mm-early.yaml` | 早期融合，输入层直接处理 RGB+X 的 6 通道 `Dual` 输入 | 结构最简单，计算路径最短，融合发生在低层纹理阶段 | RGB 与 X 空间严格配准、模态差异较小、追求部署效率的任务 |
| `yolo11n-mm-mid.yaml` | 标准中期融合，RGB/X 双骨干独立到 P5，在 P4/P5 做融合 | 保留模态独立表征，再在高语义层融合，通用性强 | 多数 RGB+IR、RGB+Depth 检测任务的默认基线 |
| `yolo11n-mm-late-ref.yaml` | 后期融合参考，RGB/X 各自检测分支，最后融合多尺度检测特征 | 模态独立性最高，能降低早期错误融合风险 | 模态差异大、某一模态质量波动明显、需要独立决策参考的任务 |
| `yolo11n-mm-asymmetric.yaml` | 非对称深度融合，RGB 深层到 P5，X 浅层到 P4 | 降低 X 分支计算量，突出 RGB 主导、X 辅助 | 白天监控、自动驾驶 RGB 主导场景，热红外/深度只提供补偿信息 |
| `yolo11n-mm-residual.yaml` | 残差式多模态融合 | 以残差方式引入辅助模态，减少辅助模态噪声对主模态的破坏 | 辅助模态有收益但质量不稳定的场景 |

选择建议：如果没有先验，优先从 `yolo11n-mm-mid.yaml` 建立基线；如果输入强配准且设备算力紧张，试 `early`；如果辅助模态噪声较大，试 `late-ref`、`asymmetric` 或残差类设计。

## 检测尺度/融合层级变化

这些配置主要改变“在哪些特征层融合”和“最终检测哪些尺度”。它们不只是增加层数，而是在小目标、密集目标、远距离目标与计算开销之间做取舍。

| 配置文件 | 改动 | 对模型的提升方向 | 代价/风险 | 适用场景 |
| --- | --- | --- | --- | --- |
| `yolo11n-mm-mid-fp3p4.yaml` | 双路骨干到 P4，在 P3/P4 做中层融合 | 更关注边缘、纹理、局部结构与中层语义互补；相比 P3/P4/P5 更省计算 | P5 深层语义融合不足，远距离大目标或强语义类别可能收益有限 | 目标尺度中小、纹理和轮廓对识别重要的场景，如行人、车辆局部、工业零件 |
| `yolo11n-mm-mid-fp3-5.yaml` | RGB/X 独立到 P5，在 P3/P4/P5 三层全面融合 | 全尺度跨模态交互最充分，兼顾低中层细节和高层语义 | 计算量、显存和过拟合风险增加；对模态配准要求更高 | 复杂交通、无人机巡检、遥感、多尺度密集目标检测 |
| `yolo11n-mm-mid-p2.yaml` | 在标准 P4/P5 融合基础上，Head 增加 P2/4 分支，做 P2/P3/P4/P5 四尺度检测 | 明显增强小目标召回，P2 保留更高分辨率空间细节 | 后处理候选框更多，训练和推理开销增加；误检可能上升 | 小目标密集任务，如无人机小车/小人、远距离行人、烟火小目标、表面缺陷 |
| `yolo11n-mm-mid-p2-asf.yaml` | 在 `mid-p2` 上加入 `ScalSeq` 与 `asf_attention_model`，对 P2/P3 检测前特征做 ASF 增强 | 在小目标分支上进一步做尺度序列与注意力筛选，提升小目标定位和分类质量 | 模块更多，调参空间更大；若数据中小目标占比低，收益不一定稳定 | 小目标是核心指标且误检/漏检都敏感的场景，如安防、无人机、交通监控 |
| `yolo11n-mm-mid-rd-fused.yaml` | 在融合后的 P4/P5 插入 RD/DConv | 对融合后的共享语义做显式增强，改动较小，适合稳健提升 | 对辅助模态原始分支的净化较弱 | 已有 `mid` 基线稳定，希望小幅增强语义表达的任务 |
| `yolo11n-mm-mid-rd-branch-fused.yaml` | 在 RGB/X 分支 P3/P4 后插入小字典 RD，并在融合 P4/P5 后插入较大 RD | 先净化单模态语义，再增强融合语义，理论上更完整 | 结构复杂、开销更高，需要更严格消融验证 | 模态噪声明显、跨模态互补强、训练数据量较充足的任务 |
| `yolo11n-mm-mid-contrast.yaml` | 增加第六字段 Hook，在 P4/P5 融合前采集 RGB/X 特征做跨模态对比学习 | 通过额外损失约束模态对齐，提升融合前语义一致性 | 需要训练代码支持 InfoNCE 等对比损失；前向结构本身不变 | 跨模态语义错位、RGB 与 X 表征差距大、希望提升泛化能力的任务 |

使用建议：

- 小目标优先试 `mid-p2`，如果 P2 分支有效再试 `mid-p2-asf`。
- 多尺度复杂场景试 `mid-fp3-5`，但要观察显存、速度和过拟合。
- 算力有限但希望增强中层互补时试 `mid-fp3p4`。
- 模态对齐或共享语义不足时考虑 `mid-contrast` 或 RD 类配置。

## Neck 颈部实验

`Neck` 目录的配置重点不在替换主干，而是在融合后的 FPN/PAN 信息流中强化尺度传播、小目标信息保留和特征重整。

| 配置文件 | 核心模块 | 对模型的提升方向 | 适用场景 |
| --- | --- | --- | --- |
| `Neck/yolo11n-mm-mid-mcf.yaml` | `MCFGatedFusion`，ZeroConv 门控，add 模式 | 让 RGB 作为主模态保持等效起点，X 模态以门控残差方式渐进补偿；有助于降低辅助模态噪声引入 | RGB 可靠、X 模态偶尔失真或缺信息的任务，如可见光主导的交通/监控 |
| `Neck/yolo11n-mm-mid-soep.yaml` | `SPDConv` + `CSPOmniKernel`，SOEP 小目标增强金字塔 | 利用 P2 高分辨率信息增强 P3，但不直接增加 P2 检测头，兼顾小目标和速度 | 小目标占比高但不希望显著增加检测头和 NMS 开销的任务 |
| `Neck/yolo11n-mm-mid-soep-rfpn.yaml` | SOEP + `SNI` + `GSConvE` + RFPN 思路 | 在 SOEP 基础上减少上采样伪影，增强多感受野表示和特征金字塔质量 | 小目标密集、尺度变化明显、对定位精度要求更高的任务 |

Neck 改进的典型收益：

- 小目标信息保留：通过 P2 或空间到深度卷积把高分辨率细节注入 P3/P4。
- 多尺度上下文聚合：通过多核、频域或重构 FPN 方式增强不同尺度之间的信息流。
- 模态噪声控制：门控融合类 Neck 能让辅助模态只在有价值时补偿主模态。

注意事项：`SOEP` 配置注释中提示需要关闭混合精度训练 `amp=False`，并关闭半精度验证 `half=False`；40 系显卡还需要关注 PyTorch/CUDA 版本。

## `change` 目录

`change` 目录主要围绕标准 `yolo11n-mm-mid.yaml` 做跨模态融合策略、注意力、频域增强和专用 RGB-IR 结构的消融。它们通常插入 P4/P5 融合处，少数扩展到 P3/P4/P5。

### 跨模态交互与融合模块

| 配置文件 | 模块/策略 | 预期提升 | 适用场景 |
| --- | --- | --- | --- |
| `yolo11n-mm-mid-cam.yaml` | `CAM` 跨模态注意力，P4/P5 双输入到单输出 | 让模型根据空间/通道相关性选择 RGB 与 X 的互补信息 | 通用 RGB+X 检测基线增强，适合先做快速消融 |
| `yolo11n-mm-mid-ctf.yaml` | `CrossTransformerFusion` | 建模跨模态长距离依赖，强化高层语义交互 | 场景复杂、遮挡多、目标上下文依赖强的任务 |
| `yolo11n-mm-mid-mhca.yaml` | 通过 1 层 CTF 触发 `MultiHeadCrossAttention` | 用多头注意力做跨模态 token 交互，增强不同模态语义对齐 | RGB 与红外/深度之间存在强互补但局部错配的任务 |
| `yolo11n-mm-mid-msaa.yaml` | `FusionConvMSAA` 多尺度卷积 + 通道/空间注意力 | 兼顾局部多尺度纹理和注意力选择，提升目标边界与尺度鲁棒性 | 小中目标混合、纹理差异明显、工业/遥感检测 |
| `yolo11n-mm-mid-msc.yaml` | 多尺度稀疏交叉注意力 `MSC` | 用稀疏 Top-k 交叉注意力降低全局交互开销，突出关键区域 | 密集目标、背景复杂且需要控制注意力成本的场景 |
| `yolo11n-mm-mid-sdfm.yaml` | `SpatialDependencyPerception`，patch 级空间依赖注意 | 强化空间结构关系和局部块级依赖 | 建筑物、道路、缺陷、行人姿态等空间结构重要的任务 |
| `yolo11n-mm-mid-sefn.yaml` | 双输入 `SEFN` 空间增强前馈网络 | 用前馈网络增强融合处空间表达，输出单路融合特征 | 需要轻量增强 P4/P5 表达、但不想引入完整 Transformer 的任务 |

### 门控、互补映射与 RGB-IR 专用结构

| 配置文件 | 模块/策略 | 预期提升 | 适用场景 |
| --- | --- | --- | --- |
| `yolo11n-mm-mid-fcm-ffn.yaml` | `FCM + Index + FeatureFusion` | 先生成主/辅互补特征，再选择一路进入后续网络，便于分析主辅模态贡献 | 研究模态互补、需要观察 main/aux 分支贡献的实验 |
| `yolo11n-mm-mid-fcmfeaturefusion.yaml` | `FCMFeatureFusion` + `FeatureFusion` | 将互补映射和融合串联，减少简单 Concat 的信息冗余 | RGB 与 X 都有有效信息，但互补区域不同的任务 |
| `yolo11n-mm-mid-fcmcomp.yaml` | `FeatureComplementaryMapping` | 在融合后做主/辅支路互补映射，通道保持，改动相对温和 | 辅助模态局部有效、希望增强而不过度改变结构的任务 |
| `yolo11n-mm-mid-unirgb-ir.yaml` | IR 轻量金字塔 + `ChannelGate` | 以小改动在 P3/P4/P5 引入 IR 信息，通道门控控制 IR 贡献 | 典型 RGB-IR 检测、夜间行人、低照道路监控 |
| `yolo11n-mm-mid-unirgb-ir-cgcmf.yaml` | `ChannelGate` 与 `ConvMixFusion` 并联 | 同时获得通道级筛选和分组卷积多感受野混合，表达力更强 | RGB-IR 互补强、昼夜变化大、需要稳健融合的任务 |
| `yolo11n-deyolo.yaml` | DEYOLO 风格，双骨干 + `DEA` 跨模态注意力 + `BiFocus` | 面向 RGB-IR 的专用结构，强化红外辅助和边缘/焦点信息 | 夜间、雾天、低照、热目标明显的安防和自动驾驶场景 |

### 单路注意力、频域和 FFN 增强

这些配置通常在 P4/P5 融合后对单路融合特征再增强。

| 配置文件 | 模块/策略 | 预期提升 | 适用场景 |
| --- | --- | --- | --- |
| `yolo11n-mm-mid-gcbam.yaml` | 分组 CBAM | 通道和空间注意力联合筛选，增强关键区域响应 | 背景复杂、目标区域较小或局部显著的场景 |
| `yolo11n-mm-mid-iia.yaml` | 信息整合注意力，沿 H/W 聚合 | 强化长条形、方向性或大范围空间依赖 | 道路、车道、管线、条状缺陷、遥感长目标 |
| `yolo11n-mm-mid-ssa.yaml` | `SequenceShuffleAttention` | 通道重排和分组门控，提高通道交互效率 | 轻量化注意力增强、算力较紧张的部署场景 |
| `yolo11n-mm-mid-tsa.yaml` | `TokenSelectiveAttention`，Top-k 稀疏 token 选择 | 聚焦高价值 token，减少无关背景干扰 | 背景复杂、目标稀疏、需要突出关键区域的检测 |
| `yolo11n-mm-mid-hfp.yaml` | `HighFrequencyPerception` | 强化边缘、纹理和高频细节 | 低照、雾天、红外边缘、缺陷检测、远小目标 |
| `yolo11n-mm-mid-edffn.yaml` | 频域 FFN | 在频域过滤和增强特征，改善纹理/周期性模式表达 | 工业纹理缺陷、遥感纹理、夜间噪声较多的图像 |
| `yolo11n-mm-mid-convffn.yaml` | `ConvFFN_GLU` 替代部分 Concat 后 C3k2 | 用卷积 FFN 和门控线性单元压缩/重整通道 | 希望增强融合后通道表达，同时保持卷积友好结构的任务 |

选择建议：

- 想验证跨模态融合收益：先试 `cam`、`ctf`、`msaa`。
- RGB-IR 专用任务：优先试 `unirgb-ir`、`unirgb-ir-cgcmf`、`deyolo`。
- 背景复杂且误检多：试 `gcbam`、`tsa`、`msc`。
- 小目标边缘弱：试 `hfp`、`edffn`、`msaa`。
- 想降低辅助模态噪声：试 `fcmcomp`、`fcmfeaturefusion`、`unirgb-ir`。

## `extraction` 目录

`extraction` 目录是特征提取模块替换实验，大多数保持中期融合框架，只把高层或关键 C3k2/C2PSA 模块替换为不同卷积、注意力、重参数、轻量块或频域增强模块。

### C2 注意力/PSA/Transformer 系列

这类配置一般在高层特征使用 C2 系列注意力或 PSA 变体，核心目标是增强语义建模、长距离依赖和通道/空间选择能力。

| 文件模式 | 代表配置 | 提升方向 | 适用场景 |
| --- | --- | --- | --- |
| 稀疏/路由/窗口注意力 | `c2assa`、`c2bra`、`c2cga` | 用稀疏、路由或局部窗口注意力建模关键区域，减少无效背景 | 密集目标、背景复杂、需要控制注意力计算量的场景 |
| 变形/位置偏置/多尺度线性注意力 | `c2da`、`c2dpb`、`c2msla` | 改善目标几何变化、位置关系和多尺度上下文 | 遥感、交通、姿态变化大或视角变化明显的任务 |
| 极化线性注意力 | `c2pola`、`c2pola-dyt` | 强化通道和空间方向的显著特征，`dyt` 版本增强归一化适应性 | 光照变化大、模态分布差异明显的 RGB+X 任务 |
| PSA 及 FFN/归一化增强 | `c2psa`、`c2psa-cglu`、`c2psa-dyt`、`c2psa-edffn`、`c2psa-fmffn`、`c2psa-mona`、`c2psa-seffn`、`c2psa-sefn` | 在位置感知注意力基础上加入 GLU、动态归一化、频域或空间 FFN | 需要增强高层语义、纹理频域特征或空间前馈表达的任务 |
| TSSA 组合增强 | `c2tssa`、`c2tssa-dyt`、`c2tssa-dyt-mona`、`c2tssa-dyt-mona-edffn`、`c2tssa-dyt-mona-seffn`、`c2tssa-dyt-mona-sefn` | Token 统计自注意力叠加归一化、Mona、频域/空间 FFN，表达力更强 | 数据量较充足、追求精度上限、可接受更高结构复杂度的任务 |

### C3k2 注意力/全局建模系列

| 文件模式 | 代表配置 | 提升方向 | 适用场景 |
| --- | --- | --- | --- |
| 注意力增强 | `c3k2_aggregatedatt`、`c3k2_cloatt`、`c3k2_ema`、`c3k2_mlca`、`c3k2_shsa`、`c3k2_shsa_cglu` | 强化关键通道、空间区域或自注意力上下文 | 背景复杂、目标局部特征弱、需要注意力筛选的任务 |
| 变形/大核/全局上下文 | `c3k2_dattention`、`c3k2_dlka`、`c3k2_retblock`、`c3k2_heat`、`c3k2_focusedlinearattention` | 扩大有效感受野，适应形变、遮挡和长距离依赖 | 遥感大场景、交通拥堵、遮挡明显、目标形态变化大 |
| 多尺度/池化/边缘 | `c3k2_msm`、`c3k2_msmhsa_cglu`、`c3k2_msedge_enhance`、`c3k2_msedge_select`、`c3k2_smafb`、`c3k2_smafb_cglu` | 加强多尺度语义、边缘与细节选择 | 小目标、边缘模糊、纹理/轮廓重要的场景 |

### C3k2 卷积/动态卷积/感受野增强系列

| 文件模式 | 代表配置 | 提升方向 | 适用场景 |
| --- | --- | --- | --- |
| 动态与可变卷积 | `c3k2_dynamicconv`、`c3k2_odconv`、`c3k2_akconv`、`c3k2_deconv` | 根据输入内容自适应卷积核或采样，提升尺度和形变适应性 | 目标姿态变化、尺度跨度大、环境变化明显的任务 |
| 感受野注意力 | `c3k2_rfaconv`、`c3k2_rfcaconv`、`c3k2_rfcbamconv` | 通过感受野注意力、坐标注意力或 CBAM 提升目标区域聚焦 | 小中目标、目标与背景对比弱、需要定位精细的场景 |
| 空间/通道重构 | `c3k2_scconv`、`c3k2_scconvr`、`c3k2_contextguided`、`c3k2_swc` | 减少冗余特征，增强空间和通道结构表达 | 轻量化部署、背景冗余多、边缘设备 |
| 多尺度卷积 | `c3k2_emsc`、`c3k2_emscp`、`c3k2_msblock`、`c3k2_parc` | 用多尺度卷积增强局部和上下文信息 | 尺度变化明显、密集多目标、遥感/工业检测 |
| 小波/频域卷积 | `c3k2_wtconv`、`c3k2_ffcm`、`c3k2_fmb` | 引入频域或小波信息，提升纹理和边缘辨识 | 纹理缺陷、低照噪声、红外细节、遥感地物 |

### C3k2 轻量化和移动端友好系列

| 文件模式 | 代表配置 | 提升方向 | 适用场景 |
| --- | --- | --- | --- |
| 部分卷积/FasterNet | `c3k2_faster`、`c3k2_faster_cglu`、`c3k2_faster_ema`、`c3k2_pconv` | 降低计算量，同时尽量保持表达能力 | 边缘设备、实时检测、无人机/机器人端侧部署 |
| Ghost/Efficient/MBConv | `c3k2_ghostdynamicconv`、`c3k2_embc`、`c3k2_idwb`、`c3k2_idwc` | 用轻量卷积块替代标准模块，提升速度或参数效率 | 低功耗硬件、移动端、多路视频并发 |
| RepViT/iRMB/Star/Moga/大核轻量块 | `c3k2_rvb`、`c3k2_rvb_ema`、`c3k2_rvb_se`、`c3k2_irmb`、`c3k2_irmb_cascaded`、`c3k2_irmb_drb`、`c3k2_irmb_swc`、`c3k2_star`、`c3k2_star_caa`、`c3k2_mogablock`、`c3k2_unireplknetblock` | 在轻量化和较大感受野之间折中，提高部署友好性 | 需要速度、参数量和精度平衡的生产场景 |

### C3k2 重参数/残差/结构增强系列

| 文件模式 | 代表配置 | 提升方向 | 适用场景 |
| --- | --- | --- | --- |
| 重参数分支 | `c3k2_dbb`、`c3k2_deepdbb`、`c3k2_wdbb`、`c3k2_drb`、`c3k2_dwr`、`c3k2_dwr_drb` | 训练期增强多分支表达，推理期可望更友好；扩大感受野与残差表达 | 追求精度且希望部署时保持较高效率的场景 |
| 残差/边缘/高频增强 | `c3k2_eiem`、`c3k2_hdrab`、`c3k2_lfe`、`c3k2_ppa`、`c3k2_rab` | 增强局部细节、边缘和残差信息 | 缺陷检测、低对比度目标、红外小目标 |
| 加性/门控 FFN | `c3k2_additiveblock`、`c3k2_additiveblock_cglu` | 用加性块或 CGLU 改善通道混合和非线性表达 | 模型容量不足、希望增强高层特征表达的任务 |

选择建议：

- 要实时部署：优先看 `faster`、`pconv`、`ghostdynamicconv`、`embc`、`rvb`、`idwc/idwb`。
- 要小目标/边缘细节：优先看 `msedge_*`、`wtconv`、`rfaconv/rfcaconv/rfcbamconv`、`hfp` 相关组合。
- 要复杂场景精度：优先看 `c2tssa*`、`c2psa*`、`dattention`、`dlka`、`retblock`、`aggregatedatt`。
- 要低照/红外/纹理：优先看 `wtconv`、`ffcm`、`fmb`、`edffn/fmffn/seffn`、`rfcbamconv`。
- 要训练稳定和部署折中：试 `dbb/deepdbb/wdbb`、`dwr/drb`、`rvb_se/rvb_ema`。

## Head 任务头变化

| 配置文件 | 功能 | 适用场景 |
| --- | --- | --- |
| `yolo11n-mm-mid-seg.yaml` | 将标准 Detect 头替换为 Segment 头 | RGB+X 实例分割或需要目标轮廓掩码的任务 |
| `yolo11n-mm-obb.yaml` | 将检测头替换为 OBB 旋转框头 | 遥感、航拍、文本、船舶、倾斜车辆等旋转目标 |
| `Head/yolo11n-mm-mid-lscd.yaml` | LSCD 轻量检测头 | 需要降低检测头计算量或端侧部署 |
| `Head/yolo11n-mm-mid-seamhead.yaml` | SEAM 检测头 | 遮挡、弱纹理、小目标场景中增强检测头表达 |
| `Head/yolo11n-mm-mid-seg-lscd.yaml` | LSCD 分割头 | 分割任务中兼顾轻量化和多模态特征 |

## 跨版本基线

| 目录 | 配置 | 用途 |
| --- | --- | --- |
| `v5` | `yolov5-mm-early.yaml`、`yolov5-mm-mid.yaml` | 对比 YOLOv5 结构下早期/中期融合表现 |
| `v8` | `yolov8-mm-early.yaml`、`yolov8-mm-mid.yaml` | 对比 YOLOv8 C2f 结构和 v8Detect 多模态版本 |
| `v9` | `yolov9c-mm-early.yaml`、`yolov9c-mm-mid.yaml`、`yolov9c-mm-rd.yaml` | 对比 YOLOv9c 多模态、RD 注入策略 |
| `v10` | `yolov10n-mm-early.yaml`、`yolov10n-mm-mid.yaml` | 对比 YOLOv10 的多模态早期/中期融合和 v10Detect |

跨版本配置适合做论文或工程评估中的横向基线：同一数据、同一训练策略下比较 YOLOv5/v8/v9/v10/v11 多模态改造的精度、速度、显存和部署难度。

## 应用场景选型速查

| 应用场景 | 推荐优先尝试 |
| --- | --- |
| 通用 RGB+IR/RGB+Depth 检测 | `yolo11n-mm-mid.yaml`、`change/yolo11n-mm-mid-cam.yaml`、`change/yolo11n-mm-mid-msaa.yaml` |
| 严格配准且算力有限 | `yolo11n-mm-early.yaml`、`yolo11n-mm-asymmetric.yaml` |
| 夜间行人/低照交通 | `change/yolo11n-deyolo.yaml`、`change/yolo11n-mm-mid-unirgb-ir.yaml`、`change/yolo11n-mm-mid-unirgb-ir-cgcmf.yaml` |
| 小目标密集检测 | `yolo11n-mm-mid-p2.yaml`、`yolo11n-mm-mid-p2-asf.yaml`、`Neck/yolo11n-mm-mid-soep.yaml`、`Neck/yolo11n-mm-mid-soep-rfpn.yaml` |
| 遥感/航拍/多尺度目标 | `yolo11n-mm-mid-fp3-5.yaml`、`yolo11n-mm-obb.yaml`、`extraction/*dattention*`、`extraction/*dlka*`、`extraction/*msblock*` |
| 工业缺陷/纹理检测 | `extraction/*wtconv*`、`extraction/*ffcm*`、`change/yolo11n-mm-mid-edffn.yaml`、`change/yolo11n-mm-mid-hfp.yaml` |
| 背景复杂、误检多 | `change/yolo11n-mm-mid-gcbam.yaml`、`change/yolo11n-mm-mid-tsa.yaml`、`change/yolo11n-mm-mid-msc.yaml` |
| 边缘设备实时部署 | `extraction/*faster*`、`extraction/*pconv*`、`extraction/*ghostdynamicconv*`、`Head/yolo11n-mm-mid-lscd.yaml` |
| 辅助模态噪声大 | `Neck/yolo11n-mm-mid-mcf.yaml`、`yolo11n-mm-residual.yaml`、`yolo11n-mm-late-ref.yaml`、`change/yolo11n-mm-mid-fcmcomp.yaml` |

## 推荐消融顺序

1. 建立标准基线：训练 `yolo11n-mm-mid.yaml`，记录 mAP、速度、显存和小/中/大目标指标。
2. 判断主要瓶颈：小目标差选 P2/SOEP；背景误检多选注意力/门控；速度不足选轻量 extraction 或 LSCD。
3. 一次只替换一类模块：先改融合尺度或 Neck，再改 `change` 融合模块，最后做 `extraction` 特征提取替换。
4. 记录代价：每个配置同时记录参数量、FLOPs、显存、吞吐、训练稳定性，不只看精度。
5. 做同类内对比：例如 `cam/ctf/msaa/msc` 之间比较融合能力，`faster/pconv/ghost` 之间比较速度，`p2/soep/p2-asf` 之间比较小目标收益。


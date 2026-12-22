视觉模型 Dyn / CINN 双平台测试汇总。YOLO11 采用 PaddleClas 的 YOLO11-cls-n 图像分类版。本轮在同一张 MetaX C500 上依次复测其余六个模型的训练和推理，沿用各模型原有脚本、数据配置和比较判据。A100 数值取各节链接的历史归档。DINOv3 的复测结论与原记录一致，该节仍展示原测量值。[DINOv3 复测及历史 A100 对照](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/dinov3_encoder/results/metax-c500/retest-2026-12-11/comparison-with-a100.json) · [YOLO11 分类对照](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/yolo11/results/bn-forward-blacklist-2026-12-11)

七个模型的同卡推理均通过各自判据。PP-YOLOE_plus-S 的主表默认配置对照历史 A100 时，top-50 检测分数超阈值；补充对照中设置 `MCDNN_TF32_OVERRIDE=0` 后，分数差降至约 1e-6 并通过判据，见该模型说明。DINOv3 和 YOLO11-cls-n 的 505 步训练通过逐步 Loss 检查。旧版 MetaX CINN 上，StarNet-S4 和 PP-YOLOE_plus-S 曾出现 NaN，PP-OCRv4_server_det 曾触发损失断言。本轮三者均跑满计划步数，Loss 全部有限，同卡 Dyn/CINN 训练轨迹仍超容差。

[五个训练轨迹未对齐模型的实现核查](vision_implementation_audit_2026-12-14.md)在 MetaX 上复现了 mcDNN 卷积权重梯度的确定性问题。关闭 grid reduce 后五个模型的单批 Dyn/CINN 梯度差均未明显缩小。StarNet 的差异主要受到 ReLU6 反向分支影响。该诊断没有重跑完整训练，保留下方原始表格和曲线。

表格口径

- **主表按约定格式展示**：前四列保留 MetaX、NV 的 Dyn/CINN 训练 Loss；“训练误差”为两端 CINN Loss 的相对差。主表其余推理、耗时、FPS 和提升列均为 **MetaX C500** 的结果。每个模型随后单列 **A100 补充表**，展示主表未列出的 A100 推理及性能数据。各表均为一行标题、一行数据。有两次 MetaX 推理测量的模型，主表取首次测量，说明中并列两次结果。
- **训练 Loss**：DINOv3、YOLO11-cls-n 取各自 505 步训练的**末步 Loss**；其余五个模型沿用之前汇总的**最后 50 条日志 Loss 的算术均值**。训练误差为 `abs(MetaX CINN Loss − NV CINN Loss) / abs(NV CINN Loss)`，以小数表示；它只概括表中 Loss 差异，不能代替全训练轨迹通过判定。中断运行不与完成运行计算该误差。
- **训练 Loss 曲线** 每个模型在同一坐标轴上叠加 MetaX Dyn、MetaX CINN、A100 Dyn、A100 CINN 四条逐步训练 Loss，数据与主表对应。四组均跑满计划步数，Loss 全部有限。横轴沿用日志步号，曲线直接使用日志记录值。两个 OCR 标准入口的日志本身使用 20 步平滑窗口，OCR 识别的纵轴采用对数刻度。
- **推理 Dyn / CINN 值**为主输出的最大绝对值。YOLO11-cls-n 取分类头的原始 logits，PP-YOLOE 取检测分数。推理误差为同平台 Dyn/CINN 的逐元素最大绝对差，PP-YOLOE 例外，取排序后的 top-50 分数最大差。这里衡量数值一致性，不是分类准确率、mAP 或 OCR 识别率；推理使用初始官方权重，不能据此认定失败训练的产物可用。
- DINOv3 和 YOLO11-cls-n 的推理均预热 10 次，取随后 200 次同步前向的耗时中位数。训练均排除前 5 步，取后 500 步的同步耗时中位数。训练 FPS 按 `batch_size×1000/步耗时中位数（ms）` 计算，DINOv3 的 batch 为 4，YOLO11-cls-n 为 16。其余五个模型的推理耗时取归档 `steady_batch_ms`，即 5 次预热后 50 次执行的平均耗时；训练 FPS 取原日志 `ips` 去掉前 5 条后的中位数，单位为图像/秒，保留实际 batch 大小。
- 推理提升为 `(Dyn_ms/CINN_ms−1)×100%`，训练提升为 `(CINN_FPS/Dyn_FPS−1)×100%`。**† 表示训练性能仅作耗时参考：该组尚未通过完整训练数值对齐，或归档没有全轨迹阈值验证。**中断或出现 NaN 的运行，其 CINN FPS 和训练提升不报告；进程返回码为 0 也不能替代数值检查。`N/A` 的具体原因在模型说明中给出。
- 六个模型的 MetaX 复测使用 Paddle `3.5.0.dev20261207+68a13f1cb72`、物理卡 0，CPU governor 为 `performance`。环境清单记录了加载的 CINN 和 MetaX 插件二进制指纹。本轮保留各模型自己的 BN 和 TF32 设置。DINOv3 和后五个模型的早期归档推理环境为 A100 `3.5.0.dev20261116+10a99906f58`、MetaX `3.5.0.dev20261127+a5742fbc676`。后五个模型的早期训练日志缺少逐次框架版本。此前重跑的 OCR 检测及 PP-YOLOE 的 MetaX 训练记录同时保存了版本串 `3.5.0.dev20261127+a5742fbc676` 和实测的 Paddle 提交 `e104051d09bb378120fd2416a02bb4b03b0d10b7`。YOLO11-cls-n 使用本节列出的实测环境。DINOv3 和 YOLO11-cls-n 的记录均包含库级 TF32 开关。跨模型引用性能时需要考虑版本、批次、计时方式和时钟状态。
- 后五个 PaddleX 模型的推理基线：官方导出模型通过 `paddle.jit.load()` 加载为 `TranslatedLayer`，Dyn 在 `no_grad` 下直接调用，CINN 对同一模型执行 `to_static(full_graph=True, backend="CINN")`。训练则调用 PaddleClas、PaddleOCR 或 PaddleDetection 的对应模型源码。

# DINOv3 (encoder)

## 说明

采用 PaddleClas PR #3401 的固定源码提交 `1ce866e67db55ae21761acbf7df1d3f466fe0936`，完整 ViT-S/16 encoder，12 层、384 维、4 个 register token，输入 224×224。推理比较 4 张留出图的全部 201 个归一化 token。训练使用同一官方 encoder 权重，附加固定种子初始化的 1000 类线性头，对 10 类共 40 张固定图像进行 505 步监督 CE 微调。batch=4，AdamW，lr=2e-6。该 Loss 属于监督微调，不能用作 DINO 自监督预训练 Loss。 [GitHub 模型目录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/main/dinov3_encoder)

- **出现的问题与处理**：最初跨平台 encoder 输出最大差约 0.01243；逐层定位到首个 patch Conv2D。独立卷积对照显示，仅关闭 Paddle TF32 flags 仍未关闭该 legacy 路径的 mcDNN TF32；增加 `MCDNN_TF32_OVERRIDE=0` 后，卷积相对 FP64 的最大差由 0.00490084 降至 9.18812e-6。正式结果使用修正后的配置；未改变卷积表达式，也未屏蔽 CINN 算子。
- **当前结果**：两端 Dyn/CINN 及跨平台同模式的全部 505 步训练均通过 `atol=1e-3, rtol=1%`；4 张图的完整推理输出通过 `atol=rtol=1e-4`。跨平台 Dyn/CINN 推理最大差分别为 6.55651e-6 / 6.25849e-6。此处使用正式结果，不混入 `default-math` 或 `paddle-flags-only` 定位实验。性能来自单次进程内采样，未锁 GPU 时钟。
- **四组训练轨迹** 四条曲线同步下降，前 50 步均值都约为 6.84，末 50 步均值为 5.369–5.381。各步最高与最低 Loss 的最大差为 0.01707（步 405，MetaX Dyn 与 A100 Dyn），四条曲线两两比较均通过原逐步容差。 [MetaX 训练数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/dinov3_encoder/results/metax-c500) · [A100 训练数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/dinov3_encoder/results/a100)

## 结果

**主表（推理及性能为 MetaX）**

| MetaX Dyn Loss | MetaX CINN Loss | NV Dyn Loss | NV CINN Loss | 训练误差 | 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5.381611 | 5.370545 | 5.365979 | 5.374174 | 0.000675 | 9.129635 | 9.129636 | 4.5598e-06 | 9.45 | 3.36 | 180.90% | 112.12 | 213.74 | 90.63% |

**A100 补充表（推理及性能）**

| 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 9.129636 | 9.129639 | 4.2021e-06 | 13.58 | 3.10 | 337.71% | 72.78 | 199.77 | 174.47% |

![DINOv3 (encoder) 的 MetaX Dyn、MetaX CINN、A100 Dyn、A100 CINN 四条逐步训练 Loss（同一坐标轴）](../dinov3_encoder/results/metax-c500/training-loss-metax-a100.png)

GitHub 对应文件：[测试说明与运行命令](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/dinov3_encoder/run_model.md) · [Dyn 入口](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/dinov3_encoder/run_model.sh) · [CINN 入口](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/dinov3_encoder/run_model_cinn.sh) · [双平台比较数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/dinov3_encoder/results/comparison.json) · [MetaX 训练日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/dinov3_encoder/results/metax-c500/cinn-train/run.log) · [A100 训练日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/dinov3_encoder/results/a100/cinn-train/run.log) · [mcDNN 精度定位](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/dinov3_encoder/results/metax-c500/patch-conv-diagnostic/README.md)。

# YOLO11-cls-n

## 说明

使用 PaddleClas 的 YOLO11-cls-n 图像分类模型，保留 1000 类分类头。两端加载相同的官方权重、224×224 输入和逐步批次索引。训练覆盖 10 类共 320 张图，推理使用独立的 16 张图，覆盖 14 类。这批图像用于检验两端的数值一致性。[固定版本的上游分类模型](https://github.com/PaddlePaddle/PaddleClas/blob/0d029b6b57b169a7c5c4896ed94be057c5be6f67/ppcls/arch/backbone/model_zoo/yolo11.py) · [输入清单](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/yolo11/data/manifest.json) · [GitHub 模型目录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/main/yolo11)

- **本轮对照** 在每端同一张卡上重跑 BN 前向黑名单关闭、保留两种配置，分别测 Dyn/CINN 训练和推理。关闭时允许分解 BN，保留时加入 `pd_op.batch_norm` 和 `pd_op.batch_norm_`。权重、输入、批次、FP32、batch 16、seed、AdamW（lr=1e-5）、全网 CINN、TF32 关闭和确定性卷积设置均相同。两种配置均沿用框架默认 grid reduce，`FLAGS_deny_cinn_ops` 为空。[模型说明](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/yolo11/run_model.md) · [成对复现脚本](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/yolo11/run_bn_comparison.sh)
- **测试环境** MetaX C500 使用 Paddle `3.5.0.dev20261207+68a13f1cb72`（卡 0），A100 使用 Paddle `3.5.0.dev20261116+10a99906f58`（卡 4）。两端 CPU governor 均为 `performance`。训练 5 步预热、500 步计时，推理 10 次预热、200 次计时。[运行条件](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/yolo11/results/bn-forward-blacklist-2026-12-11/README.md#实际执行时间与条件)
- **精度** 同平台 Dyn/CINN、同模式跨平台、同卡同模式黑名单开关，全部 505 个 loss 点均通过训练阈值。所有 16×1000 个 logits 和概率通过推理阈值，16 张图逐张 top-1 一致，其中 9 张正确。关闭黑名单后，跨平台 CINN 的最大逐步 Loss 绝对差为 4.0293e-05，logits 最大绝对差为 2.861e-05。[全部精度比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/yolo11/results/bn-forward-blacklist-2026-12-11/README.md#双平台结果)
- **黑名单对性能的影响** 从保留切到关闭时，MetaX C500 的 CINN 训练吞吐从 1032.71 到 1080.40 张/秒（+4.62%），推理从 5.127 到 3.926 ms/批（速度 +30.59%）。A100 的 CINN 训练吞吐从 797.43 到 819.98 张/秒（+2.83%），推理从 3.153 到 2.412 ms/批（速度 +30.72%）。每种配置各测一次，A100 Dyn 训练吞吐也变动了 +9.57%，小幅训练增益需结合该波动解读。[开关直接对比](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/yolo11/results/bn-forward-blacklist-2026-12-11/README.md#黑名单对精度与性能的影响)
- **MetaX 执行路径** 关闭黑名单后，训练一步中 39 个 BN 方差计算分布于 37 次前向统计量 kernel 启动，其中 7 次执行修复后的跨 block grid reduce，另有 7 次协同启动带 BN 反向来源。保留黑名单时 BN 前向归约的协同启动为 0。关闭黑名单的推理使用运行均值和方差，两次前向共 92 次 JIT 启动，均为普通启动。 [执行证据与诊断日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/yolo11/results/bn-forward-blacklist-2026-12-11/README.md#metax-上-bn-与-grid_reduce-的执行证据)
- **日志提示** BN 缓存形状提示的次数及原始日志已按平台、策略归档，8 次正式训练均完成。此前元数据采集遇到的内部 flag 读取异常也保留在历史目录中。[本轮详细归档](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/yolo11/results/bn-forward-blacklist-2026-12-11/README.md) · [历史元数据异常](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/yolo11/results/metax-c500/history/2026-12-10-metadata/dynamic-train/data/failure.json)
- **四组训练轨迹** 在主表关闭 BN 前向黑名单的配置下，四条曲线从前 50 步均值 3.137 降至末 50 步均值 0.234，显示时几乎完全重合。步 291 的四组间距最大，MetaX Dyn 与 A100 Dyn 相差 4.1127e-05，全部 505 步的两两比较均通过原逐步容差。 [MetaX 训练数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/yolo11/results/bn-forward-blacklist-2026-12-11/off/metax-c500) · [A100 训练数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/yolo11/results/bn-forward-blacklist-2026-12-11/off/a100)

## 结果

**去掉黑名单，主表（推理及性能为 MetaX C500）**

| MetaX Dyn Loss | MetaX CINN Loss | NV Dyn Loss | NV CINN Loss | 训练误差 | 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.124018297 | 0.124018267 | 0.124021515 | 0.124021702 | 2.7694e-05 | 21.150341034 | 21.150339127 | 1.2398e-05 | 5.467 | 3.926 | 39.25% | 829.84 | 1080.40 | 30.19% |

**去掉黑名单，A100 补充表**

| 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 21.150344849 | 21.150341034 | 9.5367e-06 | 7.000 | 2.412 | 190.24% | 596.20 | 819.98 | 37.53% |

![YOLO11-cls-n 的 MetaX Dyn、MetaX CINN、A100 Dyn、A100 CINN 四条逐步训练 Loss（同一坐标轴）](../yolo11/results/bn-forward-blacklist-2026-12-11/off/training-loss-metax-a100.png)

[本轮黑名单对照与 MetaX 执行证据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/yolo11/results/bn-forward-blacklist-2026-12-11/README.md) · [关闭黑名单双平台比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/yolo11/results/bn-forward-blacklist-2026-12-11/off/comparison.json) · [保留黑名单双平台比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/yolo11/results/bn-forward-blacklist-2026-12-11/on/comparison.json) · [原始基线](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/yolo11/results/comparison.json)

# MobileNetV4_hybrid_large

## 说明

PaddleX 官方分类模型，PaddleClas 训练。flowers 102 类示例集，batch=64，32 epoch，共 512 条逐步 Loss。推理使用官方 448×448 导出模型。两种训练模式共用 `train_config.yaml`、224 裁剪和 seed=42。当前训练脚本默认开启确定性卷积设置。 [GitHub 模型目录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/main/mobilenetv4_hybrid_large)

- **出现的问题与处理**：官方推理图使用 224 输入会发生 reshape 尺寸不匹配，推理保持 448。MetaX 在 384/448 训练分辨率下出现 `MCDNN_STATUS_NOT_SUPPORTED`，穷举卷积算法搜索未解决，训练统一改为 224；因此训练性能只代表这一裁剪配置。高强度 TimmAutoAugment 曾触发 PIL `posterize` bits 越界，配置改为 `rand-m1-mstd0.5-inc1`。
- **训练精度** Dyn、CINN 均正常完成 512 步，全部 Loss 有限。按 `0.001 + 0.01 × abs(Dyn Loss)`，主表所用的复测有 322/512 步超限，按相同口径复核旧 MetaX 归档为 288/512 步。这两次归档只记录了 Loss，后续诊断另行记录了逐批输入指纹。[新旧训练轨迹比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/mobilenetv4_hybrid_large/results/metax-c500/retest-2026-12-11/training-retest.json)
- **尖峰定位** 两个平台各自的 Dyn/CINN 都使用了相同的初始权重、增强图像和混合标签。只把 AdamW 峰值学习率从 0.13 降到 0.001，MetaX 的单批 Loss 峰值从 52.84（Dyn）和 55.01（CINN）降至约 4.985，A100 从 48.78（Dyn）和 52.88（CINN）降至约 4.983。四组末 50 批均值由 4.618–4.641 降至 2.196–2.285。低学习率下，同卡两种模式仍分别有 433/512（MetaX）、277/512（A100）个日志点超过原门槛。主报告图中每点为本 epoch 截至该批的加权平均。[双平台学习率对照和单批原值](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/mobilenetv4_hybrid_large/results/training-alignment-2026-12-11/README.md)
- **MetaX 的首处偏差** 两次 Dyn 的第一个不同输出出现在注意力层 `blocks.10.key_proj` 的 1×1 卷积。固定真实输入和权重，K、V 投影各重复 64 次，默认环境下分别得到 64 种输出，关闭 mcDNN TF32 后各得到一种。整网首批两次 Dyn 的 419 个叶子层前向输出随之全部一致，首卷积权重梯度仍有 3.34e-6 的最大绝对差。[逐层记录和独立卷积回放](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/mobilenetv4_hybrid_large/results/metax-c500/training-alignment-2026-12-11)
- **推理精度与性能** 同卡逐元素最大绝对差为 9.6463e-05，对照 A100 的 Dyn、CINN 最大差为 0.0003994 和 0.00039057，均低于 `2e-3`。历史 Dyn / CINN 为 17.085 / 7.574 ms，本轮首次为 15.302 / 9.318 ms，另起进程复测为 12.511 / 7.834 ms。CINN 相对同次 Dyn 的推理提升，历史为 125.57%，本轮两次为 64.21%、59.71%。[第二次推理比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/mobilenetv4_hybrid_large/results/metax-c500/retest-2026-12-11/inference-repeat/inference-retest.json)
- **计时波动** 本轮两次 CINN 相对 Dyn 的提升都小于历史一次测量。第二次的两种模式都比第一次快，CINN 绝对耗时也接近历史值。历史 A100 归档记录中 GPU 时钟在 1095 和 1410 MHz 间变化，本表沿用当次测量值。[模型及历史测试说明](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/mobilenetv4_hybrid_large/README.md)
- **MetaX 的 mcDNN TF32 性能对照** 两端默认训练峰值学习率均为 0.13。C500 未设置开关时，CINN 的训练吞吐比 Dyn 高 10.93%，稳态推理提升 66.59%。设为 `MCDNN_TF32_OVERRIDE=0` 后，Dyn 和 CINN 的推理时延分别为 23.344 和 18.734 ms，三轮均为 CINN 更快，按中位数提升 24.61%。关闭开关后的训练吞吐首轮为 Dyn 247.02、CINN 247.58 图像/秒（+0.23%），交换顺序重跑为 Dyn 243.34、CINN 265.20 图像/秒（+8.98%）。计入启动、编译和模型保存后，两次完整训练均为 Dyn 更早结束。[完整配置、冷启动与逐次日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/mobilenetv4_hybrid_large/results/metax-c500/mcdnn-tf32-performance-2026-12-11/README.md)
- **异常低速复查** 再跑一轮 Dyn 和两轮 CINN，各完成 512 步：Dyn 为 247.64 图像/秒，CINN 为 261.40、262.49（+5.56%、+6.00%）。434 个训练秒采样的核心 / MC 时钟均为 1125 / 1800 MHz，未观察到活动限频。旧的 247.58 低速未复现，按约定暂记为偶发降频；旧运行缺少连续时钟，不能直接证实具体原因。关闭 TF32 后仍有 312/512、270/512 个日志 Loss 点超出同卡判据，精度状态继续为未对齐。[连续硬件记录与复测结果](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/mobilenetv4_hybrid_large/results/metax-c500/mcdnn-clocks-2026-12-11/README.md)
- **四组训练轨迹** **A100 Dyn 的中段峰值最高**（步 112，48.78）。MetaX CINN 在步 145 达到 44.96，MetaX Dyn 在步 151 达到 36.36，A100 CINN 在步 177 达到 37.54。四组尖峰错开，末 50 步均值回到 4.616–4.638，接近 102 类均匀预测的交叉熵 `ln(102) ≈ 4.625`。训练阶段关闭了验证，分类效果仍待核验。 [MetaX 训练数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/mobilenetv4_hybrid_large/results/metax-c500/retest-2026-12-11) · [A100 训练数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/mobilenetv4_hybrid_large/results/a100)

## 结果

**主表（MetaX 复测，NV Loss 沿用 A100 归档）**

| MetaX Dyn Loss | MetaX CINN Loss | NV Dyn Loss | NV CINN Loss | 训练误差 | 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4.630446 | 4.627238 | 4.615777 | 4.637909 | 0.002301 | 0.163093 | 0.163102 | 9.6463e-05 | 15.30 | 9.32 | 64.21% | 279.89 | 312.19 | 11.54%† |

**A100 补充表（历史归档）**

| 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.163492 | 0.163492 | 4.4703e-08 | 11.70 | 9.87 | 18.53% | 371.71 | 420.64 | 13.16%† |

![MobileNetV4_hybrid_large 的 MetaX Dyn、MetaX CINN、A100 Dyn、A100 CINN 四条逐步训练 Loss（同一坐标轴）](../mobilenetv4_hybrid_large/results/metax-c500/retest-2026-12-11/training-loss-metax-a100.png)

[MetaX 详细归档](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/mobilenetv4_hybrid_large/results/metax-c500/retest-2026-12-11) · [训练对照数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/mobilenetv4_hybrid_large/results/metax-c500/retest-2026-12-11/training-retest.json) · [推理对照数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/mobilenetv4_hybrid_large/results/metax-c500/retest-2026-12-11/inference-retest.json) · [训练入口](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/mobilenetv4_hybrid_large/train.sh) · [A100 归档](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/mobilenetv4_hybrid_large/results/a100)

# StarNet-S4

## 说明

PaddleX 官方 StarNet-S4 分类模型，PaddleClas 训练。输入 224×224，flowers 102 类示例集，batch=64，32 epoch，共 512 条 Loss，seed=42。当前脚本默认开启 `FLAGS_cudnn_deterministic=true`。历史复测证明固定种子但未开启确定性卷积时，同模式重跑也会分叉。 [GitHub 模型目录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/main/starnet_s4)

- **训练变化** 旧版 MetaX CINN 从零基 step 63 起出现 NaN，共 449 条。本轮使用仓库原训练入口，Dyn、CINN 均正常退出，512 个日志 Loss 全为有限值。最后 50 条均值分别为 1.785242 和 1.821082。本轮更换了框架构建，现有运行证据只能确认旧症状消失。[本轮 CINN 训练日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/starnet_s4/results/metax-c500/retest-2026-12-11/cinn-train/train.log) · [旧版 NaN 日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/starnet_s4/results/metax-c500/cinn-train/train.log)
- **训练精度** 以本轮 Dyn 为参考，362/512 步超出 `0.001 + 0.01 × abs(Dyn Loss)`，首次在零基 step 32，最大绝对差 0.32753。在线增强后的 minibatch 未逐批校验。A100 旧版同卡逐步 Loss 也超限。表中训练吞吐带 †，表示轨迹尚未对齐。[完整训练轨迹比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/starnet_s4/results/metax-c500/retest-2026-12-11/training-retest.json)
- **补充 mcDNN TF32 对照** 从原训练入口分别跑默认 / `MCDNN_TF32_OVERRIDE=0` 的 Dyn、CINN，各完成 512 步。四组实耗输入、初始优化器参数及学习率全部一致，日志 Loss 全有限；默认和关闭组均有 481/512 个点超限，首次分别为零基 29、28。关闭后末 50 条均值为 Dyn 1.766930、CINN 3.543939，说明只增加这个开关仍不能解决本轮训练未对齐。保留原 DropPath，尚未定位内部首处误差；诊断含张量核验，不更新主表的性能或替代双平台验收。[原始日志、参数与输入核验](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/starnet_s4/results/metax-c500/tf32-alignment-2026-12-11/README.md)
- **推理精度** 同卡 Dyn/CINN 最大绝对差 9.1065e-06。分别对照历史 A100 的 Dyn、CINN，最大差为 3.1045e-05 和 3.168e-05，三组均通过 `2e-3` 阈值。[推理输出比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/starnet_s4/results/metax-c500/retest-2026-12-11/inference-retest.json)
- **四组训练轨迹** **A100 Dyn 持续高于另外三组**。四组起初均下降，随后 A100 Dyn 回升。从日志步 64 到 511，连续 448 步的 A100 Dyn Loss 都比另外三组中最高的值还高 1 以上。到末 50 步，A100 Dyn 均值仍为 3.209，MetaX Dyn、MetaX CINN、A100 CINN 分别为 1.785、1.821、1.798。 [MetaX 训练数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/starnet_s4/results/metax-c500/retest-2026-12-11) · [A100 训练数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/starnet_s4/results/a100)

## 结果

**主表（MetaX 复测，NV Loss 沿用 A100 归档）**

| MetaX Dyn Loss | MetaX CINN Loss | NV Dyn Loss | NV CINN Loss | 训练误差 | 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.785242 | 1.821082 | 3.208595 | 1.798054 | 0.012808 | 0.112727 | 0.112730 | 9.1065e-06 | 17.08 | 6.98 | 144.54% | 416.93 | 498.09 | 19.47%† |

**A100 补充表（历史归档）**

| 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.112752 | 0.112752 | 2.0489e-08 | 9.09 | 5.11 | 77.95% | 495.90 | 568.74 | 14.69%† |

![StarNet-S4 的 MetaX Dyn、MetaX CINN、A100 Dyn、A100 CINN 四条逐步训练 Loss（同一坐标轴）](../starnet_s4/results/metax-c500/retest-2026-12-11/training-loss-metax-a100.png)

[MetaX 详细归档](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/starnet_s4/results/metax-c500/retest-2026-12-11) · [训练对照数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/starnet_s4/results/metax-c500/retest-2026-12-11/training-retest.json) · [推理对照数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/starnet_s4/results/metax-c500/retest-2026-12-11/inference-retest.json) · [训练入口](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/starnet_s4/train.sh) · [A100 归档](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/starnet_s4/results/a100)

# PP-OCRv4_server_det

## 说明

采用 PaddleOCR 的 DB 文本检测模型。沿用 200 张训练图、batch 4、640×640、10 个 epoch、seed 1024 及原有增强、确定性配置，推理输入为 960×960。CINN 沿用 `FLAGS_use_cinn=1`、`FLAGS_prim_all=true` 和 `Train.dy2st=True`。[CINN 参数与环境](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_det/results/metax-c500/retest-2026-12-11/cinn-train/launch.json) · [数据指纹](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_det/results/metax-c500/retest-2026-12-11/cinn-train/dataset-files.json) · [GitHub 模型目录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/main/ppocrv4_server_det)

- **训练变化** 旧版 CINN 两次分别在记录 254、403 条 Loss 后触发 `det_basic_loss.py` 中的 `assert loss <= 1`。本轮保留该断言，Dyn、CINN 都正常退出，500 条 Loss 均为有限值。[本轮 CINN 日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_det/results/metax-c500/retest-2026-12-11/cinn-train/train.log) · [旧版断言日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_det/results/metax-c500/cinn-train/train.log)
- **训练精度** 按原 `compare_train.py` 的判据（绝对容差 `0.001`、相对容差 `1%`，同卡比较以 CINN 日志值计算容差），418/500 步超限，首次在 step 39。主表对应的标准训练按批在线增强，其数据指纹覆盖原始文件，未逐批记录增强后的张量；后续开关诊断补充了逐批核验。吞吐按完整训练统计，精度仍待对齐。[逐步对照与超限步号](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_det/results/metax-c500/retest-2026-12-11/training-comparison.json)
- **补充 mcDNN TF32 对照** 默认 / `MCDNN_TF32_OVERRIDE=0` 的四次完整训练均完成 500 步，实际训练输入、验证输入、初始优化器参数与学习率一致，Loss 全有限。默认组 410/500 步超限，关闭组仍为 389/500。两次关闭组 CINN 的共同 450 步也有 352 条超限，说明除了模式间偏差，还存在同模式重复性问题；未定位首个不同算子。首次关闭组 CINN 在保存 checkpoint 时因临时盘不足中断，已从头补跑，失败前缀单独保留。本诊断不更新主表性能。[完整日志、验证 Hmean 与重复性对照](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_det/results/metax-c500/tf32-alignment-2026-12-11/README.md)
- **推理精度** 归档了完整的 MetaX 960×960 概率图。Dyn/CINN 逐元素最大绝对差 4.5093e-05，通过 `2e-3` 阈值。历史 A100 仅保留统计量，跨平台整图比较仍缺少 A100 原始输出。[推理对照](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_det/results/metax-c500/retest-2026-12-11/inference-retest.json) · [MetaX 概率图](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_det/results/metax-c500/retest-2026-12-11/cinn-infer/outputs.npz)
- **训练后验证** 最后一轮在示例验证集上的检测 Hmean，Dyn 为 0.6555，CINN 为 0.6723。下表推理误差另用初始官方权重测量。[Dyn 训练与验证日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_det/results/metax-c500/retest-2026-12-11/dynamic-train/train.log) · [CINN 训练与验证日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_det/results/metax-c500/retest-2026-12-11/cinn-train/train.log)
- **四组训练轨迹** 最大间距出现在步 308，两条 MetaX 轨迹同时高于两条 A100 轨迹。MetaX Dyn / CINN 为 2.143 / 2.224，A100 Dyn / CINN 为 1.336 / 1.542。进入尾段后高低顺序发生变化，末 50 步均值最高的是 A100 Dyn（1.737），最低的是 MetaX CINN（1.348）。 [MetaX 训练数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/ppocrv4_server_det/results/metax-c500/retest-2026-12-11) · [A100 训练数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/ppocrv4_server_det/results/a100)

## 结果

**主表（MetaX 复测，NV Loss 沿用 A100 归档）**

| MetaX Dyn Loss | MetaX CINN Loss | NV Dyn Loss | NV CINN Loss | 训练误差 | 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.441442 | 1.348357 | 1.736522 | 1.563521 | 0.137615 | 0.021618 | 0.021645 | 4.5093e-05 | 46.00 | 33.05 | 39.18% | 35.20 | 39.47 | 12.12%† |

**A100 补充表（历史归档）**

| 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| N/A | N/A | 6.7055e-08 | 84.87 | 80.68 | 5.19% | 24.46 | 26.63 | 8.88%† |

![PP-OCRv4_server_det 的 MetaX Dyn、MetaX CINN、A100 Dyn、A100 CINN 四条逐步训练 Loss（同一坐标轴）](../ppocrv4_server_det/results/metax-c500/retest-2026-12-11/training-loss-metax-a100.png)

[MetaX 详细归档](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/ppocrv4_server_det/results/metax-c500/retest-2026-12-11) · [训练对照数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_det/results/metax-c500/retest-2026-12-11/training-retest.json) · [推理对照数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_det/results/metax-c500/retest-2026-12-11/inference-retest.json) · [训练入口](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/train.sh) · [A100 归档](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/ppocrv4_server_det/results/a100)

# PP-OCRv4_server_rec

## 说明

官方文本识别模型的推理输入为 48×320，输出为 `[1,40,6625]` 的 FP32 识别概率。标准训练使用 PaddleOCR 示例集，保留多尺度 batch 8、5、4。主表 Loss 是标准日志里已平滑的总 Loss 的尾部 50 条均值，FPS 是原日志 `ips` 去掉前 5 条后的中位数。早期 A100 标准训练与 MetaX 有 537/789 步的 batch 大小不同，主表跨卡误差受采样顺序影响。[历史数据顺序核查](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/training_alignment_2026-12-09.md) · [GitHub 模型目录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/main/ppocrv4_server_rec)

- **标准训练** Dyn 和 CINN 均正常完成 789 步，最后验证准确率分别为 61.15%、61.15%，归一化编辑得分为 0.83197、0.82951。日志总 Loss 有 512/789 步超限。[标准训练及验证数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/retest-2026-12-11/training-retest.json)
- **历史 BN 故障** 旧构建在多尺度回放第 4 步出现 NaN，可用真实 `[5,128,24,160]` 输入单独复现动态 shape 下的 BN 错误。专项定位记录了实际驻留容量、协同启动和 grid sync 对前向归约的影响。[BN 单算子定位与硬件启动对照](../ppocrv4_server_rec/training_alignment_2026-12-09.md#66-c500-协同启动实测与调度容量错误2026-12-10)
- **BN 修复后的固定输入回放** 使用包含 cooperative launch 修复的已安装 MetaX 插件、`FLAGS_cinn_enable_grid_reduce=1`，保留 CINN 对 BN 的分解。两次都从相同权重完成 789 个训练批次、260 个验证批次，逐批核验张量和学习率，原始总 Loss、CTC 和 NRTR 分量全程有限。旧版第 4 步 NaN 本轮未复现，与此前专项复测一致。[运行库指纹](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/retest-2026-12-11/campaign.json) · [回放参数](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/retest-2026-12-11/commands-replay.json) · [修复专项对照](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/training_alignment_retest_2026-12-10.md)
- **固定输入的训练精度** 以本轮 MetaX Dyn 为参考，原始总 Loss 有 552/789 步超限，首次在第 94 步。Dyn / CINN 验证准确率为 62.16% / 63.46%。以归档的 A100 CINN 回放为参考，本轮 MetaX CINN 有 570/789 步超限，首次在第 107 步。阈值均为 `0.001 + 0.01 × abs(参考 Loss)`。[原始逐步 Loss、分量与验证比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/retest-2026-12-11/replay/comparison.json)
- **TF32 核查** 上述固定回放的 Dyn、CINN 均已设置 `MCDNN_TF32_OVERRIDE=0`、`NVIDIA_TF32_OVERRIDE=0`、`FLAGS_cudnn_allow_tf32=false` 和 `FLAGS_cublas_allow_tf32=false`，仍有 552/789 步超限，因此不能归因于漏关这个开关。此前同一 batch 的 20 步对照中，关闭这些开关确实使首步全参数梯度相对 L2 差由 4.98e-3 降至 1.06e-4，但不够解决完整多尺度训练的偏差；历史 BN NaN 是另一个已经单独定位的问题。[Dyn 环境](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/retest-2026-12-11/replay/dynamic/metadata.json) · [CINN 环境](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/retest-2026-12-11/replay/cinn/metadata.json) · [短程开关对照](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/training_alignment_2026-12-09.md)
- **固定输入的稳态训练吞吐** 每窗 72 个真实 batch、408 张图，预热一窗后计时三窗。MetaX Dyn / CINN 为 64.89 / 71.78 张/秒，CINN 提升 10.62%。此前同张量流的吞吐为 64.23 / 71.57 张/秒。此测量在设备上预加载输入，计时范围与主表的在线训练不同。[计时窗口与吞吐对照](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/retest-2026-12-11/benchmark/comparison.json)
- **推理精度与耗时** MetaX Dyn/CINN 最大绝对差为 0.00057399，对照历史 A100 的 Dyn、CINN 分别为 0.00049752 和 0.00059283，均低于 `2e-3`。历史 Dyn / CINN 为 7.158 / 4.496 ms，本轮首次为 6.099 / 5.136 ms，另起进程复测为 6.074 / 4.610 ms。CINN 相对同次 Dyn 的推理提升，历史为 59.23%，本轮两次为 18.76%、31.77%。[第二次推理比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/retest-2026-12-11/inference-repeat/inference-retest.json)
- **四组训练轨迹** 主表所用的标准训练日志在前段按平台分开。步 2 的 MetaX Dyn / CINN 为 43.169 / 43.167，A100 Dyn / CINN 为 78.737 / 78.745。同卡两种模式在这一步很接近。MetaX 两条曲线在后半程触底回升，末 50 步均值为 10.765 / 10.362，A100 为 9.893 / 9.667。两端标准训练的批次顺序存在差异，固定输入的对照见上文回放结果。 [MetaX 训练数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/ppocrv4_server_rec/results/metax-c500/retest-2026-12-11) · [A100 训练数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/ppocrv4_server_rec/results/a100)

## 结果

**主表（MetaX 复测，NV Loss 沿用 A100 归档）**

| MetaX Dyn Loss | MetaX CINN Loss | NV Dyn Loss | NV CINN Loss | 训练误差 | 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10.765200 | 10.362015 | 9.892554 | 9.667219 | 0.071871 | 0.891034 | 0.891118 | 0.00057399 | 6.10 | 5.14 | 18.76% | 79.82 | 92.91 | 16.40%† |

**A100 补充表（历史归档）**

| 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.891042 | 0.891042 | 5.3644e-07 | 5.13 | 4.68 | 9.74% | 68.07 | 73.53 | 8.02%† |

![PP-OCRv4_server_rec 的 MetaX Dyn、MetaX CINN、A100 Dyn、A100 CINN 四条逐步训练 Loss（同一坐标轴）](../ppocrv4_server_rec/results/metax-c500/retest-2026-12-11/training-loss-metax-a100.png)

[MetaX 详细归档](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/ppocrv4_server_rec/results/metax-c500/retest-2026-12-11) · [训练对照数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/retest-2026-12-11/training-retest.json) · [推理对照数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/retest-2026-12-11/inference-retest.json) · [训练入口](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/train.sh) · [A100 归档](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/ppocrv4_server_rec/results/a100)

# PP-YOLOE_plus-S

## 说明

采用 PaddleDetection 的 PP-YOLOE_plus-S，COCO 示例集按 4 类训练。沿用 batch 4、3 个 epoch、seed 1024，以及 `FLAGS_use_cinn=1`、`FLAGS_prim_all=true`、`Train.dy2st=True`。主表所用的两模式使用相同数据集文件，其在线增强张量未逐批校验；后续开关诊断已补充逐批核验。[启动参数](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppyoloe_plus_s/results/metax-c500/retest-2026-12-11/cinn-train/launch.json) · [数据指纹](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppyoloe_plus_s/results/metax-c500/retest-2026-12-11/cinn-train/dataset-files.json) · [GitHub 模型目录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/main/ppyoloe_plus_s)

- **训练变化** 本轮两种模式均正常退出，525 条 Loss 全部有限。原训练脚本下，第 3 条记录开始出现 NaN 的历史症状本轮未复现。按原比较脚本，同卡仍有 450/525 步超出 `atol=1e-3, rtol=1%`（以 CINN 值计算相对容差），首次在零基 step 29。[逐步训练比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppyoloe_plus_s/results/metax-c500/retest-2026-12-11/training-comparison.json) · [旧版 NaN 日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppyoloe_plus_s/results/metax-c500/cinn-train/train.log)
- **补充 mcDNN TF32 训练对照** 默认 / `MCDNN_TF32_OVERRIDE=0` 的四次训练均完成 525 步，实际训练输入、264 个验证批次、初始优化器参数与学习率逐项一致，Loss 全有限。默认组有 450/525 步超限，关闭组仍有 439/525 步，首次分别为零基 40、55。因此只关闭该开关仍不够解决训练偏差；末轮验证 AP 分别为默认 Dyn / CINN 0.654 / 0.675、关闭组 0.675 / 0.671。本诊断带输入采集，不用于更新主表性能。[完整开关对照](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppyoloe_plus_s/results/metax-c500/tf32-alignment-2026-12-11/README.md)
- **主表默认配置的推理精度** 两种模式在固定测试图上都输出 300 个框。排序后的 top-50 分数在同卡上的最大差为 0.0002763，通过 `1e-3` 阈值。分别对照历史 A100，Dyn 和 CINN 的最大差为 0.0019736 和 0.0020441，仍超阈值。该判据只覆盖框数及排序分数，框坐标和类别未逐框匹配。[同卡及跨卡推理比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppyoloe_plus_s/results/metax-c500/retest-2026-12-11/inference-retest.json)
- **补充 mcDNN TF32 推理对照** 同一固定输入、权重与 MetaX 环境下，默认组对历史 A100 的 Dyn / CINN top-50 分数最大差为 0.0019591 / 0.0020653；仅设 `MCDNN_TF32_OVERRIDE=0` 后降为 1.0580e-6 / 1.3411e-6，均通过 `1e-3`。同卡 Dyn/CINN 误差也由 4.2793e-4 降至 6.5565e-7。这一项推理分数偏差与开关有关，训练偏差仍未解决。关闭组单次稳态推理为 Dyn 21.849 / CINN 17.473 ms（CINN +25.04%）；A100 未重跑，判据仍只覆盖框数和排序分数。[固定输入、完整比较与性能](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppyoloe_plus_s/results/metax-c500/tf32-alignment-2026-12-11/README.md#固定输入推理对照)
- **推理性能** 历史 Dyn / CINN 为 13.382 / 8.766 ms，本轮首次为 14.169 / 10.114 ms，另起进程复测为 12.719 / 8.834 ms。CINN 相对同次 Dyn 的推理提升，历史为 52.65%，本轮两次为 40.10%、43.98%。[第二次推理比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppyoloe_plus_s/results/metax-c500/retest-2026-12-11/inference-repeat/inference-retest.json)
- **历史故障与本轮计时** 早期训练还曾在 260 条日志后因 BCE 收到 NaN 触发设备断言。本轮训练全程有限。推理第二次的 CINN 耗时接近旧值，第一轮观察到的绝对耗时增加未稳定复现。[早期训练日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/ppyoloe_plus_s/results/metax-c500/history/2026-11-24)
- **训练后验证** 最后一轮在示例验证集上的 bbox AP（IoU 0.50–0.95），Dyn 为 0.6610，CINN 为 0.6710。下表推理误差另用初始官方权重测量。[Dyn 训练与验证日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppyoloe_plus_s/results/metax-c500/retest-2026-12-11/dynamic-train/train.log) · [CINN 训练与验证日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppyoloe_plus_s/results/metax-c500/retest-2026-12-11/cinn-train/train.log)
- **四组训练轨迹** 四组总体下降，期间多次交叉。步 282 的 A100 Dyn 最高（3.386）、MetaX Dyn 最低（1.785），两条 CINN 在该步接近（MetaX 2.704，A100 2.699）。末 50 步均值在 MetaX 为 1.6084 / 1.6088（Dyn / CINN），A100 为 1.6997 / 1.6170。 [MetaX 训练数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/ppyoloe_plus_s/results/metax-c500/retest-2026-12-11) · [A100 训练数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/ppyoloe_plus_s/results/a100)

## 结果

**主表（MetaX 复测，NV Loss 沿用 A100 归档）**

| MetaX Dyn Loss | MetaX CINN Loss | NV Dyn Loss | NV CINN Loss | 训练误差 | 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.608427 | 1.608779 | 1.699703 | 1.617003 | 0.005086 | 0.405298 | 0.405048 | 0.00027627 | 14.17 | 10.11 | 40.10% | 53.71 | 66.21 | 23.28%† |

**A100 补充表（历史归档）**

| 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.405124 | 0.405125 | 5.6624e-07 | 9.66 | 6.47 | 49.22% | 50.26 | 50.92 | 1.32%† |

![PP-YOLOE_plus-S 的 MetaX Dyn、MetaX CINN、A100 Dyn、A100 CINN 四条逐步训练 Loss（同一坐标轴）](../ppyoloe_plus_s/results/metax-c500/retest-2026-12-11/training-loss-metax-a100.png)

[MetaX 详细归档](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/ppyoloe_plus_s/results/metax-c500/retest-2026-12-11) · [训练对照数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppyoloe_plus_s/results/metax-c500/retest-2026-12-11/training-retest.json) · [推理对照数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppyoloe_plus_s/results/metax-c500/retest-2026-12-11/inference-retest.json) · [训练入口](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/train.sh) · [A100 归档](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/ppyoloe_plus_s/results/a100)

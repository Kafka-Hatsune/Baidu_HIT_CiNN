视觉模型 Dyn / CINN 双平台测试汇总，更新于 2026-12-11。YOLO11 采用 PaddleClas 的 YOLO11-cls-n 图像分类版。12 月 11 日在同一张 MetaX C500 上依次复测其余六个模型的训练和推理，沿用各模型原有脚本、数据配置和比较判据。A100 数值取各节链接的历史归档。DINOv3 的复测结论与原记录一致，该节仍展示原测量值。[DINOv3 复测及历史 A100 对照](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/dinov3_encoder/results/metax-c500/retest-2026-12-11/comparison-with-a100.json) · [YOLO11 分类对照](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/main/yolo11/results/bn-forward-blacklist-2026-12-11)

七个模型的同卡推理均通过各自判据。PP-YOLOE_plus-S 对照历史 A100 时，top-50 检测分数仍超阈值。DINOv3 和 YOLO11-cls-n 的 505 步训练通过逐步 Loss 检查。旧版 MetaX CINN 上，StarNet-S4 和 PP-YOLOE_plus-S 曾出现 NaN，PP-OCRv4_server_det 曾触发损失断言。本轮三者均跑满计划步数，Loss 全部有限，同卡 Dyn/CINN 训练轨迹仍超容差。

表格口径：

- **测试日期与时间**：以下记录对应本报告实际引用的归档，不使用 Git 提交日期、报告生成日期或文件复制时间代替测试时间。每个模型的“说明”已列出两端训练/推理的 Dyn、CINN 时间，并直接链接到证据行。
- **时间精度与时区**：带 `launch.json.started_utc` 的条目使用 UTC 启动时间（北京时间加 8 小时）；带 `finished_utc` 的记录可复核实际起止区间。YOLO11-cls-n 的区间包括启动、编译（CINN）、预热、正式测量和保存输出，表中的稳态耗时仅取正式测量。本轮 MetaX 测试另存 `commands-*.json` 的 UTC 起止时间，各节换算为北京时间。旧条目标为“首日志”的时间取第一条带时间戳记录。旧日志未统一记录时区，保留原始时刻，不擅自转为北京时间；仅含月日的 GLOG 时间按本批归档的 2026 年列示。没有完整起止时间的运行，不能以日志最后一个时间戳推算总运行时长。

- **主表按约定格式展示**：前四列保留 MetaX、NV 的 Dyn/CINN 训练 Loss；“训练误差”为两端 CINN Loss 的相对差。主表其余推理、耗时、FPS 和提升列均为 **MetaX C500** 的结果。每个模型随后单列 **A100 补充表**，展示主表未列出的 A100 推理及性能数据。各表均为一行标题、一行数据。有两次 MetaX 推理测量的模型，主表取首次测量，说明中并列两次结果。
- **训练 Loss**：DINOv3、YOLO11-cls-n 取各自 505 步训练的**末步 Loss**；其余五个模型沿用之前汇总的**最后 50 条日志 Loss 的算术均值**。训练误差为 `abs(MetaX CINN Loss − NV CINN Loss) / abs(NV CINN Loss)`，以小数表示；它只概括表中 Loss 差异，不能代替全训练轨迹通过判定。中断运行不与完成运行计算该误差。
- **推理 Dyn / CINN 值**为主输出的最大绝对值。YOLO11-cls-n 取分类头的原始 logits，PP-YOLOE 取检测分数。推理误差为同平台 Dyn/CINN 的逐元素最大绝对差，PP-YOLOE 例外，取排序后的 top-50 分数最大差。这里衡量数值一致性，不是分类准确率、mAP 或 OCR 识别率；推理使用初始官方权重，不能据此认定失败训练的产物可用。
- DINOv3 和 YOLO11-cls-n 的推理均预热 10 次，取随后 200 次同步前向的耗时中位数。训练均排除前 5 步，取后 500 步的同步耗时中位数。训练 FPS 按 `batch_size×1000/步耗时中位数（ms）` 计算，DINOv3 的 batch 为 4，YOLO11-cls-n 为 16。其余五个模型的推理耗时取归档 `steady_batch_ms`，即 5 次预热后 50 次执行的平均耗时；训练 FPS 取原日志 `ips` 去掉前 5 条后的中位数，单位为图像/秒，保留实际 batch 大小。
- 推理提升为 `(Dyn_ms/CINN_ms−1)×100%`，训练提升为 `(CINN_FPS/Dyn_FPS−1)×100%`。**† 表示训练性能仅作耗时参考：该组尚未通过完整训练数值对齐，或归档没有全轨迹阈值验证。**中断或出现 NaN 的运行，其 CINN FPS 和训练提升不报告；进程返回码为 0 也不能替代数值检查。`N/A` 的具体原因在模型说明中给出。
- 12 月 11 日六个模型的 MetaX 复测使用 Paddle `3.5.0.dev20261207+68a13f1cb72`、物理卡 0，CPU governor 为 `performance`。环境清单记录了加载的 CINN 和 MetaX 插件二进制指纹。本轮保留各模型自己的 BN 和 TF32 设置。DINOv3 和后五个模型的早期归档推理环境为 A100 `3.5.0.dev20261116+10a99906f58`、MetaX `3.5.0.dev20261127+a5742fbc676`。后五个模型的早期训练日志缺少逐次框架版本。12 月 9 日重跑的 OCR 检测及 PP-YOLOE 的 MetaX 训练记录同时保存了版本串 `3.5.0.dev20261127+a5742fbc676` 和实测的 Paddle 提交 `e104051d09bb378120fd2416a02bb4b03b0d10b7`。YOLO11-cls-n 使用本节列出的实测环境。DINOv3 和 YOLO11-cls-n 的记录均包含库级 TF32 开关。跨模型引用性能时需要考虑版本、批次、计时方式和时钟状态。
- 后五个 PaddleX 模型的推理基线：官方导出模型通过 `paddle.jit.load()` 加载为 `TranslatedLayer`，Dyn 在 `no_grad` 下直接调用，CINN 对同一模型执行 `to_static(full_graph=True, backend="CINN")`。训练则调用 PaddleClas、PaddleOCR 或 PaddleDetection 的对应模型源码。

# DINOv3 (encoder)

## 说明

- **训练测试时间**：MetaX：Dyn [2026-12-08 13:00:07 UTC](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/dinov3_encoder/results/metax-c500/dynamic-train/launch.json#L2)（启动），CINN [2026-12-08 13:01:11 UTC](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/dinov3_encoder/results/metax-c500/cinn-train/launch.json#L2)（启动）；A100：Dyn [2026-12-08 12:38:49](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/dinov3_encoder/results/a100/dynamic-train/run.log#L1)（首日志），CINN [2026-12-08 12:39:29](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/dinov3_encoder/results/a100/cinn-train/run.log#L1)（首日志）。
- **推理测试时间**：MetaX：Dyn [2026-12-08 13:00:48 UTC](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/dinov3_encoder/results/metax-c500/dynamic-infer/launch.json#L2)（启动），CINN [2026-12-08 13:02:59 UTC](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/dinov3_encoder/results/metax-c500/cinn-infer/launch.json#L2)（启动）；A100：Dyn [2026-12-08 12:39:22](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/dinov3_encoder/results/a100/dynamic-infer/run.log#L1)（首日志），CINN [2026-12-08 12:41:18](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/dinov3_encoder/results/a100/cinn-infer/run.log#L1)（首日志）。
- **测试说明**：采用 PaddleClas PR #3401 的固定源码提交 `1ce866e67db55ae21761acbf7df1d3f466fe0936`，完整 ViT-S/16 encoder，12 层、384 维、4 个 register token，输入 224×224。推理比较 4 张留出图的全部 201 个归一化 token。训练使用同一官方 encoder 权重，附加固定种子初始化的 1000 类线性头，对 10 类共 40 张固定图像进行 505 步监督 CE 微调；batch=4，AdamW，lr=2e-6。该 Loss 属于监督微调，不能用作 DINO 自监督预训练 Loss。
- **出现的问题与处理**：最初跨平台 encoder 输出最大差约 0.01243；逐层定位到首个 patch Conv2D。独立卷积对照显示，仅关闭 Paddle TF32 flags 仍未关闭该 legacy 路径的 mcDNN TF32；增加 `MCDNN_TF32_OVERRIDE=0` 后，卷积相对 FP64 的最大差由 0.00490084 降至 9.18812e-6。正式结果使用修正后的配置；未改变卷积表达式，也未屏蔽 CINN 算子。
- **当前结果**：两端 Dyn/CINN 及跨平台同模式的全部 505 步训练均通过 `atol=1e-3, rtol=1%`；4 张图的完整推理输出通过 `atol=rtol=1e-4`。跨平台 Dyn/CINN 推理最大差分别为 6.55651e-6 / 6.25849e-6。此处使用正式结果，不混入 `default-math` 或 `paddle-flags-only` 定位实验。性能来自单次进程内采样，未锁 GPU 时钟。

## 结果

**主表（推理及性能为 MetaX）**

| MetaX Dyn Loss | MetaX CINN Loss | NV Dyn Loss | NV CINN Loss | 训练误差 | 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5.381611 | 5.370545 | 5.365979 | 5.374174 | 0.000675 | 9.129635 | 9.129636 | 4.5598e-06 | 9.45 | 3.36 | 180.90% | 112.12 | 213.74 | 90.63% |

**A100 补充表（推理及性能）**

| 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 9.129636 | 9.129639 | 4.2021e-06 | 13.58 | 3.10 | 337.71% | 72.78 | 199.77 | 174.47% |

GitHub 对应文件：[测试说明与运行命令](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/dinov3_encoder/run_model.md) · [Dyn 入口](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/dinov3_encoder/run_model.sh) · [CINN 入口](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/dinov3_encoder/run_model_cinn.sh) · [双平台比较数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/dinov3_encoder/results/comparison.json) · [MetaX 训练日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/dinov3_encoder/results/metax-c500/cinn-train/run.log) · [A100 训练日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/dinov3_encoder/results/a100/cinn-train/run.log) · [mcDNN 精度定位](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/dinov3_encoder/results/metax-c500/patch-conv-diagnostic/README.md)。

# YOLO11-cls-n

## 说明

- **模型与输入** 使用 PaddleClas 的 YOLO11-cls-n 图像分类模型，保留 1000 类分类头。两端加载相同的官方权重、224×224 输入和逐步批次索引。训练覆盖 10 类共 320 张图，推理使用独立的 16 张图，覆盖 14 类。这批图像用于检验两端的数值一致性。[固定版本的上游分类模型](https://github.com/PaddlePaddle/PaddleClas/blob/0d029b6b57b169a7c5c4896ed94be057c5be6f67/ppcls/arch/backbone/model_zoo/yolo11.py) · [输入清单](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/yolo11/data/manifest.json)
- **本轮对照** 2026-12-11 在每端同一张卡上重跑 BN 前向黑名单关闭、保留两种配置，分别测 Dyn/CINN 训练和推理。关闭时允许分解 BN，保留时加入 `pd_op.batch_norm` 和 `pd_op.batch_norm_`。权重、输入、批次、FP32、batch 16、seed、AdamW（lr=1e-5）、全网 CINN、TF32 关闭和确定性卷积设置均相同。两种配置均沿用框架默认 grid reduce，`FLAGS_deny_cinn_ops` 为空。[模型说明](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/yolo11/run_model.md) · [成对复现脚本](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/yolo11/run_bn_comparison.sh)
- **平台与测试时间** 均为 12 月 11 日北京时间。C500（Paddle `3.5.0.dev20261207+68a13f1cb72`，卡 0）关闭 11:05:45–11:12:35，保留 11:12:35–11:18:41。A100（Paddle `3.5.0.dev20261116+10a99906f58`，卡 4）关闭 11:06:48–11:14:19，保留 11:14:20–11:20:42。两端 CPU governor 均为 `performance`。训练 5 步预热、500 步计时，推理 10 次预热、200 次计时。[逐次起止与运行条件](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/yolo11/results/bn-forward-blacklist-2026-12-11/README.md#实际执行时间与条件)
- **精度** 同平台 Dyn/CINN、同模式跨平台、同卡同模式黑名单开关，全部 505 个 loss 点均通过训练阈值。所有 16×1000 个 logits 和概率通过推理阈值，16 张图逐张 top-1 一致，其中 9 张正确。关闭黑名单后，跨平台 CINN 的最大逐步 Loss 绝对差为 4.0293e-05，logits 最大绝对差为 2.861e-05。[全部精度比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/yolo11/results/bn-forward-blacklist-2026-12-11/README.md#双平台结果)
- **黑名单对性能的影响** 从保留切到关闭时，MetaX C500 的 CINN 训练吞吐从 1032.71 到 1080.40 张/秒（+4.62%），推理从 5.127 到 3.926 ms/批（速度 +30.59%）。A100 的 CINN 训练吞吐从 797.43 到 819.98 张/秒（+2.83%），推理从 3.153 到 2.412 ms/批（速度 +30.72%）。每种配置各测一次，A100 Dyn 训练吞吐也变动了 +9.57%，小幅训练增益需结合该波动解读。[开关直接对比](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/yolo11/results/bn-forward-blacklist-2026-12-11/README.md#黑名单对精度与性能的影响)
- **MetaX 执行路径** 关闭黑名单后，训练一步中 39 个 BN 方差计算分布于 37 次前向统计量 kernel 启动，其中 7 次执行修复后的跨 block grid reduce，另有 7 次协同启动带 BN 反向来源。保留黑名单时 BN 前向归约的协同启动为 0。关闭黑名单的推理使用运行均值和方差，两次前向共 92 次 JIT 启动，均为普通启动。 [执行证据与诊断日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/yolo11/results/bn-forward-blacklist-2026-12-11/README.md#metax-上-bn-与-grid_reduce-的执行证据)
- **日志提示** BN 缓存形状提示的次数及原始日志已按平台、策略归档，8 次正式训练均完成。12 月 10 日元数据采集曾遇到的内部 flag 读取异常也保留在历史目录中。[本轮详细归档](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/yolo11/results/bn-forward-blacklist-2026-12-11/README.md) · [历史元数据异常](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/yolo11/results/metax-c500/history/2026-12-10-metadata/dynamic-train/data/failure.json)

## 结果

**去掉黑名单，主表（推理及性能为 MetaX C500）**

| MetaX Dyn Loss | MetaX CINN Loss | NV Dyn Loss | NV CINN Loss | 训练误差 | 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.124018297 | 0.124018267 | 0.124021515 | 0.124021702 | 2.7694e-05 | 21.150341034 | 21.150339127 | 1.2398e-05 | 5.467 | 3.926 | 39.25% | 829.84 | 1080.40 | 30.19% |

**去掉黑名单，A100 补充表**

| 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 21.150344849 | 21.150341034 | 9.5367e-06 | 7.000 | 2.412 | 190.24% | 596.20 | 819.98 | 37.53% |

[本轮黑名单对照与 MetaX 执行证据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/yolo11/results/bn-forward-blacklist-2026-12-11/README.md) · [关闭黑名单双平台比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/yolo11/results/bn-forward-blacklist-2026-12-11/off/comparison.json) · [保留黑名单双平台比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/yolo11/results/bn-forward-blacklist-2026-12-11/on/comparison.json) · [12 月 10 日原始基线](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/yolo11/results/comparison.json)

# MobileNetV4_hybrid_large

## 说明

- **MetaX 测试时间** 12 月 11 日北京时间，训练 Dyn 12:38:16–12:48:52、CINN 12:48:52–13:02:05，推理 Dyn 11:51:14–11:51:43、CINN 11:51:43–11:55:20。[训练起止记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/mobilenetv4_hybrid_large/results/metax-c500/retest-2026-12-11/commands-training.json) · [推理起止记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/mobilenetv4_hybrid_large/results/metax-c500/retest-2026-12-11/commands-inference.json)
- **A100 归档时间** 训练 Dyn [2026-12-04 10:05:52](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/mobilenetv4_hybrid_large/results/a100/dynamic-train/train.log#L3)（首日志），CINN [2026-12-04 10:15:20](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/mobilenetv4_hybrid_large/results/a100/cinn-train/train.log#L4)（首日志）。推理 Dyn [2026-12-04 09:12:20](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/mobilenetv4_hybrid_large/results/a100/dynamic-infer/train.log#L1)（首日志），CINN [2026-12-04 09:08:12](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/mobilenetv4_hybrid_large/results/a100/cinn-infer/train.log#L1)（首日志）。旧日志取第一条时间戳，时区未标注。
- **测试说明**：PaddleX 官方分类模型，PaddleClas 训练；flowers 102 类示例集，batch=64，32 epoch，共 512 条逐步 Loss。推理使用官方 448×448 导出模型；两种训练模式共用 `train_config.yaml`、224 裁剪和 seed=42。当前训练脚本默认开启确定性卷积设置。
- **出现的问题与处理**：官方推理图使用 224 输入会发生 reshape 尺寸不匹配，推理保持 448。MetaX 在 384/448 训练分辨率下出现 `MCDNN_STATUS_NOT_SUPPORTED`，穷举卷积算法搜索未解决，训练统一改为 224；因此训练性能只代表这一裁剪配置。高强度 TimmAutoAugment 曾触发 PIL `posterize` bits 越界，配置改为 `rand-m1-mstd0.5-inc1`。
- **训练精度** Dyn、CINN 均正常完成 512 步，全部 Loss 有限。按 `0.001 + 0.01 × abs(Dyn Loss)`，本轮有 322/512 步超限，按相同口径复核旧 MetaX 归档为 288/512 步。增强后的训练输入未逐批核验。[新旧训练轨迹比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/mobilenetv4_hybrid_large/results/metax-c500/retest-2026-12-11/training-retest.json)
- **推理精度与性能** 同卡逐元素最大绝对差为 9.6463e-05，对照 A100 的 Dyn、CINN 最大差为 0.0003994 和 0.00039057，均低于 `2e-3`。历史 Dyn / CINN 为 17.085 / 7.574 ms，本轮首次为 15.302 / 9.318 ms，另起进程复测为 12.511 / 7.834 ms。CINN 相对同次 Dyn 的推理提升，历史为 125.57%，本轮两次为 64.21%、59.71%。[第二次推理比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/mobilenetv4_hybrid_large/results/metax-c500/retest-2026-12-11/inference-repeat/inference-retest.json)
- **计时波动** 本轮两次 CINN 相对 Dyn 的提升都小于历史一次测量。第二次的两种模式都比第一次快，CINN 绝对耗时也接近历史值。历史 A100 归档记录中 GPU 时钟在 1095 和 1410 MHz 间变化，本表沿用当次测量值。[模型及历史测试说明](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/mobilenetv4_hybrid_large/README.md)

## 结果

**主表（12 月 11 日 MetaX 复测，NV Loss 沿用 A100 归档）**

| MetaX Dyn Loss | MetaX CINN Loss | NV Dyn Loss | NV CINN Loss | 训练误差 | 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4.630446 | 4.627238 | 4.615777 | 4.637909 | 0.002301 | 0.163093 | 0.163102 | 9.6463e-05 | 15.30 | 9.32 | 64.21% | 279.89 | 312.19 | 11.54%† |

**A100 补充表（历史归档）**

| 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.163492 | 0.163492 | 4.4703e-08 | 11.70 | 9.87 | 18.53% | 371.71 | 420.64 | 13.16%† |

[MetaX 详细归档](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/main/mobilenetv4_hybrid_large/results/metax-c500/retest-2026-12-11) · [训练对照数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/mobilenetv4_hybrid_large/results/metax-c500/retest-2026-12-11/training-retest.json) · [推理对照数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/mobilenetv4_hybrid_large/results/metax-c500/retest-2026-12-11/inference-retest.json) · [训练入口](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/mobilenetv4_hybrid_large/train.sh) · [A100 归档](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/main/mobilenetv4_hybrid_large/results/a100)

# StarNet-S4

## 说明

- **MetaX 测试时间** 12 月 11 日北京时间，训练 Dyn 11:58:16–12:02:57、CINN 12:02:57–12:08:51，推理 Dyn 11:40:54–11:41:21、CINN 11:41:21–11:43:25。[训练起止记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/starnet_s4/results/metax-c500/retest-2026-12-11/commands-training.json) · [推理起止记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/starnet_s4/results/metax-c500/retest-2026-12-11/commands-inference.json)
- **A100 归档时间** 训练 Dyn [2026-12-04 09:51:11](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/starnet_s4/results/a100/dynamic-train/train.log#L3)（首日志），CINN [2026-12-04 09:55:16](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/starnet_s4/results/a100/cinn-train/train.log#L4)（首日志）。推理 Dyn [2026-12-04 09:14:42](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/starnet_s4/results/a100/dynamic-infer/train.log#L1)（首日志），CINN [2026-12-04 08:03:10](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/starnet_s4/results/a100/cinn-infer/train.log#L1)（首日志）。旧日志取第一条时间戳，时区未标注。
- **测试说明**：PaddleX 官方 StarNet-S4 分类模型，PaddleClas 训练；输入 224×224，flowers 102 类示例集，batch=64，32 epoch，共 512 条 Loss，seed=42。当前脚本默认开启 `FLAGS_cudnn_deterministic=true`；历史复测证明固定种子但未开启确定性卷积时，同模式重跑也会分叉。
- **训练变化** 旧版 MetaX CINN 从零基 step 63 起出现 NaN，共 449 条。本轮使用仓库原训练入口，Dyn、CINN 均正常退出，512 个日志 Loss 全为有限值。最后 50 条均值分别为 1.785242 和 1.821082。本轮更换了框架构建，现有运行证据只能确认旧症状消失。[本轮 CINN 训练日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/starnet_s4/results/metax-c500/retest-2026-12-11/cinn-train/train.log) · [旧版 NaN 日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/starnet_s4/results/metax-c500/cinn-train/train.log)
- **训练精度** 以本轮 Dyn 为参考，362/512 步超出 `0.001 + 0.01 × abs(Dyn Loss)`，首次在零基 step 32，最大绝对差 0.32753。在线增强后的 minibatch 未逐批校验。A100 旧版同卡逐步 Loss 也超限。表中训练吞吐带 †，表示轨迹尚未对齐。[完整训练轨迹比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/starnet_s4/results/metax-c500/retest-2026-12-11/training-retest.json)
- **推理精度** 同卡 Dyn/CINN 最大绝对差 9.1065e-06。分别对照历史 A100 的 Dyn、CINN，最大差为 3.1045e-05 和 3.168e-05，三组均通过 `2e-3` 阈值。[推理输出比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/starnet_s4/results/metax-c500/retest-2026-12-11/inference-retest.json)

## 结果

**主表（12 月 11 日 MetaX 复测，NV Loss 沿用 A100 归档）**

| MetaX Dyn Loss | MetaX CINN Loss | NV Dyn Loss | NV CINN Loss | 训练误差 | 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.785242 | 1.821082 | 3.208595 | 1.798054 | 0.012808 | 0.112727 | 0.112730 | 9.1065e-06 | 17.08 | 6.98 | 144.54% | 416.93 | 498.09 | 19.47%† |

**A100 补充表（历史归档）**

| 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.112752 | 0.112752 | 2.0489e-08 | 9.09 | 5.11 | 77.95% | 495.90 | 568.74 | 14.69%† |

[MetaX 详细归档](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/main/starnet_s4/results/metax-c500/retest-2026-12-11) · [训练对照数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/starnet_s4/results/metax-c500/retest-2026-12-11/training-retest.json) · [推理对照数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/starnet_s4/results/metax-c500/retest-2026-12-11/inference-retest.json) · [训练入口](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/starnet_s4/train.sh) · [A100 归档](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/main/starnet_s4/results/a100)

# PP-OCRv4_server_det

## 说明

- **MetaX 测试时间** 12 月 11 日北京时间，训练 Dyn 12:09:04–12:17:39、CINN 12:17:52–12:27:20，推理 Dyn 11:43:25–11:43:51、CINN 11:43:51–11:48:50。[训练起止记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/results/metax-c500/retest-2026-12-11/commands-training.json) · [推理起止记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/results/metax-c500/retest-2026-12-11/commands-inference.json)
- **A100 归档时间** 2026 年 12 月 4 日训练，Dyn 首日志 10:38:47，CINN 首日志 10:42:16。推理 Dyn [2026-12-04 09:21:15](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/results/a100/dynamic-infer/train.log#L1)（首日志），CINN [2026-12-04 08:45:47](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/results/a100/cinn-infer/train.log#L1)（首日志）。旧日志取第一条时间戳，时区未标注。
- **测试设置** 采用 PaddleOCR 的 DB 文本检测模型。沿用 200 张训练图、batch 4、640×640、10 个 epoch、seed 1024 及原有增强、确定性配置，推理输入为 960×960。CINN 沿用 `FLAGS_use_cinn=1`、`FLAGS_prim_all=true` 和 `Train.dy2st=True`。[CINN 参数与环境](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/results/metax-c500/retest-2026-12-11/cinn-train/launch.json) · [数据指纹](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/results/metax-c500/retest-2026-12-11/cinn-train/dataset-files.json)
- **训练变化** 旧版 CINN 两次分别在记录 254、403 条 Loss 后触发 `det_basic_loss.py` 中的 `assert loss <= 1`。本轮保留该断言，Dyn、CINN 都正常退出，500 条 Loss 均为有限值。[本轮 CINN 日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/results/metax-c500/retest-2026-12-11/cinn-train/train.log) · [12 月 9 日断言日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/results/metax-c500/cinn-train/train.log)
- **训练精度** 按原 `compare_train.py` 的判据（绝对容差 `0.001`、相对容差 `1%`，同卡比较以 CINN 日志值计算容差），418/500 步超限，首次在 step 39。标准入口按批在线增强，现有数据指纹覆盖原始文件，未逐批记录增强后的张量。吞吐按完整训练统计，精度仍待对齐。[逐步对照与超限步号](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/results/metax-c500/retest-2026-12-11/training-comparison.json)
- **推理精度** 归档了完整的 MetaX 960×960 概率图。Dyn/CINN 逐元素最大绝对差 4.5093e-05，通过 `2e-3` 阈值。历史 A100 仅保留统计量，跨平台整图比较仍缺少 A100 原始输出。[推理对照](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/results/metax-c500/retest-2026-12-11/inference-retest.json) · [MetaX 概率图](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/results/metax-c500/retest-2026-12-11/cinn-infer/outputs.npz)
- **训练后验证** 最后一轮在示例验证集上的检测 Hmean，Dyn 为 0.6555，CINN 为 0.6723。下表推理误差另用初始官方权重测量。[Dyn 训练与验证日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/results/metax-c500/retest-2026-12-11/dynamic-train/train.log) · [CINN 训练与验证日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/results/metax-c500/retest-2026-12-11/cinn-train/train.log)

## 结果

**主表（12 月 11 日 MetaX 复测，NV Loss 沿用 A100 归档）**

| MetaX Dyn Loss | MetaX CINN Loss | NV Dyn Loss | NV CINN Loss | 训练误差 | 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.441442 | 1.348357 | 1.736522 | 1.563521 | 0.137615 | 0.021618 | 0.021645 | 4.5093e-05 | 46.00 | 33.05 | 39.18% | 35.20 | 39.47 | 12.12%† |

**A100 补充表（历史归档）**

| 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| N/A | N/A | 6.7055e-08 | 84.87 | 80.68 | 5.19% | 24.46 | 26.63 | 8.88%† |

[MetaX 详细归档](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/main/ppocrv4_server_det/results/metax-c500/retest-2026-12-11) · [训练对照数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/results/metax-c500/retest-2026-12-11/training-retest.json) · [推理对照数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/results/metax-c500/retest-2026-12-11/inference-retest.json) · [训练入口](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/train.sh) · [A100 归档](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/main/ppocrv4_server_det/results/a100)

# PP-OCRv4_server_rec

## 说明

- **MetaX 测试时间** 12 月 11 日北京时间，训练 Dyn 13:02:05–13:04:12、CINN 13:04:12–13:08:15，推理 Dyn 11:55:20–11:55:50、CINN 11:55:50–11:58:16。[训练起止记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/results/metax-c500/retest-2026-12-11/commands-training.json) · [推理起止记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/results/metax-c500/retest-2026-12-11/commands-inference.json)
- **A100 归档时间** 训练 Dyn [2026-12-04 10:54:14](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/results/a100/dynamic-train/train.log#L8)（首日志），CINN [2026-12-04 10:55:45](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/results/a100/cinn-train/train.log#L10)（首日志）。推理 Dyn [2026-12-04 08:16:04](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/results/a100/dynamic-infer/train.log#L1)（首日志），CINN [2026-12-04 08:59:00](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/results/a100/cinn-infer/train.log#L1)（首日志）。旧日志取第一条时间戳，时区未标注。
- **测试设置** 官方文本识别模型的推理输入为 48×320，输出为 `[1,40,6625]` 的 FP32 识别概率。标准训练使用 PaddleOCR 示例集，保留多尺度 batch 8、5、4。主表 Loss 是标准日志里已平滑的总 Loss 的尾部 50 条均值，FPS 是原日志 `ips` 去掉前 5 条后的中位数。早期 A100 标准训练与 MetaX 有 537/789 步的 batch 大小不同，主表跨卡误差受采样顺序影响。[历史数据顺序核查](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/training_alignment_2026-12-09.md)
- **标准训练** Dyn 和 CINN 均正常完成 789 步，最后验证准确率分别为 61.15%、61.15%，归一化编辑得分为 0.83197、0.82951。日志总 Loss 有 512/789 步超限。[标准训练及验证数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/results/metax-c500/retest-2026-12-11/training-retest.json)
- **历史 BN 故障** 旧构建在多尺度回放第 4 步出现 NaN，可用真实 `[5,128,24,160]` 输入单独复现动态 shape 下的 BN 错误。专项定位记录了实际驻留容量、协同启动和 grid sync 对前向归约的影响。[BN 单算子定位与硬件启动对照](../ppocrv4_server_rec/training_alignment_2026-12-09.md#66-c500-协同启动实测与调度容量错误2026-12-10)
- **BN 修复后的固定输入回放** 12 月 11 日北京时间 Dyn 13:08:15–13:10:16、CINN 13:10:16–13:14:09。使用包含 cooperative launch 修复的已安装 MetaX 插件、`FLAGS_cinn_enable_grid_reduce=1`，保留 CINN 对 BN 的分解。两次都从相同权重完成 789 个训练批次、260 个验证批次，逐批核验张量和学习率，原始总 Loss、CTC 和 NRTR 分量全程有限。旧版第 4 步 NaN 本轮未复现，与 12 月 10 日专项复测一致。[运行库指纹](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/results/metax-c500/retest-2026-12-11/campaign.json) · [回放参数与时间](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/results/metax-c500/retest-2026-12-11/commands-replay.json) · [12 月 10 日修复专项对照](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/training_alignment_retest_2026-12-10.md)
- **固定输入的训练精度** 以本轮 MetaX Dyn 为参考，原始总 Loss 有 552/789 步超限，首次在第 94 步。Dyn / CINN 验证准确率为 62.16% / 63.46%。以 12 月 10 日 A100 CINN 回放为参考，本轮 MetaX CINN 有 570/789 步超限，首次在第 107 步。阈值均为 `0.001 + 0.01 × abs(参考 Loss)`。[原始逐步 Loss、分量与验证比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/results/metax-c500/retest-2026-12-11/replay/comparison.json)
- **固定输入的稳态训练吞吐** 每窗 72 个真实 batch、408 张图，预热一窗后计时三窗。MetaX Dyn / CINN 为 64.89 / 71.78 张/秒，CINN 提升 10.62%。12 月 10 日同张量流为 64.23 / 71.57 张/秒。此测量在设备上预加载输入，计时范围与主表的在线训练不同。[计时窗口与吞吐对照](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/results/metax-c500/retest-2026-12-11/benchmark/comparison.json)
- **推理精度与耗时** MetaX Dyn/CINN 最大绝对差为 0.00057399，对照历史 A100 的 Dyn、CINN 分别为 0.00049752 和 0.00059283，均低于 `2e-3`。历史 Dyn / CINN 为 7.158 / 4.496 ms，本轮首次为 6.099 / 5.136 ms，另起进程复测为 6.074 / 4.610 ms。CINN 相对同次 Dyn 的推理提升，历史为 59.23%，本轮两次为 18.76%、31.77%。[第二次推理比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/results/metax-c500/retest-2026-12-11/inference-repeat/inference-retest.json)

## 结果

**主表（12 月 11 日 MetaX 复测，NV Loss 沿用 A100 归档）**

| MetaX Dyn Loss | MetaX CINN Loss | NV Dyn Loss | NV CINN Loss | 训练误差 | 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10.765200 | 10.362015 | 9.892554 | 9.667219 | 0.071871 | 0.891034 | 0.891118 | 0.00057399 | 6.10 | 5.14 | 18.76% | 79.82 | 92.91 | 16.40%† |

**A100 补充表（历史归档）**

| 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.891042 | 0.891042 | 5.3644e-07 | 5.13 | 4.68 | 9.74% | 68.07 | 73.53 | 8.02%† |

[MetaX 详细归档](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/main/ppocrv4_server_rec/results/metax-c500/retest-2026-12-11) · [训练对照数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/results/metax-c500/retest-2026-12-11/training-retest.json) · [推理对照数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/results/metax-c500/retest-2026-12-11/inference-retest.json) · [训练入口](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/train.sh) · [A100 归档](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/main/ppocrv4_server_rec/results/a100)

# PP-YOLOE_plus-S

## 说明

- **MetaX 测试时间** 12 月 11 日北京时间，训练 Dyn 12:27:33–12:29:56、CINN 12:30:09–12:38:16，推理 Dyn 11:48:50–11:49:17、CINN 11:49:17–11:51:14。[训练起止记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/metax-c500/retest-2026-12-11/commands-training.json) · [推理起止记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/metax-c500/retest-2026-12-11/commands-inference.json)
- **A100 归档时间** 2026 年 12 月 4 日训练，[Dyn 首日志 11:16:16](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/a100/dynamic-train/train.log#L8)、[CINN 首日志 11:32:31](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/a100/cinn-train/train.log#L11)。推理 Dyn [2026-12-04 08:18:58](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/a100/dynamic-infer/train.log#L1)（首日志），CINN [2026-12-04 08:56:49](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/a100/cinn-infer/train.log#L1)（首日志）。旧日志取第一条时间戳，时区未标注。
- **测试设置** 采用 PaddleDetection 的 PP-YOLOE_plus-S，COCO 示例集按 4 类训练。沿用 batch 4、3 个 epoch、seed 1024，以及 `FLAGS_use_cinn=1`、`FLAGS_prim_all=true`、`Train.dy2st=True`。两模式使用相同的数据集文件，训练时的在线增强张量未逐批校验。[启动参数](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/metax-c500/retest-2026-12-11/cinn-train/launch.json) · [数据指纹](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/metax-c500/retest-2026-12-11/cinn-train/dataset-files.json)
- **训练变化** 本轮两种模式均正常退出，525 条 Loss 全部有限。原训练脚本下，第 3 条记录开始出现 NaN 的历史症状本轮未复现。按原比较脚本，同卡仍有 450/525 步超出 `atol=1e-3, rtol=1%`（以 CINN 值计算相对容差），首次在零基 step 29。[逐步训练比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/metax-c500/retest-2026-12-11/training-comparison.json) · [12 月 9 日 NaN 日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/metax-c500/cinn-train/train.log)
- **推理精度** 两种模式在固定测试图上都输出 300 个框。排序后的 top-50 分数在同卡上的最大差为 0.0002763，通过 `1e-3` 阈值。分别对照历史 A100，Dyn 和 CINN 的最大差为 0.0019736 和 0.0020441，仍超阈值。该判据只覆盖框数及排序分数，框坐标和类别未逐框匹配。[同卡及跨卡推理比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/metax-c500/retest-2026-12-11/inference-retest.json)
- **推理性能** 历史 Dyn / CINN 为 13.382 / 8.766 ms，本轮首次为 14.169 / 10.114 ms，另起进程复测为 12.719 / 8.834 ms。CINN 相对同次 Dyn 的推理提升，历史为 52.65%，本轮两次为 40.10%、43.98%。[第二次推理比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/metax-c500/retest-2026-12-11/inference-repeat/inference-retest.json)
- **历史故障与本轮计时** 早期训练还曾在 260 条日志后因 BCE 收到 NaN 触发设备断言。本轮训练全程有限。推理第二次的 CINN 耗时接近旧值，第一轮观察到的绝对耗时增加未稳定复现。[早期训练日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/main/ppyoloe_plus_s/results/metax-c500/history/2026-11-24)
- **训练后验证** 最后一轮在示例验证集上的 bbox AP（IoU 0.50–0.95），Dyn 为 0.6610，CINN 为 0.6710。下表推理误差另用初始官方权重测量。[Dyn 训练与验证日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/metax-c500/retest-2026-12-11/dynamic-train/train.log) · [CINN 训练与验证日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/metax-c500/retest-2026-12-11/cinn-train/train.log)

## 结果

**主表（12 月 11 日 MetaX 复测，NV Loss 沿用 A100 归档）**

| MetaX Dyn Loss | MetaX CINN Loss | NV Dyn Loss | NV CINN Loss | 训练误差 | 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.608427 | 1.608779 | 1.699703 | 1.617003 | 0.005086 | 0.405298 | 0.405048 | 0.00027627 | 14.17 | 10.11 | 40.10% | 53.71 | 66.21 | 23.28%† |

**A100 补充表（历史归档）**

| 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.405124 | 0.405125 | 5.6624e-07 | 9.66 | 6.47 | 49.22% | 50.26 | 50.92 | 1.32%† |

[MetaX 详细归档](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/main/ppyoloe_plus_s/results/metax-c500/retest-2026-12-11) · [训练对照数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/metax-c500/retest-2026-12-11/training-retest.json) · [推理对照数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/metax-c500/retest-2026-12-11/inference-retest.json) · [训练入口](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/train.sh) · [A100 归档](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/main/ppyoloe_plus_s/results/a100)

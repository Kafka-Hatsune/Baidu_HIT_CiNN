视觉模型 Dyn / CINN 双平台测试汇总，更新于 2026-12-10。YOLO11 条目采用 PaddleClas 的 **YOLO11-cls-n 图像分类版**，本次在 MetaX C500 和 NVIDIA A100 上重跑了 Dyn/CINN 的训练和推理。PP-OCRv4_server_det 与 PP-YOLOE_plus-S 的 MetaX 训练数据来自 12 月 9 日重跑，其余模型的测试日期见各节。[12 月 9 日训练所用脚本](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/a461ef6792b280ea52b0209f386e40c81ee23daf) · [早期归档](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/ed6197e1caac4da092045b92b75bf0e720e3eaae)

七个模型的同平台推理均通过各自的比较判据，PP-YOLOE 的跨平台分数仍超阈值。DINOv3 和 YOLO11-cls-n 的 505 步训练轨迹已在两端对齐。StarNet、OCR 检测和 PP-YOLOE 的 MetaX CINN 训练仍有失败记录，其他模型的训练验证范围见各节。

表格口径：

- **测试日期与时间**：以下记录对应本报告实际引用的归档，不使用 Git 提交日期、报告生成日期或文件复制时间代替测试时间。每个模型的“说明”已列出两端训练/推理的 Dyn、CINN 时间，并直接链接到证据行。
- **时间精度与时区**：带 `launch.json.started_utc` 的条目使用 UTC 启动时间（北京时间加 8 小时）；带 `finished_utc` 的记录可复核实际起止区间。YOLO11-cls-n 的区间包括启动、编译（CINN）、预热、正式测量和保存输出，表中的稳态耗时仅取正式测量。其余条目是日志中的第一条带时间戳记录，不是严格的进程启动或结束时间。旧日志未统一记录时区，保留原始时刻，不擅自转为北京时间；仅含月日的 GLOG 时间按本批归档的 2026 年列示。没有完整起止时间的运行，不能以日志最后一个时间戳推算总运行时长。

- **主表按约定格式展示**：前四列保留 MetaX、NV 的 Dyn/CINN 训练 Loss；“训练误差”为两端 CINN Loss 的相对差。主表其余推理、耗时、FPS 和提升列均为 **MetaX C500** 的结果。每个模型随后单列 **A100 补充表**，展示主表未列出的 A100 推理及性能数据。各表均为一行标题、一行数据。
- **训练 Loss**：DINOv3、YOLO11-cls-n 取各自 505 步训练的**末步 Loss**；其余五个模型沿用之前汇总的**最后 50 条日志 Loss 的算术均值**。训练误差为 `abs(MetaX CINN Loss − NV CINN Loss) / abs(NV CINN Loss)`，以小数表示；它只概括表中 Loss 差异，不能代替全训练轨迹通过判定。中断运行不与完成运行计算该误差。
- **推理 Dyn / CINN 值**为主输出的最大绝对值。YOLO11-cls-n 取分类头的原始 logits，PP-YOLOE 取检测分数。推理误差为同平台 Dyn/CINN 的逐元素最大绝对差，PP-YOLOE 例外，取排序后的 top-50 分数最大差。这里衡量数值一致性，不是分类准确率、mAP 或 OCR 识别率；推理使用初始官方权重，不能据此认定失败训练的产物可用。
- DINOv3 和 YOLO11-cls-n 的推理均预热 10 次，取随后 200 次同步前向的耗时中位数。训练均排除前 5 步，取后 500 步的同步耗时中位数。训练 FPS 按 `batch_size×1000/步耗时中位数（ms）` 计算，DINOv3 的 batch 为 4，YOLO11-cls-n 为 16。其余五个模型的推理耗时取归档 `steady_batch_ms`，即 5 次预热后 50 次执行的平均耗时；训练 FPS 取原日志 `ips` 去掉前 5 条后的中位数，单位为图像/秒，保留实际 batch 大小。
- 推理提升为 `(Dyn_ms/CINN_ms−1)×100%`，训练提升为 `(CINN_FPS/Dyn_FPS−1)×100%`。**† 表示训练性能仅作耗时参考：该组尚未通过完整训练数值对齐，或归档没有全轨迹阈值验证。**中断或出现 NaN 的运行，其 CINN FPS 和训练提升不报告；进程返回码为 0 也不能替代数值检查。`N/A` 的具体原因在模型说明中给出。
- DINOv3 和后五个模型的归档推理环境为 A100 `3.5.0.dev20261116+10a99906f58`、MetaX `3.5.0.dev20261127+a5742fbc676`。后五个模型的早期训练日志缺少逐次框架版本。12 月 9 日重跑的 OCR 检测及 PP-YOLOE 的 MetaX 训练记录同时保存了版本串 `3.5.0.dev20261127+a5742fbc676` 和实测的 Paddle 提交 `e104051d09bb378120fd2416a02bb4b03b0d10b7`。YOLO11-cls-n 使用本节列出的实测环境。DINOv3 和 YOLO11-cls-n 的记录均包含库级 TF32 开关。跨模型引用性能时需要考虑版本、批次、计时方式和时钟状态。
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
- **执行方式** 两端均使用 FP32、batch 16、相同 seed。训练以 AdamW（lr=1e-5）微调全网，含 5 步预热、500 步计时。推理从官方初始权重开始，10 次预热后计时 200 次。Dyn 直接执行模型，CINN 将完整分类网络传入 `to_static(full_graph=True, backend="CINN")`。训练交叉熵和优化器在网络调用外执行。沿用原生 BatchNorm，两端的 `FLAGS_deny_cinn_ops` 均为空。
- **实际运行环境** MetaX C500 使用 Paddle `3.5.0.dev20261207+68a13f1cb72`，构建时已应用 MetaX 适配提交 `15d6c98` 的协同启动修复。4 个进程加载的 CINN 与 MetaX 插件库哈希均与该 wheel 一致，未显式覆盖 `FLAGS_cinn_enable_grid_reduce`。A100 使用 Paddle `3.5.0.dev20261116+10a99906f58`。两端均关闭 TF32，实测 CPU governor 均为 `performance`。性能取单次进程的同步计时中位数。[C500 构建源码与补丁哈希](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/yolo11/results/metax-c500/framework-build-state.json) · [C500 构建与加载库核对](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/yolo11/results/metax-c500/build-libraries.json) · [C500 进程库记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/yolo11/results/metax-c500/cinn-train/data/runtime.json) · [A100 进程库记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/yolo11/results/a100/cinn-train/data/runtime.json)
- **MetaX C500 测试时间**（2026-12-10 UTC，北京时间加 8 小时）。训练 Dyn 15:17:04–15:17:38，训练 CINN 15:18:03–15:21:37，推理 Dyn 15:17:38–15:18:03，推理 CINN 15:21:37–15:23:10。[训练 Dyn 记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/yolo11/results/metax-c500/dynamic-train/launch.json) · [训练 CINN 记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/yolo11/results/metax-c500/cinn-train/launch.json) · [推理 Dyn 记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/yolo11/results/metax-c500/dynamic-infer/launch.json) · [推理 CINN 记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/yolo11/results/metax-c500/cinn-infer/launch.json)
- **NVIDIA A100 测试时间**（2026-12-10 UTC，北京时间加 8 小时）。训练 Dyn 15:22:47–15:23:12，训练 CINN 15:23:23–15:27:37，推理 Dyn 15:23:12–15:23:23，推理 CINN 15:27:37–15:29:10。[训练 Dyn 记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/yolo11/results/a100/dynamic-train/launch.json) · [训练 CINN 记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/yolo11/results/a100/cinn-train/launch.json) · [推理 Dyn 记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/yolo11/results/a100/dynamic-infer/launch.json) · [推理 CINN 记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/yolo11/results/a100/cinn-infer/launch.json)
- **训练精度** 两端各自 Dyn/CINN 和跨平台同模式的 505 个逐步 Loss 均通过 `atol=1e-3, rtol=1%`。同平台最大逐步绝对差为 C500 2.861e-06、A100 1.4305e-06。跨平台最大逐步绝对差为 Dyn 4.1127e-05、CINN 3.9697e-05。表中训练误差另按两端 CINN 末步 Loss 的相对差计算。
- **推理精度** 四组比较的全部 16×1000 个 logits 和对应 softmax 概率均通过 `atol=rtol=1e-4`。跨平台 logits 最大绝对差为 Dyn 2.0981e-05、CINN 1.9073e-05。四次推理的 16 张图逐张 top-1 类别相同，其中 9 张与标签相符。
- **出现的问题** 本次两端的 CINN 训练日志均记录了 BatchNorm 缓存形状提示，4 次训练都完成了 505 步。首轮 MetaX 采集曾因 Python 无法读取 CINN 内部 flag 而在保存元数据时退出。修正记录逻辑后，表内 8 次任务均使用同一脚本运行并正常退出。此前报告中的第 185 步 NaN 来自独立的 YOLO11-n 目标检测测试。[首轮采集错误](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/yolo11/results/metax-c500/history/2026-12-10-metadata/dynamic-train/data/failure.json) · [元数据修正](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/commit/54f3f105bb5f05e127bd7eb36dfe7515671e8d40) · [检测版历史记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/main/yolo11_det/results)

## 结果

**主表（推理及性能为 MetaX C500）**

| MetaX Dyn Loss | MetaX CINN Loss | NV Dyn Loss | NV CINN Loss | 训练误差 | 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.124018289 | 0.124018013 | 0.124021515 | 0.124021634 | 2.9196e-05 | 21.150341034 | 21.150344849 | 1.4305e-05 | 5.462 | 5.129 | 6.49% | 826.35 | 1032.90 | 25.00% |

**A100 补充表（推理及性能）**

| 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 21.150344849 | 21.150342941 | 8.5831e-06 | 7.186 | 3.120 | 130.35% | 600.18 | 797.85 | 32.94% |

[分类测试说明与复现命令](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/yolo11/run_model.md) · [Dyn 入口](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/yolo11/run_model.sh) · [CINN 入口](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/yolo11/run_model_cinn.sh) · [双平台比较 JSON](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/yolo11/results/comparison.json) · [MetaX 完整日志与数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/main/yolo11/results/metax-c500) · [A100 完整日志与数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/main/yolo11/results/a100)

# MobileNetV4_hybrid_large

## 说明

- **训练测试时间**：MetaX：Dyn [2026-12-03 07:48:17](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/mobilenetv4_hybrid_large/results/metax-c500/dynamic-train/train.log#L2)（首日志），CINN [2026-12-03 07:59:36](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/mobilenetv4_hybrid_large/results/metax-c500/cinn-train/train.log#L2)（首日志）；A100：Dyn [2026-12-04 10:05:52](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/mobilenetv4_hybrid_large/results/a100/dynamic-train/train.log#L3)（首日志），CINN [2026-12-04 10:15:20](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/mobilenetv4_hybrid_large/results/a100/cinn-train/train.log#L4)（首日志）。
- **推理测试时间**：MetaX：Dyn [2026-12-04 07:02:40](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/mobilenetv4_hybrid_large/results/metax-c500/dynamic-infer/train.log#L2)（首日志），CINN [2026-12-04 07:03:26](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/mobilenetv4_hybrid_large/results/metax-c500/cinn-infer/train.log#L2)（首日志）；A100：Dyn [2026-12-04 09:12:20](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/mobilenetv4_hybrid_large/results/a100/dynamic-infer/train.log#L1)（首日志），CINN [2026-12-04 09:08:12](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/mobilenetv4_hybrid_large/results/a100/cinn-infer/train.log#L1)（首日志）。
- **测试说明**：PaddleX 官方分类模型，PaddleClas 训练；flowers 102 类示例集，batch=64，32 epoch，共 512 条逐步 Loss。推理使用官方 448×448 导出模型；两种训练模式共用 `train_config.yaml`、224 裁剪和 seed=42。当前训练脚本默认开启确定性卷积设置。
- **出现的问题与处理**：官方推理图使用 224 输入会发生 reshape 尺寸不匹配，推理保持 448。MetaX 在 384/448 训练分辨率下出现 `MCDNN_STATUS_NOT_SUPPORTED`，穷举卷积算法搜索未解决，训练统一改为 224；因此训练性能只代表这一裁剪配置。高强度 TimmAutoAugment 曾触发 PIL `posterize` bits 越界，配置改为 `rand-m1-mstd0.5-inc1`。
- **当前结果**：两端四个训练任务均完成。尾部 50 条 Loss 的两端 CINN 相对差为约 0.2783%，同平台均值也存在差异；现有归档未给出完整训练轨迹阈值通过证明，不能仅据均值宣称全训练对齐。同平台推理均通过绝对误差阈值 2e-3；跨平台 Dyn/CINN 输出最大差为 6.00338e-4 / 6.11812e-4，也低于该阈值。
- **性能说明**：A100 旧测试记录显示 GPU 在 1095/1410 MHz 间变化，推理加速比曾在 1.03–2.56 倍间波动；表中采用当前归档的 11.69685/9.86817 ms，不把该单次值描述为稳定硬件上限。

## 结果

**主表（推理及性能为 MetaX）**

| MetaX Dyn Loss | MetaX CINN Loss | NV Dyn Loss | NV CINN Loss | 训练误差 | 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4.597469 | 4.625000 | 4.615777 | 4.637909 | 0.002783 | 0.162892 | 0.162880 | 8.5786e-05 | 17.09 | 7.57 | 125.57% | 277.92 | 309.57 | 11.39%† |

**A100 补充表（推理及性能）**

| 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.163492 | 0.163492 | 4.4703e-08 | 11.70 | 9.87 | 18.53% | 371.71 | 420.64 | 13.16%† |

GitHub 对应文件：[模型说明](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/mobilenetv4_hybrid_large/README.md) · [推理实现](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/mobilenetv4_hybrid_large/infer_impl.py) · [训练脚本](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/mobilenetv4_hybrid_large/train.sh) · [MetaX 推理比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/mobilenetv4_hybrid_large/results/metax-c500/comparison.json) · [A100 推理比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/mobilenetv4_hybrid_large/results/a100/comparison.json) · [MetaX CINN 训练日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/mobilenetv4_hybrid_large/results/metax-c500/cinn-train/train.log) · [A100 CINN 训练日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/mobilenetv4_hybrid_large/results/a100/cinn-train/train.log)。

# StarNet-S4

## 说明

- **训练测试时间**：MetaX：Dyn [2026-12-03 07:36:49](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/starnet_s4/results/metax-c500/dynamic-train/train.log#L2)（首日志），CINN [2026-12-03 07:41:56](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/starnet_s4/results/metax-c500/cinn-train/train.log#L2)（首日志）；A100：Dyn [2026-12-04 09:51:11](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/starnet_s4/results/a100/dynamic-train/train.log#L3)（首日志），CINN [2026-12-04 09:55:16](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/starnet_s4/results/a100/cinn-train/train.log#L4)（首日志）。
- **推理测试时间**：MetaX：Dyn [2026-12-04 06:59:40](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/starnet_s4/results/metax-c500/dynamic-infer/train.log#L2)（首日志），CINN [2026-12-04 07:00:24](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/starnet_s4/results/metax-c500/cinn-infer/train.log#L2)（首日志）；A100：Dyn [2026-12-04 09:14:42](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/starnet_s4/results/a100/dynamic-infer/train.log#L1)（首日志），CINN [2026-12-04 08:03:10](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/starnet_s4/results/a100/cinn-infer/train.log#L1)（首日志）。
- **测试说明**：PaddleX 官方 StarNet-S4 分类模型，PaddleClas 训练；输入 224×224，flowers 102 类示例集，batch=64，32 epoch，共 512 条 Loss，seed=42。当前脚本默认开启 `FLAGS_cudnn_deterministic=true`；历史复测证明固定种子但未开启确定性卷积时，同模式重跑也会分叉。
- **训练问题**：MetaX CINN 从第 64 条记录（零基 step=63）起出现 NaN，后续虽然继续运行并导出模型，也不能视为训练成功。A100 两种模式均运行完成，但尾部均值 Dyn=3.208595、CINN=1.798054，存在明显轨迹差异，尚未对齐；不能把这一变化认定为 CINN 提高了模型精度。NaN 及轨迹差异的具体算子根因尚无已完成的定位证据。
- **推理结果**：两端 Dyn/CINN 均通过绝对误差阈值 2e-3；跨平台同模式最大差为 2.57827e-5 / 6.48275e-5。表中使用 eager 基线的 16.77/6.80 ms；README 中另存的 16.82/16.68 ms 旧记录不混入本表。失败的 MetaX CINN 训练吞吐不列为有效性能结果。

## 结果

**主表（推理及性能为 MetaX）**

| MetaX Dyn Loss | MetaX CINN Loss | NV Dyn Loss | NV CINN Loss | 训练误差 | 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.787678 | NaN | 3.208595 | 1.798054 | N/A | 0.112749 | 0.112758 | 3.9048e-05 | 16.77 | 6.80 | 146.68% | 415.81 | N/A | N/A |

**A100 补充表（推理及性能）**

| 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.112752 | 0.112752 | 2.0489e-08 | 9.09 | 5.11 | 77.95% | 495.90 | 568.74 | 14.69%† |

GitHub 对应文件：[模型说明](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/starnet_s4/README.md) · [推理实现](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/starnet_s4/infer_impl.py) · [训练脚本](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/starnet_s4/train.sh) · [MetaX 推理比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/starnet_s4/results/metax-c500/comparison.json) · [A100 推理比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/starnet_s4/results/a100/comparison.json) · [MetaX CINN 训练日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/starnet_s4/results/metax-c500/cinn-train/train.log) · [A100 CINN 训练日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/starnet_s4/results/a100/cinn-train/train.log)。

# PP-OCRv4_server_det

## 说明

- **训练测试时间**：本次 MetaX Dyn [2026-12-09 06:50:36 UTC](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/results/metax-c500/dynamic-train/launch.json#L70) → [2026-12-09 06:59:13 UTC](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/results/metax-c500/dynamic-train/launch.json#L71)；CINN [2026-12-09 06:59:27 UTC](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/results/metax-c500/cinn-train/launch.json#L70) → [2026-12-09 07:07:41 UTC](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/results/metax-c500/cinn-train/launch.json#L71)。A100 沿用 2026-12-04 的归档（Dyn 首日志 10:38:47，CINN 首日志 10:42:16，旧日志时区未标注）。
- **推理测试时间**：MetaX：Dyn [2026-12-04 07:10:40](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/results/metax-c500/dynamic-infer/train.log#L2)（首日志），CINN [2026-12-04 07:11:24](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/results/metax-c500/cinn-infer/train.log#L2)（首日志）；A100：Dyn [2026-12-04 09:21:15](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/results/a100/dynamic-infer/train.log#L1)（首日志），CINN [2026-12-04 08:45:47](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/results/a100/cinn-infer/train.log#L1)（首日志）。
- **测试说明**：PaddleX 官方 PP-OCRv4 DB 检测模型，PaddleOCR 训练；200 张训练图、batch=4、640×640、10 epoch，计划 500 步；推理图为 960×960。本次沿用原训练计算配置，seed=1024，已有设备名、数据集和增强随机源补丁均生效；CINN 仍采用 `FLAGS_use_cinn=1 + FLAGS_prim_all=true + Train.dy2st=True`。CPU governor 快照为 performance，未额外设置 TF32 override。实际版本、环境、源码与数据集指纹保存在各次 `launch.json` 和 `dataset-files.json`。
- **本次训练结果**：Dyn 完成 500 步、返回码 0，最后 50 条 Loss 均值为 **1.453409**，训练 FPS 为 **35.28094**。CINN 记录 **403/500 步**后再次触发 `det_basic_loss.py:136` 的 `assert loss <= 1`，返回码 1。旧记录中断于 254 条，本次仍未完成；中断前 50 条均值 1.734863、最后记录值 1.758121 只描述失败前缀。触发断言的分量值未记录，不能认定只是轻微越界，也不能排除 NaN；有效 CINN 训练 FPS、加速比和跨平台 CINN Loss 误差均不报告。
- **轨迹对照**：按新增的显式诊断阈值 `atol=1e-3, rtol=1%`，MetaX 共同前缀有 327/403 个日志 Loss 点超出容差，A100 旧数据有 419/500 个点超出容差。两端首条 Dyn Loss 为 1.810366 / 2.269067，实际增强后 minibatch 张量尚未逐批核验，不能把跨平台差异单独归因于 CINN。旧训练数据完整保存在 `results/metax-c500/history/2026-11-24/`。
- **推理与归档**：同平台 Dyn/CINN 最大差均低于 2e-3。完整 960×960 概率图超过旧归档的 2 MiB 限额；MetaX 已从原始文件恢复最大值摘要并核对误差，A100 最大值仍缺少可核验归档，填 N/A；当前归档不足以重算该模型跨平台整图输出误差。推理使用初始官方权重，不能据此认定失败训练的产物可用。

## 结果

**主表（推理及性能为 MetaX）**

| MetaX Dyn Loss | MetaX CINN Loss | NV Dyn Loss | NV CINN Loss | 训练误差 | 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.453409 | 中断（403/500） | 1.736522 | 1.563521 | N/A | 0.021633 | 0.021638 | 4.3166e-05 | 43.42 | 31.81 | 36.51% | 35.28 | N/A | N/A |

**A100 补充表（推理及性能）**

| 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| N/A | N/A | 6.7055e-08 | 84.87 | 80.68 | 5.19% | 24.46 | 26.63 | 8.88%† |

GitHub 对应文件：[模型说明](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/README.md) · [重跑脚本](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/retest_train.sh) · [训练对照脚本](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/compare_train.py) · [最新训练比较 JSON](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/results/metax-c500/training-comparison.json) · [训练曲线](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/results/metax-c500/training-loss.png) · [MetaX Dyn 完整日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/results/metax-c500/dynamic-train/train.log) · [MetaX CINN 完整日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/results/metax-c500/cinn-train/train.log) · [MetaX 推理比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/results/metax-c500/comparison.json) · [A100 推理比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/results/a100/comparison.json) · [A100 CINN 训练日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/results/a100/cinn-train/train.log) · [旧训练归档](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/results/metax-c500/history/2026-11-24/README.md) · [恢复的 MetaX 输出摘要](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_det/results/metax-c500/inference-output-summary.json)。

# PP-OCRv4_server_rec

## 说明

- **训练测试时间**：MetaX：Dyn [2026-12-03 08:13:54](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/results/metax-c500/dynamic-train/train.log#L4)（首日志），CINN [2026-12-03 09:23:54](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/results/metax-c500/cinn-train/train.log#L5)（首日志）；A100：Dyn [2026-12-04 10:54:14](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/results/a100/dynamic-train/train.log#L8)（首日志），CINN [2026-12-04 10:55:45](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/results/a100/cinn-train/train.log#L10)（首日志）。
- **推理测试时间**：MetaX：Dyn [2026-12-04 07:07:17](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/results/metax-c500/dynamic-infer/train.log#L2)（首日志），CINN [2026-12-04 07:08:00](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/results/metax-c500/cinn-infer/train.log#L2)（首日志）；A100：Dyn [2026-12-04 08:16:04](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/results/a100/dynamic-infer/train.log#L1)（首日志），CINN [2026-12-04 08:59:00](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/results/a100/cinn-infer/train.log#L1)（首日志）。
- **测试说明**：PaddleX 官方 PP-OCRv4 文本识别模型，推理输入 48×320，输出为 `[1,40,6625]`。训练使用 OCR 示例集，设置 batch=8、1 epoch，实际归档 789 条 Loss；日志显示实际 batch 在 4、5、8 等大小之间变化，所以 FPS 直接统计日志 `ips`，不能用固定 8 除以步耗时。训练日志记录的是含 **CTCLoss 和 NRTRLoss 的总 Loss**；推理输出是识别概率。
- **旧记录的采样问题**：旧四个任务均完成，但两端 537 / 789 步的 batch 大小不同，dataset seed=1024 / 0 分别复现 MetaX / A100 的序列；旧 Loss 是窗口 20 的滑动中位数。A100 恢复后确认其当前源码使用 `seed or 0`，已修复为读取 `CINN_TRAIN_SEED`。旧跨平台 CINN 尾部均值差 22.75% 不能单独归因于 CINN。
- **统一条件续测**：两端源码、初始 state 及所有 789 个训练 / 260 个验证 batch 张量哈希已核对一致，保留原始 Dropout、Adam 和多尺度，关闭 TF32。MetaX 原 CINN 第 4 步产生 NaN，已缩小到动态 shape BatchNorm：真实 `[5,128,24,160]` 输入单独复现，固定 shape 正常、动态 shape 出现大误差与 NaN，A100 同 fixture 正常。保留原生 BN 前向和反向后，两端均可完成全轮。MetaX 再启用 mcDNN 确定性开关后，Dyn/CINN 的尾部原始 Loss 均值为 **10.270053 / 10.233498**，只差 **0.356%**，但仍有 **544/789** 个点超出 `atol=1e-3, rtol=1%`。该组 MetaX / A100 CINN 验证准确率为 **63.2162% / 62.6384%**。
- **BN 根因定位（2026-12-10 更新）**：C500 已实测支持 cooperative launch，MetaX 软件路径却使用普通 launch 且归约 runtime 缺少 grid sync。动态调度器按 256 线程估算驻留容量，却生成 1024 线程的 block；原始 BN 的 512 个 block 超过实际驻留上限 208，直接改协同启动会返回 720。真实 BN 前向 kernel 调整为合法 grid 并配齐协同启动、grid sync 后，5 次输出完全一致，相对 L2 为 **7.28e-8**。此前能力设为 false 的临时保护已恢复 BN 前后向（**6.84e-8 / 7.52e-8**）及多尺度 backbone（最大前向/输入梯度 **3.77e-6 / 1.46e-3**），但不能据此说硬件不支持。协同修复尚未集成框架、验证反向或复验全轮，不标为训练精度通过，见[协同启动与容量对照](../ppocrv4_server_rec/training_alignment_2026-12-09.md#66-c500-协同启动实测与调度容量错误2026-12-10)。
- **重复性仍需评估**：A100 同版本动态图重复两次，789 步原始总 Loss、分量和最终全部 state 张量完全一致；MetaX 同条件复验准确率为 **57.5831% / 61.7236%**。额外启用 `MCDNN_USE_DETERMINISTIC_ALGO=1` 能消除已测固定 batch 的首步梯度差异，但完整多尺度复验仍为 **61.7718% / 64.0828%**。进一步已在原生 FP32 Linear/MatMul 上独立复现相同输入重复 10 次产生 10 份不同输出（最大差 `2.38e-7`）；这一微小差异可能来自浮点归约顺序，尚不能认定为实现错误或训练偏差主因。因此不能仅凭尾均值接近或单次验证准确率接近标为训练精度通过，详见[续测与最小复现](../ppocrv4_server_rec/training_alignment_2026-12-09.md#5-a100-恢复后的完整续测)。
- **推理结果**：两端 Dyn/CINN 均通过绝对误差阈值 2e-3，跨平台 Dyn/CINN 输出最大差为 3.86477e-4 / 4.23372e-4。推理精度通过与短程训练 Loss 未对齐是两个独立结论。两端训练吞吐均作参考。

## 结果

**主表（推理及性能为 MetaX）**

| MetaX Dyn Loss | MetaX CINN Loss | NV Dyn Loss | NV CINN Loss | 训练误差 | 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10.749348 | 11.866604 | 9.892554 | 9.667219 | 0.227510 | 0.891101 | 0.891133 | 0.00040936 | 7.16 | 4.50 | 59.23% | 79.13 | 104.58 | 32.15%† |

此行保留旧归档的已平滑 Loss 和历史吞吐。2026-12-09 续测采用原始逐步 Loss 与张量回放，MetaX Dyn / 修复版 CINN 尾部均值为 **10.014608 / 10.660510**，A100 Dyn / 原 CINN 为 **10.622266 / 10.287874**；回放耗时不用于替换表中性能值，历史性能也不因此获得精度通过标记。

**A100 补充表（推理及性能）**

| 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.891042 | 0.891042 | 5.3644e-07 | 5.13 | 4.68 | 9.74% | 68.07 | 73.53 | 8.02%† |

GitHub 对应文件：[模型说明](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/README.md) · [推理实现](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/infer_impl.py) · [训练脚本](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/train.sh) · [MetaX 推理比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/results/metax-c500/comparison.json) · [A100 推理比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/results/a100/comparison.json) · [MetaX CINN 训练日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/results/metax-c500/cinn-train/train.log) · [A100 CINN 训练日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppocrv4_server_rec/results/a100/cinn-train/train.log)。

# PP-YOLOE_plus-S

## 说明

- **训练测试时间**：本次 MetaX Dyn [2026-12-09 07:07:55 UTC](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/metax-c500/dynamic-train/launch.json#L70) → [2026-12-09 07:10:19 UTC](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/metax-c500/dynamic-train/launch.json#L71)；CINN [2026-12-09 07:10:33 UTC](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/metax-c500/cinn-train/launch.json#L70) → [2026-12-09 07:17:42 UTC](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/metax-c500/cinn-train/launch.json#L71)。A100 沿用 2026-12-04 归档：[Dyn 首日志 11:16:16](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/a100/dynamic-train/train.log#L8)、[CINN 首日志 11:32:31](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/a100/cinn-train/train.log#L11)，旧日志时区未标注。
- **推理测试时间**：MetaX：Dyn [2026-12-04 07:16:34](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/metax-c500/dynamic-infer/train.log#L2)（首日志），CINN [2026-12-04 07:17:16](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/metax-c500/cinn-infer/train.log#L2)（首日志）；A100：Dyn [2026-12-04 08:18:58](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/a100/dynamic-infer/train.log#L1)（首日志），CINN [2026-12-04 08:56:49](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/a100/cinn-infer/train.log#L1)（首日志）。
- **测试说明**：PaddleX 官方 PP-YOLOE_plus-S，PaddleDetection 训练；COCO 示例集的 4 类训练配置，batch=4，3 epoch，共 525 步，seed=1024。已有训练 seed 补丁生效，CINN 使用 `FLAGS_use_cinn=1 + FLAGS_prim_all=true + Train.dy2st=True`；未改动网络、优化器、损失和断言。CPU governor 为 performance，未额外设置 TF32 override。两模式的数据集文件清单、源码提交及补丁哈希一致，实际增强后 minibatch 张量未逐批核验。
- **本次训练结果**：Dyn 完成 525 步、返回码 0，尾部 50 条 Loss 均值为 **1.5936115**，FPS 为 **49.31850**。CINN 前两条 Loss 为 4.761501 / 4.709795，从**第 3 条记录（零基 step=2）起共 523 条均为 NaN**；虽然记录到 525 步且返回码为 0，仍判为训练发散。本次没有旧日志中的 BCE 设备断言；不能再将当前运行描述为 260 步后中断，也不能按进程正常退出来认定训练成功。NaN 最初产生的算子尚未定位；NaN 阶段的观察吞吐 58.60750 不作为有效训练性能，CINN FPS、训练提升及跨平台 CINN Loss 误差均不报告。
- **轨迹对照与历史**：按显式诊断阈值 `atol=1e-3, rtol=1%`，MetaX 有 523/525 个 Loss 点未通过，A100 旧记录有 441/525 个点超阈值；A100 性能仍仅作参考。旧 MetaX 260 条记录、rc=137、BCE 收到 NaN 后设备断言的证据已完整保存在 `results/metax-c500/history/2026-11-24/`。
- **推理结果与比较边界**：输入使用固定真实图 `data/image_640.npz` 和 scale_factor。NMS 输出同为 300 个框，既有判据只核验检测数及排序后的 top-50 分数，未完成类别、坐标一对一匹配，也不是 COCO mAP。两端同平台均通过 1e-3；跨平台 Dyn/CINN 分数最大差为 **0.002119668 / 0.002009518**，均超阈值，因此跨平台推理仍未对齐。表中推理值取最大分数，误差取 top-50 排序分数差；推理使用初始官方权重，不是此次训练产物。

## 结果

**主表（推理及性能为 MetaX）**

| MetaX Dyn Loss | MetaX CINN Loss | NV Dyn Loss | NV CINN Loss | 训练误差 | 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.5936115 | NaN（第 3 条起，525 条记录） | 1.699703 | 1.617003 | N/A | 0.405248 | 0.404972 | 0.00031862 | 13.38 | 8.77 | 52.65% | 49.32 | N/A | N/A |

**A100 补充表（推理及性能）**

| 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.405124 | 0.405125 | 5.6624e-07 | 9.66 | 6.47 | 49.22% | 50.26 | 50.92 | 1.32%† |

GitHub 对应文件：[模型说明](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/README.md) · [推理实现](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/infer_impl.py) · [训练脚本](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/train.sh) · [MetaX 推理比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/metax-c500/comparison.json) · [A100 推理比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/a100/comparison.json) · [MetaX CINN 训练日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/metax-c500/cinn-train/train.log) · [A100 CINN 训练日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/a100/cinn-train/train.log) · [重跑脚本](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/retest_train.sh) · [训练对照脚本](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/compare_train.py) · [最新训练比较 JSON](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/metax-c500/training-comparison.json) · [训练曲线](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/metax-c500/training-loss.png) · [MetaX Dyn 完整日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/metax-c500/dynamic-train/train.log) · [旧训练归档](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/ppyoloe_plus_s/results/metax-c500/history/2026-11-24/README.md)。

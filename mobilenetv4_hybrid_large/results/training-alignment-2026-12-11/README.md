# MobileNetV4_hybrid_large 训练精度定位

四组中段尖峰都对峰值学习率敏感。固定各自平台的训练输入，单独把 AdamW 峰值学习率从 0.13 降到 0.001，MetaX 和 A100 的 Dyn、CINN 四组单批 Loss 在 512 步内都保持在 5 以下。两种模式仍有逐步偏差。MetaX 即使只重复 Dyn 也会分叉，首批最早观察到的前向差异出现在注意力的 K 投影，参数更新后差异增大。A100 两次 Dyn 的前 192 批 Loss 则完全相同。

## 学习率与四组训练结果

两端的学习率都在第 80 步达到峰值。四次原配置训练在中段均出现大幅波动，末 50 批的平均 Loss 接近 102 类均匀预测的交叉熵 `ln(102) ≈ 4.625`。只把峰值学习率从 0.13 改为 0.001 后，四条曲线的大尖峰都消失，训练 Loss 继续下降。两种模式的逐步误差在低学习率下仍然存在。实验关闭了验证集评估，这些结果衡量的是训练 Loss。

| 平台 | 峰值学习率 | Dyn 单批峰值 | CINN 单批峰值 | Dyn 末 50 批均值 | CINN 末 50 批均值 | 单批超限 | 日志均值超限 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MetaX | 0.13 | 52.840 | 55.012 | 4.634 | 4.637 | 314/512 | 259/512 |
| MetaX | 0.001 | 4.985 | 4.985 | 2.196 | 2.285 | 440/512 | 433/512 |
| A100 | 0.13 | 48.778 | 52.880 | 4.618 | 4.641 | 372/512 | 343/512 |
| A100 | 0.001 | 4.983 | 4.983 | 2.219 | 2.208 | 381/512 | 277/512 |

每一行均是新诊断进程中的 512 对批次，末 50 批对单批 Loss 取算术平均。超限次数还受参照 Loss 水平影响，原学习率下后段两条曲线一起回到约 4.625，可以出现末值接近、中途相差很大的情况。下图每个点是完整一个 epoch 的样本加权平均，每个面板都叠加相同的四种运行，横虚线标出 `ln(102)`，两幅图的纵轴范围分别按各自数值设置。

![两种峰值学习率下四组训练的每 epoch 平均 Loss](learning-rate-controls.png)

## 实验口径

主表的训练误差 0.002301（约 0.23%）比较两端 CINN 的最后 50 条日志均值。对齐整条训练轨迹时，按同一步比较同一平台的 Dyn 和 CINN。主报告中，原配置的 MetaX 和 A100 分别有 322/512、343/512 个日志点超限。阈值是同卡同一步 `|CINN − Dyn| > 0.001 + 0.01 × |Dyn|`。PaddleClas 每批打印的 `loss` 是从本 epoch 第一批起按样本数加权的平均值，16 批后清零。四条历史曲线的峰值为 36.36、44.96、48.78 和 37.54，分别来自 MetaX Dyn、MetaX CINN、A100 Dyn 和 A100 CINN。诊断另行记录了反向传播实际使用的单批交叉熵，下文步号从 0 开始。[历史比较](../metax-c500/retest-2026-12-11/training-retest.json) · [PaddleClas 日志实现](https://github.com/PaddlePaddle/PaddleClas/blob/0d029b6b57b169a7c5c4896ed94be057c5be6f67/ppcls/engine/train/utils.py)

单卡分别使用 MetaX C500 卡 0（Paddle `3.5.0.dev20261207+68a13f1cb72`）和 A100 卡 4（`3.5.0.dev20261116+10a99906f58`）。两端 PaddleClas 的提交相同。每次在新进程中运行 PaddleClas 的原训练循环，保留 Flowers 102 类、预训练骨干、224 裁剪、batch 64、12 个数据加载进程、Mixup/CutMix、seed 42、EMA、AdamW、5 个 epoch 的 warmup 和 32 个 epoch 的余弦调度。诊断在网络外读取完整增强图像和混合标签的 SHA-256，记录原始 Loss、日志均值和参数更新实际使用的学习率。关闭了 VisualDL、按 epoch 导出和 checkpoint 写盘，诊断的耗时不用于性能比较。[探针](../../diagnostics/probe_training.py) · [基准训练配置](../../train_config.yaml)

所有正式诊断使用同一个初始状态指纹 `fc332097…f4521f`。模型 666 个状态张量中 664 个与预训练文件逐元素相同，两个例外是从 1000 类改为 102 类的分类头权重和偏置。原峰值学习率 0.13 出自 PaddleX 的 Flowers 模块配置。低学习率对照只把这个数改成 0.001，取值参考 PaddleClas 的 ImageNet 配方，仍使用本仓库的训练步数和调度。[MetaX 初始状态](../metax-c500/training-alignment-2026-12-11/original-dynamic/run.json) · [A100 初始状态](../a100/training-alignment-2026-12-11/original-dynamic/run.json) · [PaddleX 模块配置](https://github.com/PaddlePaddle/PaddleX/blob/d4505dd6ae878c7ce73d0d35e5dddd57095e625d/paddlex/configs/modules/image_classification/MobileNetV4_hybrid_large.yaml) · [PaddleClas 配方](https://github.com/PaddlePaddle/PaddleClas/blob/0d029b6b57b169a7c5c4896ed94be057c5be6f67/ppcls/configs/ImageNet/MobileNetV4/MobileNetV4_hybrid_large.yaml)

## MetaX 的首次分叉

在原学习率下，Dyn/CINN 的 512 批增强图像与标签全部匹配。第 0 步还没有更新参数，单批 Loss 为 4.903808 和 4.903792，相差约 0.000016，同批完整 logits 的相对 L2 差为 0.206%，首卷积权重梯度的相对 L2 差为 4.74%。首卷积梯度包含从下游传回的误差。第 0 步实际学习率为 0，第 1 步才用 0.001625 做首次非零更新。第 2 步进入前向时首卷积权重的相对 L2 差已达 0.352%。第 3 步单批 Loss 为 5.27975 和 5.09795，首次超过门槛。日志的 epoch 内平均将首次超限延后到第 5 步。第 80 步才到达学习率峰值 0.13。[每步原值与实际学习率](../metax-c500/training-alignment-2026-12-11/original-dynamic/steps.jsonl) · [CINN 对照](../metax-c500/training-alignment-2026-12-11/original-cinn/steps.jsonl)

保持训练态并把学习率固定为 0 后，前 16 批的 Dyn/CINN 原始 Loss 最大绝对差为 0.000395，0/16 超限。反过来，用原学习率将 **Dyn 自身** 在新进程中重复两遍，前 192 批输入与初始权重逐字节相同，仍有 185/192 个单批 Loss 超限，最大差 30.21。由此可以确认，MetaX 在 eager 路径上已经有数值波动，参数更新会把这个量级的差异放大到可见的训练轨迹分叉。[冻结对照](../metax-c500/training-alignment-2026-12-11/frozen-cinn) · [Dyn 重复训练](../metax-c500/training-alignment-2026-12-11/repeat-dynamic)

用同一初始状态和第 0 批输入，将 MetaX Dyn 的叶子层前向调用记录两遍。前 118 次调用的输出哈希全部相同。第 119 次调用是第 11 个 block 的注意力 K 投影 `blocks.10.key_proj`，其完整输入相同，输出首次不同。V 投影 `blocks.10.value_proj` 也在相同输入下产生不同输出，两条支路各自在前一层 BatchNorm 的输出都相同。这两个投影都是无偏置、步幅 1 的 1×1 卷积，将 `[64,192,7,7]` 变为 `[64,48,7,7]`。全网 419 次叶子层调用中，有 299 次输出哈希不同，部分属于上游差异的传播。[第一次逐层记录](../metax-c500/training-alignment-2026-12-11/trace-dynamic/layers.jsonl) · [第二次逐层记录](../metax-c500/training-alignment-2026-12-11/trace-repeat-dynamic/layers.jsonl) · [注意力投影源码](https://github.com/PaddlePaddle/PaddleClas/blob/0d029b6b57b169a7c5c4896ed94be057c5be6f67/ppcls/arch/backbone/legendary_models/mobilenet_v4.py)

把上述两个投影的真实输入和权重单独取出，输入哈希与逐层记录一致。独立的 eager 回放只调用一个 `paddle.nn.Conv2D`，每个设置在两个新进程中各执行 32 次。MetaX 默认环境下，K 和 V 各有 64 种输出。以每个进程的第一次输出为参照，K 的最大绝对波动为 3.81e-6，V 为 1.91e-6。设置 `MCDNN_TF32_OVERRIDE=0` 后，两次进程的各 32 次调用对每个投影都给出唯一、相同的输出。对同一输入与权重的 CPU float64 点积，K 的最大绝对误差由 0.004381 降至 8.46e-6，V 由 0.01202 降至 5.46e-6。这将 MetaX 前向中的一处可重复观测的波动定位到了受 mcDNN TF32 开关影响的卷积路径。[真实输入和权重](../metax-c500/training-alignment-2026-12-11/projection-inputs) · [MetaX 独立回放](../metax-c500/training-alignment-2026-12-11/projection-replay) · [回放脚本](../../diagnostics/replay_projections.py)

## MetaX 整网关闭 mcDNN TF32

以原始输入流重跑整网，唯一新增的环境开关是 `MCDNN_TF32_OVERRIDE=0`。每种学习率下，512/512 批的增强图像和混合标签均与对应的默认运行一致。

训练吞吐和推理时延另用模型的标准入口测量，包含同卡、同设置的 Dyn/CINN 配对和三轮推理。[关闭 mcDNN TF32 的独立性能对照](../metax-c500/mcdnn-tf32-performance-2026-12-11/README.md)

| 峰值学习率 | Dyn 单批峰值 | CINN 单批峰值 | Dyn 末 50 批均值 | CINN 末 50 批均值 | 同一步最大单批差 | 日志均值超限 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.13 | 43.063 | 45.542 | 4.636 | 4.634 | 34.18 | 284/512 |
| 0.001 | 4.985 | 4.985 | 2.792 | 2.199 | 1.721 | 457/512 |

关闭 mcDNN TF32 后，再对同一首批做两次 Dyn 逐层采集，419/419 个叶子层前向输出和完整 logits 均逐字节一致。反向传播后、优化器更新前，首卷积权重梯度最大绝对差为 3.34e-6。这说明在已核对的前向输出对齐后，梯度仍有独立可测的差异。首卷积权重梯度汇集了下游的反传，具体产生差异的反向算子仍待定位。[关闭 TF32 的逐层对照](../metax-c500/training-alignment-2026-12-11/tf32off/trace-repeat-dynamic)

原学习率下独立重跑两次 Dyn，关掉 mcDNN TF32 后前 192 步的单批最大差为 22.8518，178/192 步超限。默认环境下，即使把学习率降到 0.001，两次 Dyn 运行仍有 342/512 个单批 Loss 超限，单批最大差 1.013。[整网 TF32 对照和重复训练原始记录](../metax-c500/training-alignment-2026-12-11/tf32off) · [低学习率 Dyn 重复训练](../metax-c500/training-alignment-2026-12-11/low-repeat-dynamic)

## A100 的对照

A100 在原学习率下的 Dyn 和 CINN 两次诊断，各自的 512 个日志点在原日志的五位小数精度上都复现了历史归档。独立重跑 Dyn，前 192 步单批最大差为 0。用默认 DropPath 冻结参数时，Dyn/CINN 前 16 步的单批最大差为 0.000440121，0/16 超限。正常更新时，第 0 步完整 logits 的相对 L2 差约 0.213%，首卷积权重梯度的相对 L2 差约 6.14%，原学习率下首次单批超限在第 4 步。单独关闭 DropPath 并冻结权重，两端前 6 批的 Dyn/CINN 单批最大差分别为 MetaX 0.000191689、A100 0.000346661。[A100 原始记录](../a100/training-alignment-2026-12-11) · [逐步和梯度比较](comparison.json)

使用与 MetaX 完全相同的输入和权重回放两个 1×1 卷积，A100 的 K 和 V 各自连续两进程、共 64 次调用的输出均逐字节一致。默认设置和 `NVIDIA_TF32_OVERRIDE=0` 两种条件下都能重复。逐层首次分叉的位置来自 MetaX eager 上的测量。A100 的整网 Dyn/CINN 差异已量化，首个不同算子仍待定位。[A100 算子回放](../a100/training-alignment-2026-12-11/projection-replay)

## 跨平台预处理

同一平台的 Dyn/CINN 可以直接核对增强后的输入。跨平台的 512 批混合标签哈希全部相同，512 批图像哈希全部不同。另取训练清单中等距选出的 64 张 JPEG，固定每张图的随机种子，逐项检查增强过程。两端的 JPEG 字节、解码后的 RGB，以及传入 PIL 缩放器的裁剪区域全部逐字节相同。双三次缩放到 224×224 后，11/64 张出现差异。9,633,792 个 8 位 RGB 通道值中，199,288 个不同，最大差为 5 个通道强度级。

MetaX 原环境使用 Pillow 13.0.0，A100 使用 12.3.0。在 MetaX 单独加载 Pillow 12.3.0，保留相同 Python、NumPy、OpenCV、图像和脚本后，64/64 张在所有记录阶段都与 A100 逐字节相同。这个实验定位了抽样图像的差异来源。训练中的跨平台 Loss 还包含设备运算和参数更新的影响。[MetaX 原环境](../metax-c500/training-alignment-2026-12-11/preprocessing.json) · [A100 原环境](../a100/training-alignment-2026-12-11/preprocessing.json) · [MetaX 单独切换 Pillow](../metax-c500/training-alignment-2026-12-11/preprocessing-pillow12.json)

## 复现命令与数据

从模型目录运行，先在 MetaX 加载 `/data/env.sh`，在 A100 加载 `/work/env.sh`。下面给出 MetaX 的变量，A100 使用 `DEVICE=gpu`、`CUDA_VISIBLE_DEVICES=4` 和 `/work/PaddleX-release-3.7` 下对应的 PaddleClas 目录。每次指定新的 `OUT`。

```bash
export DEVICE=metax_gpu CUDA_VISIBLE_DEVICES=0
export PADDLECLAS=/data/PaddleX-release-3.7/paddlex/repo_manager/repos/PaddleClas
export DATASET_DIR=/data/paddlex_train/datasets/cls_flowers_examples
export OUT=$(mktemp -d)

bash diagnostics/run_training_controls.sh original-dynamic low-dynamic original-cinn low-cinn
bash diagnostics/run_training_controls.sh frozen-dynamic frozen-cinn repeat-dynamic
bash diagnostics/run_training_controls.sh nodrop-dynamic nodrop-repeat-dynamic nodrop-cinn
python diagnostics/probe_preprocessing.py --paddleclas "$PADDLECLAS" --dataset "$DATASET_DIR" \
    --output "$OUT/preprocessing.json" --crop-output "$OUT/crops.npz"
```

`frozen` 从原训练序列取前 16 步，使用起点和终点都为 0 的常数余弦调度，并关闭 warmup（Paddle 要求线性 warmup 的终点严格大于起点），可训练参数保持初始值，BatchNorm 仍在训练态。`repeat-dynamic` 用原学习率重跑前 192 步。`nodrop` 使用学习率 0 并将 `Arch.drop_path_rate` 从 0.1 改为 0，运行前 6 步。每次运行的 `steps.jsonl` 保存逐批指纹及两种 Loss，`early-probes.npz` 保存最多前 6 步的完整 logits、首卷积的完整权重和梯度，以及分类头权重和梯度展平后每隔 127 个元素的取样。脚本将完整控制台输出写入 `$OUT/<运行名>.log`，归档时保存为各运行目录的 `train.log`。[MetaX 所有运行](../metax-c500/training-alignment-2026-12-11) · [A100 所有运行](../a100/training-alignment-2026-12-11)

要复核 Pillow 单因素实验，将 `pillow==12.3.0` 安装到独立目录，仅为一次 MetaX 预处理进程将该目录加入 `PYTHONPATH`。本次使用的 CPython 3.12 Linux wheel 的 SHA-256 为 `78cb2c6865a35ab8ff8b75fd122f6033b92a62c82801110e48ddd6c936a45d91`。两边各自的 `crops.npz` 只用于核对像素，归档保留图像哈希和比较统计。

```bash
python diagnostics/compare_training.py --figure /tmp/mobilenetv4-loss.png \
    --crop-pair /path/to/metax/crops.npz /path/to/a100/crops.npz > /tmp/comparison.json
```

省略 `--crop-pair` 也可以从仓库归档重算训练误差、首次分叉和逐阶段图像指纹的比较。[可重算的比较结果](comparison.json)

在 MetaX 复核逐层定位、低学习率同模式重跑和整网 TF32 对照，可以在上述环境下运行以下命令。独立卷积回放可直接读取已经归档的输入和权重。

```bash
bash diagnostics/run_training_controls.sh trace-dynamic trace-repeat-dynamic low-repeat-dynamic
OUT="$OUT/tf32off" MCDNN_TF32_OVERRIDE=0 bash diagnostics/run_training_controls.sh \
    original-dynamic original-cinn low-dynamic low-cinn repeat-dynamic trace-dynamic trace-repeat-dynamic
inputs=results/metax-c500/training-alignment-2026-12-11/projection-inputs
export FLAGS_cudnn_deterministic=true
mkdir -p "$OUT/projection-replay"
for trial in 1 2; do
    env -u MCDNN_TF32_OVERRIDE python diagnostics/replay_projections.py --device "$DEVICE" \
        --inputs "$inputs" --output "$OUT/projection-replay/default-$trial.json"
    MCDNN_TF32_OVERRIDE=0 python diagnostics/replay_projections.py --device "$DEVICE" \
        --inputs "$inputs" --output "$OUT/projection-replay/off-$trial.json"
done
```

如要重新采集这两个投影的输入，在原环境运行 `python diagnostics/probe_training.py --paddleclas "$PADDLECLAS" --dataset "$DATASET_DIR" --device "$DEVICE" --mode dynamic --steps 1 --peak-lr 0 --capture-projections --output "$OUT/projection-inputs"`。A100 的卷积回放使用相同的归档输入，关闭 TF32 时使用 `NVIDIA_TF32_OVERRIDE=0`。

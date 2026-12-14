# MobileNetV4_hybrid_large 的 MetaX 训练精度核查

[模型目录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/main/mobilenetv4_hybrid_large) · [五个模型的结论](../../../../reports/vision_implementation_audit_2026-12-14.md) · [环境和二进制指纹](environment.json) · [全部梯度对比](summary.json)

在 C500 卡 0 固定第 1 批。PaddleClas 关闭 DropPath、Dropout，固定混合标签。每个进程执行四次前向与反向，每次恢复参数、BN 状态、输入和种子，不执行优化器更新。输出比较覆盖分类 logits。这是单批数值诊断，不更新完整训练的精度或性能。

## 结果

| 模式 | 第一次 Loss | 变化输出数 | 变化梯度张量数 | 梯度最大绝对波动 | 协作式启动 / 全部记录的 CINN 启动 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [dynamic](dynamic/result.json) | 4.882753849 | 1/1 | 424/424 | 1.812e-05 | 0/0 |
| [cinn](cinn/result.json) | 4.882752895 | 1/1 | 424/424 | 2.098e-05 | 24/1836 |
| [grid-off](grid-off/result.json) | 4.882752419 | 1/1 | 424/424 | 2.003e-05 | 0/1836 |
| [deterministic/dynamic](deterministic/dynamic/result.json) | 4.882753849 | 1/1 | 424/424 | 2.003e-05 | 0/0 |

所有模式均关闭 mcDNN、Paddle 卷积与矩阵乘的 TF32，并设置 `FLAGS_cudnn_deterministic=true`。`grid-off` 只在 CINN 基础上设置 `FLAGS_cinn_enable_grid_reduce=0`。`deterministic/` 额外设置 `MCDNN_USE_DETERMINISTIC_ALGO=1`。变化数按后三次相对第一次出现过哈希变化的张量并集统计，启动数累计四次执行，0/0 表示未记录 CINN 启动。协作式启动统计覆盖整个被编译的图，不能直接当成 BN 层数。

| 第一次对照 | Loss 绝对差 | 输出相对 L2 | 全参数梯度相对 L2 | 梯度最大绝对差 |
| --- | ---: | ---: | ---: | ---: |
| dynamic vs cinn | 9.537e-07 | 5.857e-06 | 2.834e-05 | 0.0003633 |
| dynamic vs grid-off | 1.431e-06 | 5.747e-06 | 2.839e-05 | 0.0003476 |
| dynamic vs deterministic/dynamic | 0 | 1.095e-07 | 1.047e-06 | 1.717e-05 |
| cinn vs grid-off | 4.768e-07 | 3.699e-06 | 2.61e-05 | 0.0004964 |

每项均检查了输入、初始状态、配置及诊断脚本的 SHA-256。相对 L2 用 FP64 累计所有对应元素的差的平方和，开方后除以左侧整体范数。比较的是首轮捕获，不对单张量的相对误差取平均。[动态图日志](dynamic.log) · [CINN 启动记录](cinn.log) · [关闭 grid reduce](grid-off.log)

## 单层卷积与输入敏感性

从 [`blocks.10.key_proj`](conv/capture/capture.json) 取得真实输入、权重和上游梯度。输入形状为 `64 × 192 × 7 × 7`，权重形状为 `48 × 192 × 1 × 1`。保持这三项不变，在新进程分别重复卷积反向 16 次。每次都与 CPU FP64 的全部元素比较。日志中两组都选取 `filter algo: 1`。

| 设置 | dX 不同结果数 | dW 不同结果数 | dW 最大绝对波动 | dX 对 FP64 最大相对 L2 | dW 对 FP64 最大相对 L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [默认](conv/standard/comparison.json) | 1 | 16 | 2.98e-08 | 1.219e-07 | 1.928e-07 |
| [库级确定性](conv/deterministic/comparison.json) | 1 | 1 | 0 | 1.219e-07 | 1.902e-07 |

[dW 默认算法记录](conv/standard.log) · [dW 库级确定性算法记录](conv/deterministic.log) · [输入敏感性数据](sensitivity/sensitivity.json)

纯 Dyn、原输入重复一次，梯度相对 L2 为 1.004e-06。将每个 FP32 图像元素向正无穷移动到下一个可表示数，输入整体相对 L2 为 8.552e-08，梯度相对 L2 为 7.201e-05。该实验衡量这一扰动方向上的敏感性，不给出 Dyn/CINN 差异的误差上界。

## 固定重复的前向逐层记录

在库级确定性 Dyn 环境下，重新观察四次完整前向和反向。每轮共记录 418 次叶子层调用，1 处的输出哈希发生过变化。按执行顺序第 418 次调用 `classifier`（Linear）首次观察到输出变化，该处的张量输入相同，共 4 种输出。观察边界限于层调用，函数式算子和内部计算需要另行隔离。[逐层哈希](leaves/leaves.json) · [四次结果](leaves/result.json)

[此前的层级跟踪](../../training-alignment-2026-12-11/README.md)在关闭 mcDNN TF32 后观察到两次 Dyn 的 419 次叶子调用逐位一致。本次覆盖四次且关闭随机深度，独立重建训练进程。两次相等不能保证其他调用都相等。K 投影的单层反向使用固定 dY，整网的梯度还包含其他层的变化。

[固定分类头真实输入和权重](linear/linear.json)后，Linear、矩阵乘加偏置、单独矩阵乘每组 32 次均得到 32 种输出，最大绝对波动均为 7.1526e-7。单独矩阵乘对 FP64 的最大相对 L2 为 1.6884e-7 以内。仅移除偏置不能消除波动。

## 复现

在具备本模型数据、权重和上游源码的 MetaX 环境，从模型目录执行。配置和上游路径默认使用本次机器上的路径，其他环境按脚本的 `--config` 和 `--upstream` 调整。详细参数见[单批入口](../../../diagnostics/audit_fixed_step.py)与[卷积重放](../../../diagnostics/audit_conv_backward.py)。

```bash
source /data/env.sh
out=$(mktemp -d)
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
unset MCDNN_USE_DETERMINISTIC_ALGO GLOG_vmodule
bash diagnostics/run_fixed_step.sh "$out"
MCDNN_USE_DETERMINISTIC_ALGO=1 bash diagnostics/run_fixed_step.sh "$out/deterministic" dynamic
python diagnostics/compare_fixed_step.py "$out"
bash diagnostics/run_conv_backward.sh "$out/conv"
python diagnostics/audit_sensitivity.py --reference "$out/dynamic" --output "$out/sensitivity"
python diagnostics/audit_leaf_forward.py --reference "$out/deterministic/dynamic" --output "$out/leaves"
python diagnostics/audit_linear.py --reference "$out/leaves" --output "$out/linear"
```

仓库保存比较结果、张量哈希、退出码和诊断日志。较大的 CINN 日志保留编译记录、全部启动行和诊断步骤，去掉重复的中间表示与源码，筛选条件及原日志指纹见 [cinn.log-info.json](cinn.log-info.json)。完整张量 `first.npz`、`conv.npz` 和临时可执行文件由上面的命令重新生成。

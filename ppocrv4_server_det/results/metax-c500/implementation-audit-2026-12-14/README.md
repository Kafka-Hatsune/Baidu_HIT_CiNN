# PP-OCRv4_server_det 的 MetaX 训练精度核查

[模型目录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/main/ppocrv4_server_det) · [五个模型的结论](../../../../reports/vision_implementation_audit_2026-12-14.md) · [环境和二进制指纹](environment.json) · [全部梯度对比](summary.json)

在 C500 卡 0 固定第 1 批。PaddleOCR 原配置和训练损失，跳过验证。每个进程执行四次前向与反向，每次恢复参数、BN 状态、输入和种子，不执行优化器更新。输出比较覆盖3 组预测图。这是单批数值诊断，不更新完整训练的精度或性能。

## 结果

| 模式 | 第一次 Loss | 变化输出数 | 变化梯度张量数 | 梯度最大绝对波动 | 协作式启动 / 全部记录的 CINN 启动 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [dynamic](dynamic/result.json) | 1.810216069 | 0/3 | 164/267 | 4.47e-06 | 0/0 |
| [cinn](cinn/result.json) | 1.810217142 | 0/3 | 164/267 | 3.874e-06 | 40/944 |
| [grid-off](grid-off/result.json) | 1.810217142 | 0/3 | 164/267 | 6.486e-06 | 0/944 |
| [deterministic/dynamic](deterministic/dynamic/result.json) | 1.810216069 | 0/3 | 159/267 | 2.801e-06 | 0/0 |

所有模式均关闭 mcDNN、Paddle 卷积与矩阵乘的 TF32，并设置 `FLAGS_cudnn_deterministic=true`。`grid-off` 只在 CINN 基础上设置 `FLAGS_cinn_enable_grid_reduce=0`。`deterministic/` 额外设置 `MCDNN_USE_DETERMINISTIC_ALGO=1`。变化数按后三次相对第一次出现过哈希变化的张量并集统计，启动数累计四次执行，0/0 表示未记录 CINN 启动。协作式启动统计覆盖整个被编译的图，不能直接当成 BN 层数。

| 第一次对照 | Loss 绝对差 | 输出相对 L2 | 全参数梯度相对 L2 | 梯度最大绝对差 |
| --- | ---: | ---: | ---: | ---: |
| dynamic vs cinn | 1.073e-06 | 6.297e-06 | 0.00172 | 0.002284 |
| dynamic vs grid-off | 1.073e-06 | 6.297e-06 | 0.00172 | 0.002283 |
| dynamic vs deterministic/dynamic | 0 | 0 | 1.224e-06 | 2.027e-06 |
| cinn vs grid-off | 0 | 0 | 1.138e-06 | 1.848e-06 |

每项均检查了输入、初始状态、配置及诊断脚本的 SHA-256。相对 L2 用 FP64 累计所有对应元素的差的平方和，开方后除以左侧整体范数。比较的是首轮捕获，不对单张量的相对误差取平均。[动态图日志](dynamic.log) · [CINN 启动记录](cinn.log) · [关闭 grid reduce](grid-off.log)

## 单层卷积与输入敏感性

从 [`head.cbn_layer.last_1`](conv/capture/capture.json) 取得真实输入、权重和上游梯度。输入形状为 `4 × 64 × 640 × 640`，权重形状为 `1 × 64 × 1 × 1`。保持这三项不变，在新进程分别重复卷积反向 16 次。每次都与 CPU FP64 的全部元素比较。日志中两组都选取 `filter algo: 1`。

| 设置 | dX 不同结果数 | dW 不同结果数 | dW 最大绝对波动 | dX 对 FP64 最大相对 L2 | dW 对 FP64 最大相对 L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [默认](conv/standard/comparison.json) | 1 | 16 | 9.313e-10 | 2.517e-08 | 1.625e-07 |
| [库级确定性](conv/deterministic/comparison.json) | 1 | 1 | 0 | 2.517e-08 | 1.492e-07 |

[dW 默认算法记录](conv/standard.log) · [dW 库级确定性算法记录](conv/deterministic.log) · [输入敏感性数据](sensitivity/sensitivity.json)

纯 Dyn、原输入重复一次，梯度相对 L2 为 1.412e-06。将每个 FP32 图像元素向正无穷移动到下一个可表示数，输入整体相对 L2 为 1.011e-07，梯度相对 L2 为 0.001745。该实验衡量这一扰动方向上的敏感性，不给出 Dyn/CINN 差异的误差上界。

## OCR 检测的上采样和池化反向

在 Dyn 中逐项累加诊断条件。每次计算原生 dX 和 CPU FP64 参考，保存两者差异。固定求和次序的值只用于这一分支继续向前传播梯度，前向和损失函数不变。

| 累计条件 | 4 次中发生变化的参数梯度张量 |
| --- | ---: |
| 仅 Paddle 卷积确定性 | 164/267 |
| 再开启 mcDNN 库级确定性 | 159/267 |
| 再固定 [DB 头 2 倍上采样](upsample/branch.json) | [150/267](upsample/result.json) |
| 再固定 [LKPAN 其余 6 个上采样分支](all-nearest/branch.json) | [9/267](all-nearest/result.json) |
| 再用 [stem 最大池化反向的 CPU 参考](with-pool/pool.json) | [0/267](with-pool/result.json) |

七个最近邻上采样中，六个在相同 dY 时出现多种原生 dX。两倍使用显式四项相加，四倍、八倍使用 CPU FP32 分组求和。剩下的九个张量都位于前三层卷积或其 BN。stem 的最大池化为 3 × 3、stride 2、padding 1，反向在重叠窗口累加贡献。用行优先首个最大值的 CPU 双精度归集结果转回 FP32，四次梯度逐位相同。对照中未找到超过相应加法误差界的元素。上述结果只覆盖这一个批次。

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
python diagnostics/audit_upsample.py --output "$out/upsample"
python diagnostics/audit_upsample.py --all-nearest --output "$out/all-nearest"
python diagnostics/audit_upsample.py --all-nearest --pool --output "$out/with-pool"
```

仓库保存比较结果、张量哈希、退出码和诊断日志。较大的 CINN 日志保留编译记录、全部启动行和诊断步骤，去掉重复的中间表示与源码，筛选条件及原日志指纹见 [cinn.log-info.json](cinn.log-info.json)。完整张量 `first.npz`、`conv.npz` 和临时可执行文件由上面的命令重新生成。

# StarNet-S4 的 MetaX 训练精度核查

[模型目录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/main/starnet_s4) · [五个模型的结论](../../../../reports/vision_implementation_audit_2026-12-14.md) · [环境和二进制指纹](environment.json) · [全部梯度对比](summary.json)

在 C500 卡 0 固定第 1 批。PaddleClas 关闭 DropPath、Dropout，固定混合标签。每个进程执行四次前向与反向，每次恢复参数、BN 状态、输入和种子，不执行优化器更新。输出比较覆盖分类 logits。这是单批数值诊断，不更新完整训练的精度或性能。

## 结果

| 模式 | 第一次 Loss | 变化输出数 | 变化梯度张量数 | 梯度最大绝对波动 | 协作式启动 / 全部记录的 CINN 启动 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [dynamic](dynamic/result.json) | 5.058302402 | 0/1 | 74/346 | 1.907e-06 | 0/0 |
| [cinn](cinn/result.json) | 5.058308125 | 0/1 | 74/346 | 1.907e-06 | 108/1468 |
| [grid-off](grid-off/result.json) | 5.058308125 | 0/1 | 74/346 | 1.669e-06 | 0/1468 |
| [deterministic/dynamic](deterministic/dynamic/result.json) | 5.058302402 | 0/1 | 0/346 | 0 | 0/0 |
| [deterministic/cinn](deterministic/cinn/result.json) | 5.058308125 | 0/1 | 0/346 | 0 | 108/1468 |

所有模式均关闭 mcDNN、Paddle 卷积与矩阵乘的 TF32，并设置 `FLAGS_cudnn_deterministic=true`。`grid-off` 只在 CINN 基础上设置 `FLAGS_cinn_enable_grid_reduce=0`。`deterministic/` 额外设置 `MCDNN_USE_DETERMINISTIC_ALGO=1`。变化数按后三次相对第一次出现过哈希变化的张量并集统计，启动数累计四次执行，0/0 表示未记录 CINN 启动。协作式启动统计覆盖整个被编译的图，不能直接当成 BN 层数。

| 第一次对照 | Loss 绝对差 | 输出相对 L2 | 全参数梯度相对 L2 | 梯度最大绝对差 |
| --- | ---: | ---: | ---: | ---: |
| dynamic vs cinn | 5.722e-06 | 5.599e-05 | 0.00598 | 0.01892 |
| dynamic vs grid-off | 5.722e-06 | 5.631e-05 | 0.006077 | 0.01745 |
| dynamic vs deterministic/dynamic | 0 | 0 | 2.702e-07 | 1.907e-06 |
| cinn vs grid-off | 0 | 2.865e-06 | 0.002838 | 0.006272 |
| cinn vs deterministic/cinn | 0 | 0 | 2.779e-07 | 1.192e-06 |
| deterministic/dynamic vs deterministic/cinn | 5.722e-06 | 5.599e-05 | 0.00598 | 0.01892 |

每项均检查了输入、初始状态、配置及诊断脚本的 SHA-256。相对 L2 用 FP64 累计所有对应元素的差的平方和，开方后除以左侧整体范数。比较的是首轮捕获，不对单张量的相对误差取平均。[动态图日志](dynamic.log) · [CINN 启动记录](cinn.log) · [关闭 grid reduce](grid-off.log)

## 单层卷积与输入敏感性

从 [`stages.3.5.g.conv`](conv/capture/capture.json) 取得真实输入、权重和上游梯度。输入形状为 `64 × 1024 × 7 × 7`，权重形状为 `256 × 1024 × 1 × 1`。保持这三项不变，在新进程分别重复卷积反向 16 次。每次都与 CPU FP64 的全部元素比较。日志中两组都选取 `filter algo: 1`。

| 设置 | dX 不同结果数 | dW 不同结果数 | dW 最大绝对波动 | dX 对 FP64 最大相对 L2 | dW 对 FP64 最大相对 L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [默认](conv/standard/comparison.json) | 1 | 16 | 3.725e-09 | 2.842e-07 | 1.713e-07 |
| [库级确定性](conv/deterministic/comparison.json) | 1 | 1 | 0 | 2.842e-07 | 1.706e-07 |

[dW 默认算法记录](conv/standard.log) · [dW 库级确定性算法记录](conv/deterministic.log) · [输入敏感性数据](sensitivity/sensitivity.json)

纯 Dyn、原输入重复一次，梯度相对 L2 为 2.852e-07。将每个 FP32 图像元素向正无穷移动到下一个可表示数，输入整体相对 L2 为 8.799e-08，梯度相对 L2 为 0.002019。该实验衡量这一扰动方向上的敏感性，不给出 Dyn/CINN 差异的误差上界。

## StarNet 的两个独立对照

**确定性。** 直接调用 mcDNN 的 FP32 反向滤波器算法 1，接口返回 `determinism=1`，实际默认工作区 0 字节，设置库级确定性后工作区 11 MiB。[独立 C++ 文件](../../../diagnostics/mcdnn_filter_repro.cc)中固定输入的 32 次调用，默认组后 31 次均与第一次不同，最大差 1.90735e-5，开启后均相同。[默认日志](standalone/default.log) · [确定性日志](standalone/deterministic.log)

不加载 Paddle 的另一组回放中，[合成输入](native-extra/default.json)的 dW 从 32 种变成 [1 种](native-extra/deterministic.json)。[真实输入](native/real-default.json)从 16 种变成 [1 种](native/real-deterministic.json)，后者与 Paddle 确定性卷积的 dW 哈希相同。该接口的实现或元数据至少有一处与实测不一致。

**ReLU6。** Dyn 微扰改变了 234,422,272 个激活位置中的 492 个反向分支。固定原始掩码后，扰动前后的两组前向各自与未替换时逐位相同，梯度相对 L2 差从 2.0192e-3 降至 4.5992e-5。随后[直接将 Dyn 的掩码用于 CINN 反向](pinned/pinned.json)，其 logits 相对原 CINN 最大绝对差 0，相对 Dyn 的梯度差从 5.9796e-3 变为 9.475e-05，缩小约 63 倍。[编译与启动日志](pinned.log)

同时开启 mcDNN 库级确定性后，[Dyn](deterministic/dynamic/result.json) 和 [CINN](deterministic/cinn/result.json) 各自四次均逐位一致，但两者的梯度相对差仍为 5.9797e-3。这排除了同模式重复性作为本批模式间差距的主要解释。

## 复现

在具备本模型数据、权重和上游源码的 MetaX 环境，从模型目录执行。配置和上游路径默认使用本次机器上的路径，其他环境按脚本的 `--config` 和 `--upstream` 调整。详细参数见[单批入口](../../../diagnostics/audit_fixed_step.py)与[卷积重放](../../../diagnostics/audit_conv_backward.py)。

```bash
source /data/env.sh
out=$(mktemp -d)
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
unset MCDNN_USE_DETERMINISTIC_ALGO GLOG_vmodule
bash diagnostics/run_fixed_step.sh "$out"
MCDNN_USE_DETERMINISTIC_ALGO=1 bash diagnostics/run_fixed_step.sh "$out/deterministic" dynamic cinn
python diagnostics/compare_fixed_step.py "$out"
bash diagnostics/run_conv_backward.sh "$out/conv"
python diagnostics/audit_sensitivity.py --reference "$out/dynamic" --output "$out/sensitivity"
bash diagnostics/run_mcdnn.sh "$out/conv/capture" "$out/native"
GLOG_v=3 python diagnostics/audit_relu6.py --reference "$out" --output "$out/pinned" > "$out/pinned.log" 2>&1

# 仅运行最小复现时可从下列编译命令开始，无需模型和 Paddle
g++ -O2 -std=c++17 -DSTANDALONE -I/opt/maca/include diagnostics/mcdnn_filter_repro.cc -o /tmp/check-mcdnn-filter -L/opt/maca/lib -Wl,-rpath,/opt/maca/lib -lmcdnn -lmcruntime
env -u MCDNN_USE_DETERMINISTIC_ALGO MCDNN_TF32_OVERRIDE=0 /tmp/check-mcdnn-filter
MCDNN_USE_DETERMINISTIC_ALGO=1 MCDNN_TF32_OVERRIDE=0 /tmp/check-mcdnn-filter
for setting in default deterministic
do
    unset MCDNN_USE_DETERMINISTIC_ALGO
    if [[ $setting == deterministic ]]; then export MCDNN_USE_DETERMINISTIC_ALGO=1; fi
    MCDNN_TF32_OVERRIDE=0 python diagnostics/compare_mcdnn.py --capture "$out/conv/capture" --library "$out/native/filter.so" --output "$out/$setting.json" --repeats 32 --synthetic
done
```

仓库保存比较结果、张量哈希、退出码和诊断日志。较大的 CINN 日志保留编译记录、全部启动行和诊断步骤，去掉重复的中间表示与源码，筛选条件及原日志指纹见 [cinn.log-info.json](cinn.log-info.json)。完整张量 `first.npz`、`conv.npz` 和临时可执行文件由上面的命令重新生成。

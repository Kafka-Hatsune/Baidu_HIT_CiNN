# PP-YOLOE_plus-S 的 MetaX 训练精度核查

[模型目录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/main/ppyoloe_plus_s) · [五个模型的结论](../../../../reports/vision_implementation_audit_2026-12-14.md) · [环境和二进制指纹](environment.json) · [全部梯度对比](summary.json)

在 C500 卡 0 固定第 1 批。PaddleDetection 原配置和预训练权重，训练态前向直接返回损失字典。每个进程执行四次前向与反向，每次恢复参数、BN 状态、输入和种子，不执行优化器更新。输出比较覆盖5 个损失标量，包含总 Loss，未截取内部 logits。这是单批数值诊断，不更新完整训练的精度或性能。

## 结果

| 模式 | 第一次 Loss | 变化输出数 | 变化梯度张量数 | 梯度最大绝对波动 | 协作式启动 / 全部记录的 CINN 启动 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [dynamic](dynamic/result.json) | 4.761721134 | 0/5 | 195/272 | 6.154e-06 | 0/0 |
| [cinn](cinn/result.json) | 4.761721134 | 0/5 | 195/272 | 4.09e-06 | 156/1092 |
| [grid-off](grid-off/result.json) | 4.761725426 | 0/5 | 195/272 | 3.785e-06 | 0/1092 |
| [deterministic/dynamic](deterministic/dynamic/result.json) | 4.761721134 | 0/5 | 170/272 | 7.397e-06 | 0/0 |

所有模式均关闭 mcDNN、Paddle 卷积与矩阵乘的 TF32，并设置 `FLAGS_cudnn_deterministic=true`。`grid-off` 只在 CINN 基础上设置 `FLAGS_cinn_enable_grid_reduce=0`。`deterministic/` 额外设置 `MCDNN_USE_DETERMINISTIC_ALGO=1`。变化数按后三次相对第一次出现过哈希变化的张量并集统计，启动数累计四次执行，0/0 表示未记录 CINN 启动。协作式启动统计覆盖整个被编译的图，不能直接当成 BN 层数。

| 第一次对照 | Loss 绝对差 | 输出相对 L2 | 全参数梯度相对 L2 | 梯度最大绝对差 |
| --- | ---: | ---: | ---: | ---: |
| dynamic vs cinn | 0 | 9.424e-08 | 0.003453 | 0.01393 |
| dynamic vs grid-off | 4.292e-06 | 9.63e-07 | 0.003454 | 0.01393 |
| dynamic vs deterministic/dynamic | 0 | 0 | 8.145e-07 | 6.825e-06 |
| cinn vs grid-off | 4.292e-06 | 1.018e-06 | 3.354e-05 | 0.0002057 |

每项均检查了输入、初始状态、配置及诊断脚本的 SHA-256。相对 L2 用 FP64 累计所有对应元素的差的平方和，开方后除以左侧整体范数。比较的是首轮捕获，不对单张量的相对误差取平均。[动态图日志](dynamic.log) · [CINN 启动记录](cinn.log) · [关闭 grid reduce](grid-off.log)

## 单层卷积与输入敏感性

从 [`yolo_head.pred_cls.2`](conv/capture/capture.json) 取得真实输入、权重和上游梯度。输入形状为 `4 × 96 × 84 × 84`，权重形状为 `4 × 96 × 3 × 3`。保持这三项不变，在新进程分别重复卷积反向 16 次。每次都与 CPU FP64 的全部元素比较。日志中两组都选取 `filter algo: 1`。

| 设置 | dX 不同结果数 | dW 不同结果数 | dW 最大绝对波动 | dX 对 FP64 最大相对 L2 | dW 对 FP64 最大相对 L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [默认](conv/standard/comparison.json) | 1 | 16 | 7.153e-07 | 0 | 1.895e-06 |
| [库级确定性](conv/deterministic/comparison.json) | 1 | 1 | 0 | 0 | 1.874e-06 |

[dW 默认算法记录](conv/standard.log) · [dW 库级确定性算法记录](conv/deterministic.log) · [输入敏感性数据](sensitivity/sensitivity.json)

纯 Dyn、原输入重复一次，梯度相对 L2 为 8.206e-07。将每个 FP32 图像元素向正无穷移动到下一个可表示数，输入整体相对 L2 为 7.868e-08，梯度相对 L2 为 0.0006169。该实验衡量这一扰动方向上的敏感性，不给出 Dyn/CINN 差异的误差上界。

## PP-YOLOE 的两处反向累加

相同状态四次 Dyn 重复，梯度有变化的张量数由 195/272 降至 170/272（开启 mcDNN 确定性），固定 PAN 两条 2 倍最近邻上采样的反向求和后降至 [137/272](upsample/result.json)，再把 SPP 三个最大池化的输入梯度替换为 CPU 双精度参考值转 FP32，降至 [0/272](with-spp/result.json)。每次仍先计算并记录原生梯度，只替换传给更早一层的值。所有对照保持输入、初值和前向结果。

在 [PAN](with-spp/branch.json) 的 42 × 42 分支上，固定 dY 得到四种 dX，21 × 21 分支只有一种。三个 [SPP 池化核](with-spp/spp.json) 的尺寸为 5、9、13，步幅均为 1。每个核在相同输入和相同 dY 下都有四种原生 dX。CPU 按行优先第一个最大值归集贡献。观察到并列最大值，仍没有 dX 元素超过相应加法误差界。这里能解释本批的重复性，跨模式梯度差和整个训练轨迹还不能完全归因。

[首次异常日志](exit-check/dynamic.log)在四次计算完成后出现 `free(): invalid pointer`，退出码 134，未计入主对照。退出检查使用 [GLOG_vmodule](exit-check/module.log) 和 [普通配置](exit-check/normal.log)，退出码分别为 134 和 0。异常原因未定位，不据此解释 Loss。

隔离后无需运行模型。在本机相同环境下，仅导入 Paddle，[普通进程](exit-check/import-normal.log)退出码 0，[指定模块日志](exit-check/import-module.log)在打印版本后退出码 134。这提供了可复现的触发条件，未确定出错的库或释放位置。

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
python diagnostics/audit_upsample.py --spp --output "$out/with-spp"
# 以下仅用于复核退出异常，含预期非零退出码，可独立执行
GLOG_vmodule=custom_device_util=3 GLOG_v=0 python diagnostics/audit_fixed_step.py --mode dynamic --output "$out/module"
GLOG_v=0 python diagnostics/audit_fixed_step.py --mode dynamic --output "$out/normal"
GLOG_v=0 python -c 'import paddle; print("IMPORT_OK", paddle.__version__, flush=True)'
GLOG_v=0 GLOG_vmodule=custom_device_util=3 python -c 'import paddle; print("IMPORT_OK", paddle.__version__, flush=True)'
```

仓库保存比较结果、张量哈希、退出码和诊断日志。较大的 CINN 日志保留编译记录、全部启动行和诊断步骤，去掉重复的中间表示与源码，筛选条件及原日志指纹见 [cinn.log-info.json](cinn.log-info.json)。完整张量 `first.npz`、`conv.npz` 和临时可执行文件由上面的命令重新生成。

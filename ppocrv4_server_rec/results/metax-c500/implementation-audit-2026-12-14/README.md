# PP-OCRv4_server_rec 的 MetaX 训练精度核查

[模型目录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/main/ppocrv4_server_rec) · [五个模型的结论](../../../../reports/vision_implementation_audit_2026-12-14.md) · [环境和二进制指纹](environment.json) · [全部梯度对比](summary.json)

在 C500 卡 0 固定此前固定回放的第 2 批，图像高 48，配合初始参数。PaddleOCR 恢复归档初值，关闭 Dropout 和随机深度，绕过在线数据加载。每个进程执行四次前向与反向，每次恢复参数、BN 状态、输入和种子，不执行优化器更新。输出比较覆盖CTC、CTC neck、GTC 三个输出。这是单批数值诊断，不更新完整训练的精度或性能。

## 结果

| 模式 | 第一次 Loss | 变化输出数 | 变化梯度张量数 | 梯度最大绝对波动 | 协作式启动 / 全部记录的 CINN 启动 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [dynamic](dynamic/result.json) | 27.498134613 | 1/3 | 224/262 | 1.863e-06 | 0/0 |
| [cinn](cinn/result.json) | 27.498128891 | 1/3 | 224/262 | 1.431e-06 | 16/1276 |
| [grid-off](grid-off/result.json) | 27.498128891 | 1/3 | 224/262 | 1.073e-06 | 0/1276 |
| [deterministic/dynamic](deterministic/dynamic/result.json) | 27.498134613 | 1/3 | 219/262 | 1.505e-06 | 0/0 |

所有模式均关闭 mcDNN、Paddle 卷积与矩阵乘的 TF32，并设置 `FLAGS_cudnn_deterministic=true`。`grid-off` 只在 CINN 基础上设置 `FLAGS_cinn_enable_grid_reduce=0`。`deterministic/` 额外设置 `MCDNN_USE_DETERMINISTIC_ALGO=1`。变化数按后三次相对第一次出现过哈希变化的张量并集统计，启动数累计四次执行，0/0 表示未记录 CINN 启动。协作式启动统计覆盖整个被编译的图，不能直接当成 BN 层数。

| 第一次对照 | Loss 绝对差 | 输出相对 L2 | 全参数梯度相对 L2 | 梯度最大绝对差 |
| --- | ---: | ---: | ---: | ---: |
| dynamic vs cinn | 5.722e-06 | 7.376e-07 | 7.158e-05 | 0.002266 |
| dynamic vs grid-off | 5.722e-06 | 7.377e-07 | 7.158e-05 | 0.002266 |
| dynamic vs deterministic/dynamic | 0 | 1.585e-08 | 1.747e-07 | 1.132e-06 |
| cinn vs grid-off | 0 | 1.527e-08 | 1.589e-07 | 7.153e-07 |

每项均检查了输入、初始状态、配置及诊断脚本的 SHA-256。相对 L2 用 FP64 累计所有对应元素的差的平方和，开方后除以左侧整体范数。比较的是首轮捕获，不对单张量的相对误差取平均。[动态图日志](dynamic.log) · [CINN 启动记录](cinn.log) · [关闭 grid reduce](grid-off.log)

## 单层卷积与输入敏感性

从 [`backbone.stem.1.conv`](conv/capture/capture.json) 取得真实输入、权重和上游梯度。输入形状为 `5 × 64 × 24 × 160`，权重形状为 `64 × 64 × 3 × 3`。保持这三项不变，在新进程分别重复卷积反向 16 次。每次都与 CPU FP64 的全部元素比较。日志中两组都选取 `filter algo: 1`。

| 设置 | dX 不同结果数 | dW 不同结果数 | dW 最大绝对波动 | dX 对 FP64 最大相对 L2 | dW 对 FP64 最大相对 L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [默认](conv/standard/comparison.json) | 1 | 16 | 2.356e-07 | 3.54e-07 | 2.889e-06 |
| [库级确定性](conv/deterministic/comparison.json) | 1 | 1 | 0 | 3.54e-07 | 2.932e-06 |

[dW 默认算法记录](conv/standard.log) · [dW 库级确定性算法记录](conv/deterministic.log) · [输入敏感性数据](sensitivity/sensitivity.json)

纯 Dyn、原输入重复一次，梯度相对 L2 为 1.938e-07。将每个 FP32 图像元素向正无穷移动到下一个可表示数，输入整体相对 L2 为 8.042e-08，梯度相对 L2 为 9.238e-05。该实验衡量这一扰动方向上的敏感性，不给出 Dyn/CINN 差异的误差上界。

## 固定重复的前向逐层记录

在库级确定性 Dyn 环境下，重新观察四次完整前向和反向。每轮共记录 258 次叶子层调用，56 处的输出哈希发生过变化。按执行顺序第 200 次调用 `head.gtc_head.decoder.0.mlp.fc2`（Linear）首次观察到输出变化，该处的张量输入相同，共 4 种输出。观察边界限于层调用，函数式算子和内部计算需要另行隔离。[逐层哈希](leaves/leaves.json) · [四次结果](leaves/result.json)

## 旧 BN 异常与 Linear

[旧 BN 输入](isolated/cinn/result.json)为 `[5, 128, 24, 160]`。Eager、PIR、Prim、CINN 和关闭 grid reduce 的 CINN 各执行三次。全部有限，CINN 两种路径的输出、dX、dW、db 哈希逐项一致。相对 CPU FP64 的误差分别约 6.84e-8、7.52e-8、1.10e-7 和 1.22e-7。[开关开启的启动记录](isolated/trace-1.log) · [关闭的启动记录](isolated/trace-0.log)

[独立 Linear 回放](isolated/linear/result.json)固定历史真实输入、权重和偏置，分别用 Linear、matmul 加偏置、展平后 matmul 加偏置执行 32 次。各自都得到 32 种结果，最大绝对波动 2.3842e-7。相对 FP64 的最大 L2 误差为 7.3124e-8 以内。该证据支持存在独立的矩阵运算重复性差异，没有验证库承诺逐位稳定。

**启动证据。** 上述 128 通道的原形状在动态、[静态规格](isolated/fixed-1.log)下都只有普通启动。另取同一输入和参数的前 16 个通道，按静态规格重新生成固定种子的上游梯度。开启时记录 [6 次协作式启动](isolated/subset-1.log)，关闭后为 [0 次](isolated/subset-0.log)。两种结果各自稳定，彼此不逐位一致。输出、dX、dW、db 相对 FP64 的最大 L2 差分别不超过 1.46e-7（[开启组四项最大值](isolated/subset-1/result.json)）和 1.96e-7（[关闭组四项最大值](isolated/subset-0/result.json)）。该子集另行验证实际协作路径，不把原形状的普通启动当作 grid sync 修复验证。

## 复现

在具备本模型数据、权重和上游源码的 MetaX 环境，从模型目录执行。配置和上游路径默认使用本次机器上的路径，其他环境按脚本的 `--config` 和 `--upstream` 调整。OCR 识别另需[此前的回放初值、训练批次和两份层级输入](../../../training_alignment_2026-12-09.md)，本次复用了 MetaX 上留存的文件。详细参数见[单批入口](../../../diagnostics/audit_fixed_step.py)与[卷积重放](../../../diagnostics/audit_conv_backward.py)。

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
fixture=/data/Baidu_HIT_CiNN/ppocrv4_server_rec/results/alignment-2026-12-09
for kind in eager pir prim cinn
do
    FLAGS_cinn_enable_grid_reduce=1 python confirm_batchnorm.py --backend "$kind" --fixture "$fixture/bn-fixture.npz" --output "$out/$kind-bn"
done
FLAGS_cinn_enable_grid_reduce=0 python confirm_batchnorm.py --backend cinn --fixture "$fixture/bn-fixture.npz" --output "$out/grid-off-bn"
python probe_linear_repro.py --device metax_gpu:0 --repeats 32 --fixture "$fixture/linear-fixture.npz" --output "$out/linear"
for flag in 1 0
do
    GLOG_v=3 FLAGS_cinn_enable_grid_reduce=$flag python confirm_batchnorm.py --backend cinn --fixture "$fixture/bn-fixture.npz" --output "$out/trace-$flag" > "$out/trace-$flag.log" 2>&1
done

python - "$fixture/bn-fixture.npz" "$out/subset.npz" <<'PY'
import numpy as np, sys
with np.load(sys.argv[1]) as z:
    np.savez(sys.argv[2], **{k:(z[k][:,:16] if k=='x' else z[k][:16] if z[k].ndim else z[k]) for k in z.files})
PY
for kind in fixed subset
do
    data="$fixture/bn-fixture.npz"
    if [[ $kind == subset ]]; then data="$out/subset.npz"; fi
    for flag in 1 0
    do
        GLOG_v=3 FLAGS_cinn_enable_grid_reduce=$flag python confirm_batchnorm.py --backend cinn --spec fixed --fixture "$data" --output "$out/$kind-$flag" > "$out/$kind-$flag.log" 2>&1
    done
done
```

仓库保存比较结果、张量哈希、退出码和诊断日志。较大的 CINN 日志保留编译记录、全部启动行和诊断步骤，去掉重复的中间表示与源码，筛选条件及原日志指纹见 [cinn.log-info.json](cinn.log-info.json)。完整张量 `first.npz`、`conv.npz` 和临时可执行文件由上面的命令重新生成。

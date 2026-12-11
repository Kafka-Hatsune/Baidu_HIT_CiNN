# PP-YOLOE_plus-S 的 MetaX mcDNN TF32 精度对照

## 说明

[GitHub 模型目录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/main/ppyoloe_plus_s)。本次检查关闭 mcDNN TF32 是否足以解决 MetaX Dyn/CINN 训练轨迹未对齐。四次运行均使用模型原有 `train.sh`，保留原训练数据、预训练权重、增强、损失、优化器和 CINN 路径；3 个 epoch、batch 4、seed 1024，每次 525 个实际优化器更新。使用同一张 C500 卡 0 和相同的已安装 Paddle / MetaX 插件。[环境和加载库指纹](environment.json) · [依赖版本与数学库](dependencies.json) · [入口与探针指纹](source.json)

按默认 Dyn、默认 CINN、关闭 mcDNN TF32 的 Dyn、关闭 mcDNN TF32 的 CINN 串行运行。默认组不设置 `MCDNN_TF32_OVERRIDE`，关闭组设为 `0`；两组的 `NVIDIA_TF32_OVERRIDE` 均未设置。原训练入口的确定性配置、学习率和其他参数保持一致。该开关只针对 mcDNN，未在本次增加其他数学库或归约开关。

诊断通过模型目录内的 `sitecustomize.py` 观测原训练入口，在首个批次进入模型前保存优化器参数指纹，并记录每个实际消耗批次的全部张量指纹及更新使用的学习率。原模型前向、损失、反向及更新代码没有改写。首个基线快照含 272 个优化器参数，其中 0 个为 `stop_gradient`；不在该列表内的其他 buffer 不在该指纹覆盖范围。张量拷贝与哈希会增加同步开销，**这些运行只用于精度，不用于性能比较**。[运行脚本](../../../diagnostics/run_tf32_training.py) · [观测探针](../../../diagnostics/tf32_probe/sitecustomize.py)

四次运行初始优化器参数指纹：全部相同；实际输入流：全部逐批相同；学习率序列：全部相同。本轮实际最高学习率为 0.0001。此处是 MetaX 内的开关对照，未重跑 A100，不能替代新的跨平台四路验收。

## 结果

**只关闭 mcDNN TF32 仍不足以解决 PP-YOLOE 的训练轨迹偏差。** 默认组有 450/525 条日志 Loss 超限，关闭组仍有 439/525 条；首次超限由零基 40 推迟到 55。两组的初始优化器参数、525 个训练批次与学习率均逐项相同，四次正常退出、Loss 全有限。该结果排除了“只漏设这个开关”作为完整解释，但没有定位首个不同的前向或反向算子。

| mcDNN TF32 设置 | Dyn 末 50 条日志均值 | CINN 末 50 条日志均值 | 日志 Loss 超限 | 首次超限（零基） | 日志 Loss 最大绝对差 | 实耗输入完全相同 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 默认（未设置） | 1.602197 | 1.584575 | 450/525 | 40 | 1.13374 | 525/525 |
| `MCDNN_TF32_OVERRIDE=0` | 1.597341 | 1.566888 | 439/525 | 55 | 1.12729 | 525/525 |

![MetaX 四种开关与模式的训练日志 Loss](loss-traces.png)

图中四条曲线对应本次 MetaX 的默认 Dyn、默认 CINN、关闭 mcDNN TF32 的 Dyn、关闭 mcDNN TF32 的 CINN。四条曲线总体下降，多个峰谷的位置接近但幅度存在差异；关闭组仍有逐步分叉。

判据沿用该模型的现有比较方式：`abs(CINN − Dyn) > 0.001 + 0.01 × abs(CINN)`。表内比较的是 PaddleDetection 在 `log_iter=1` 时输出的逐批 Loss：滑动中位数窗口为 1，日志保留六位小数，因此不跨步平滑，但有日志舍入。[日志口径与源码指纹](logging-provenance.json)。四次日志 Loss 全为有限值，没有 NaN/Inf，均须有完整 525 条 Loss 和 525 条优化器更新记录，且正常退出才能生成本汇总。末 50 条均值接近也不能替代逐步判定；该训练长度没有验证最终收敛。

原生训练入口每个 epoch 都执行验证，四组各 264 个未用于优化器更新的验证批次也完全一致。日志中的 bbox AP（IoU 0.50–0.95，保留原日志三位小数）为：

| 条件 | epoch 1 | epoch 2 | epoch 3 |
| --- | ---: | ---: | ---: |
| 默认 Dyn | 0.477 | 0.597 | 0.654 |
| 默认 CINN | 0.325 | 0.547 | 0.675 |
| 关闭 TF32 Dyn | 0.486 | 0.613 | 0.675 |
| 关闭 TF32 CINN | 0.515 | 0.591 | 0.671 |

四组验证 AP 均随本轮训练提高，故“逐步 Loss 未对齐”不等于出现 NaN 或模型无法学习。这是 4 类示例集的短程结果，单次差值不足以判断某种设置普遍提高或降低最终检测精度。训练保留原有 320–768 的多尺度随机缩放，CINN 首次遇到新形状时的编译也保留在日志中。

| 核验对照 | 实耗输入完全相同 | 初始优化器参数 | 学习率序列 |
| --- | ---: | --- | --- |
| dyn_vs_cinn / default | 525/525 | 相同 | 相同 |
| dyn_vs_cinn / off | 525/525 | 相同 | 相同 |
| default_vs_off / dynamic | 525/525 | 相同 | 相同 |
| default_vs_off / cinn | 525/525 | 相同 | 相同 |

[完整比较统计](summary.json) · [默认 Dyn 日志](default/dynamic/train.log) · [默认 CINN 日志](default/cinn/train.log) · [关闭 TF32 Dyn 日志](off/dynamic/train.log) · [关闭 TF32 CINN 日志](off/cinn/train.log)

每个条件的 `audit/` 保留原始批次和优化器更新 JSONL、初始参数清单与进程环境；`launch.json` 保留退出码，`console.log` 保留完整入口输出。`train.log`、`losses.npz` 和 `train.json` 由模型原归档入口产生。

从模型目录复现和重算：

```bash
source /data/env.sh
work=$(mktemp -d)
python diagnostics/run_tf32_training.py --output "$work/runs"
python diagnostics/summarize_tf32_training.py "$work/runs"
# 对已归档结果重算
python diagnostics/summarize_tf32_training.py results/metax-c500/tf32-alignment-2026-12-11 \
    --figure /tmp/loss-traces.png
```

## 固定输入推理对照

**PP-YOLOE 的这项跨平台推理分数偏差与 mcDNN TF32 开关有关。** 同一 MetaX 环境、官方权重和固定输入下，仅将 `MCDNN_TF32_OVERRIDE` 从未设置改为 `0`，对历史 A100 的 top-50 分数最大差由约 0.002 降到 1e-6，两个模式都通过原 `atol=1e-3` 判据。训练仍有 439/525 步超限，因此不能由推理通过推导完整训练已对齐。

四次 MetaX 推理均使用原 `run_model.sh` / `run_model_cinn.sh`，原入口均设置 `NVIDIA_TF32_OVERRIDE=0`，只切换 mcDNN 开关。固定输入文件逐字节保存在 [inference/inputs.npz](inference/inputs.npz)，其文件 SHA-256 与四次命令记录一致；实际输入张量 SHA-256 与四个 MetaX 和两个历史 A100 结果全部一致。原校验器验证三个官方模型文件和固定图片的 SHA-256。[命令与开关记录](inference/commands.json) · [模型与图片清单](../../../asset_manifest.json)

| mcDNN TF32 设置 | MetaX Dyn/CINN 最大差 | MetaX Dyn 对 A100 Dyn 最大差 | MetaX CINN 对 A100 CINN 最大差 | 跨平台分数判据 |
| --- | ---: | ---: | ---: | --- |
| 默认（未设置） | 0.000427931547 | 0.00195906311 | 0.00206534564 | 两种模式均超限 |
| `MCDNN_TF32_OVERRIDE=0` | 6.55651093e-07 | 1.05798244e-06 | 1.34110451e-06 | 均通过 |

六组均输出 300 个框，表中误差全部指**排序后的 top-50 检测分数**。沿用现有 `compare.py`，没有逐框匹配坐标和类别，因此结论只覆盖该固定输入和现有判据。默认组 NMS 行顺序变化造成较大的原始逐行差，不把它误作上述分数判据。A100 使用已有 `results/a100` 输出，Paddle 为 `3.5.0.dev20261116+10a99906f58`；本轮没有重新运行 A100。[全部输出比较](inference/summary.json) · [逐项比较 JSON 与日志](inference/comparisons)

推理没有训练精度探针；按原入口预热 5 次、计时 50 次，报告平均批耗时。每种条件各启动一个进程，未做多轮统计或锁定 GPU 时钟；表内为本轮单次测量，不替换主报告的原性能基线。首次编译单独记录在 `inference.json`，不计入以下稳态耗时。

| mcDNN TF32 设置 | Dyn ms/批 | CINN ms/批 | CINN 相对 Dyn 提升 |
| --- | ---: | ---: | ---: |
| 默认（未设置） | 12.752654 | 8.734448 | 46.00% |
| `MCDNN_TF32_OVERRIDE=0` | 21.848873 | 17.472869 | 25.04% |

关闭开关使两种模式的绝对耗时都增加，但本次 CINN 的稳态推理仍比 Dyn 快。

首次推理启动因临时工作副本缺少固定图片，在资产校验阶段退出，尚未运行模型；补齐原文件并通过四项校验后，四组推理均正常完成。[首次启动记录](inference/history/missing-local-asset/README.md)

从完整模型目录复现；入口将输入复制到新的输出目录，保留可独立重算的张量文件：

```bash
source /data/env.sh
work=$(mktemp -d)
python diagnostics/run_tf32_inference.py --output "$work/inference" \
    --inputs results/metax-c500/tf32-alignment-2026-12-11/inference/inputs.npz
python diagnostics/summarize_tf32_inference.py "$work/inference" \
    --a100 results/a100
# 或重算此次归档
python diagnostics/summarize_tf32_inference.py \
    results/metax-c500/tf32-alignment-2026-12-11/inference --a100 results/a100
```

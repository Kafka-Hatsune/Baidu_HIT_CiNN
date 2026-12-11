# PP-OCRv4_server_det 的 MetaX mcDNN TF32 精度对照

## 说明

[GitHub 模型目录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/main/ppocrv4_server_det)。本次检查关闭 mcDNN TF32 是否足以解决 MetaX Dyn/CINN 训练轨迹未对齐。四次运行均使用模型原有 `train.sh`，保留原训练数据、预训练权重、增强、损失、优化器和 CINN 路径；10 个 epoch、batch 4、seed 1024，每次 500 个实际优化器更新。使用同一张 C500 卡 0 和相同的已安装 Paddle / MetaX 插件。[环境和加载库指纹](environment.json) · [依赖版本与数学库](dependencies.json) · [入口与探针指纹](source.json)

按默认 Dyn、默认 CINN、关闭 mcDNN TF32 的 Dyn、关闭 mcDNN TF32 的 CINN 串行运行。默认组不设置 `MCDNN_TF32_OVERRIDE`，关闭组设为 `0`；两组的 `NVIDIA_TF32_OVERRIDE` 均未设置。原训练入口的确定性配置、学习率和其他参数保持一致。该开关只针对 mcDNN，未在本次增加其他数学库或归约开关。

诊断通过模型目录内的 `sitecustomize.py` 观测原训练入口，在首个批次进入模型前保存优化器参数指纹，并记录每个实际消耗批次的全部张量指纹及更新使用的学习率。原模型前向、损失、反向及更新代码没有改写。首个基线快照含 267 个优化器参数，其中 0 个为 `stop_gradient`；不在该列表内的其他 buffer 不在该指纹覆盖范围。张量拷贝与哈希会增加同步开销，**这些运行只用于精度，不用于性能比较**。[运行脚本](../../../diagnostics/run_tf32_training.py) · [观测探针](../../../diagnostics/tf32_probe/sitecustomize.py)

四次运行初始优化器参数指纹：全部相同；实际输入流：全部逐批相同；学习率序列：全部相同。本轮实际最高学习率为 0.001。此处是 MetaX 内的开关对照，未重跑 A100，不能替代新的跨平台四路验收。

## 结果

**关闭 mcDNN TF32 后仍未对齐，并观察到同模式重复性问题。** 默认组有 410/500 条日志 Loss 超限，关闭组仍有 389/500 条；本轮最大绝对差从 0.653600 变为 0.384031。四组完整训练输入、初始优化器参数、学习率均一致，全部 Loss 有限。该单轮对照说明这个开关不足以解决训练偏差；不能仅由本次误差减少认定开关能稳定改善最终模型精度。

关闭组 CINN 首次运行因临时盘空间不足，在完成 450 个有限 Loss 后保存 checkpoint 失败；已从相同初始权重完整重跑，表格与曲线使用成功的 500 步。[失败日志与存储处理](history/off-cinn-disk-full/README.md) · [补跑入口指纹](retry-source.json)。入口已增加可用空间检查，完整四组预留至少 28 GiB，单项补跑至少 7 GiB。

两次关闭组 CINN 的共同前 450 步，输入指纹、初始优化器参数、实际学习率、入口和记录的环境完全一致，但 352/450 条日志 Loss 超限，首次为零基 43，最大绝对差 0.457122。最早的日志值差异在零基 5；这仅是日志差异首次出现的位置，不是首个错误算子的定位。该对照表明剩余偏差不只存在于 Dyn/CINN 之间，尚需区分未核验的内部状态、随机行为与非确定性计算。[重复运行比较](retry-prefix-comparison.json) · [重算脚本](../../../diagnostics/compare_storage_retry.py)

| mcDNN TF32 设置 | Dyn 末 50 条日志均值 | CINN 末 50 条日志均值 | 日志 Loss 超限 | 首次超限（零基） | 日志 Loss 最大绝对差 | 实耗输入完全相同 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 默认（未设置） | 1.474963 | 1.449286 | 410/500 | 37 | 0.6536 | 500/500 |
| `MCDNN_TF32_OVERRIDE=0` | 1.401393 | 1.410141 | 389/500 | 43 | 0.384031 | 500/500 |

![MetaX 四种开关与模式的训练日志 Loss](loss-traces.png)

图中四条曲线对应本次 MetaX 的默认 Dyn、默认 CINN、关闭 mcDNN TF32 的 Dyn、关闭 mcDNN TF32 的 CINN。前段较接近，中段多次分叉和交叉；关闭组末段均值接近，但逐步误差仍超过容差。失败前缀不混入这四条完整曲线。

判据沿用该模型的现有比较方式：`abs(CINN − Dyn) > 0.001 + 0.01 × abs(CINN)`。表内比较的是 PaddleOCR 的平滑日志 Loss，不等同于逐批原始 Loss。四次日志 Loss 全为有限值，没有 NaN/Inf，均须有完整 500 条 Loss 和 500 条优化器更新记录，且正常退出才能生成本汇总。末 50 条均值接近也不能替代逐步判定；该训练长度没有验证最终收敛。

原生入口每个 epoch 都执行验证，四组各 500 个未用于优化器更新的验证批次完全一致。验证集检测 Hmean 为：

| 条件 | 最后一轮 Hmean | 日志报告的最佳 Hmean |
| --- | ---: | ---: |
| 默认 Dyn | 0.543909 | 0.594595 |
| 默认 CINN | 0.666667 | 0.677778 |
| 关闭 TF32 Dyn | 0.686170 | 0.686170 |
| 关闭 TF32 CINN | 0.629213 | 0.651558 |

这里分别列出末轮与最佳指标，避免挑选不同 epoch 比较。数值轨迹未对齐不等于出现 NaN；本轮没有复现历史 `assert loss <= 1` 的模型断言，唯一中断来自存储不足。

| 核验对照 | 实耗输入完全相同 | 初始优化器参数 | 学习率序列 |
| --- | ---: | --- | --- |
| dyn_vs_cinn / default | 500/500 | 相同 | 相同 |
| dyn_vs_cinn / off | 500/500 | 相同 | 相同 |
| default_vs_off / dynamic | 500/500 | 相同 | 相同 |
| default_vs_off / cinn | 500/500 | 相同 | 相同 |

[完整比较统计](summary.json) · [默认 Dyn 日志](default/dynamic/train.log) · [默认 CINN 日志](default/cinn/train.log) · [关闭 TF32 Dyn 日志](off/dynamic/train.log) · [关闭 TF32 CINN 日志](off/cinn/train.log)

每个条件的 `audit/` 保留原始批次和优化器更新 JSONL、初始参数清单与进程环境；`launch.json` 保留退出码，`console.log` 保留完整入口输出。`train.log`、`losses.npz` 和 `train.json` 由模型原归档入口产生。

从模型目录复现和重算：

```bash
source /data/env.sh
work=$(mktemp -d)
# 完整矩阵需要所在卷至少 28 GiB 可用空间
python diagnostics/run_tf32_training.py --output "$work/runs"
python diagnostics/summarize_tf32_training.py "$work/runs"
# 对已归档结果重算
python diagnostics/summarize_tf32_training.py results/metax-c500/tf32-alignment-2026-12-11 \
    --figure /tmp/loss-traces.png
python diagnostics/compare_storage_retry.py results/metax-c500/tf32-alignment-2026-12-11
```

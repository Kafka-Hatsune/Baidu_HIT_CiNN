# StarNet-S4 的 MetaX mcDNN TF32 精度对照

## 说明

[GitHub 模型目录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/main/starnet_s4)。本次检查关闭 mcDNN TF32 是否足以解决 MetaX Dyn/CINN 训练轨迹未对齐。四次运行均使用模型原有 `train.sh`，保留原训练数据、预训练权重、增强、损失、优化器和 CINN 路径；32 个 epoch、batch 64、seed 42，每次 512 个实际优化器更新。使用同一张 C500 卡 0 和相同的已安装 Paddle / MetaX 插件。[环境和加载库指纹](environment.json) · [依赖版本与数学库](dependencies.json) · [入口与探针指纹](source.json)

按默认 Dyn、默认 CINN、关闭 mcDNN TF32 的 Dyn、关闭 mcDNN TF32 的 CINN 串行运行。默认组不设置 `MCDNN_TF32_OVERRIDE`，关闭组设为 `0`；两组的 `NVIDIA_TF32_OVERRIDE` 均未设置。原训练入口的确定性配置、学习率和其他参数保持一致。该开关只针对 mcDNN，未在本次增加其他数学库或归约开关。

诊断通过模型目录内的 `sitecustomize.py` 观测原训练入口，在首个批次进入模型前保存优化器参数指纹，并记录每个实际消耗批次的全部张量指纹及更新使用的学习率。原模型前向、损失、反向及更新代码没有改写。首个基线快照含 450 个优化器参数，其中 104 个为 `stop_gradient`；不在该列表内的其他 buffer 不在该指纹覆盖范围。张量拷贝与哈希会增加同步开销，**这些运行只用于精度，不用于性能比较**。[运行脚本](../../../diagnostics/run_tf32_training.py) · [观测探针](../../../diagnostics/tf32_probe/sitecustomize.py)

四次运行初始优化器参数指纹：全部相同；实际输入流：全部逐批相同；学习率序列：全部相同。本轮实际最高学习率为 0.003。此处是 MetaX 内的开关对照，未重跑 A100，不能替代新的跨平台四路验收。

## 结果

**不能把 StarNet 的未对齐单独解释为缺少 `MCDNN_TF32_OVERRIDE=0`。** 四组输入、初始优化器参数和学习率均一致，关闭后仍有 481/512 个日志点超限。两组首步 Dyn/CINN 日志 Loss 都只相差 0.00001，之后随训练推进分叉；本次没有定位产生首处差异的算子。

关闭组的 CINN 末 50 条均值为 3.543939，Dyn 为 1.766930。单次轨迹不能证明关闭开关会普遍降低模型准确率；本轮未运行分类验证集评估。训练仍保留配置中的 `drop_path_rate=0.02`，输入核验不覆盖模型内部随机掩码，本轮没有将剩余偏差归因于随机层或某个反向 kernel。

| mcDNN TF32 设置 | Dyn 末 50 条日志均值 | CINN 末 50 条日志均值 | 日志 Loss 超限 | 首次超限（零基） | 日志 Loss 最大绝对差 | 实耗输入完全相同 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 默认（未设置） | 2.109828 | 1.784765 | 481/512 | 29 | 1.71225 | 512/512 |
| `MCDNN_TF32_OVERRIDE=0` | 1.766930 | 3.543939 | 481/512 | 28 | 3.19415 | 512/512 |

![MetaX 四种开关与模式的训练日志 Loss](loss-traces.png)

图中四条曲线对应本次 MetaX 的默认 Dyn、默认 CINN、关闭 mcDNN TF32 的 Dyn、关闭 mcDNN TF32 的 CINN。

中后段，默认 CINN 与关闭组 Dyn 的曲线较接近，默认 Dyn 与关闭组 CINN 则偏高。这一轮没有呈现统一的开关改善方向，不能把单次末值变化解释为某一种设置必然更准。

判据沿用该模型的现有比较方式：`abs(CINN − Dyn) > 0.001 + 0.01 × abs(Dyn)`。表内比较的是 PaddleClas 从本 epoch 起按样本数加权的日志均值，不等同于逐批原始 Loss。四次日志 Loss 全为有限值，没有 NaN/Inf，均须有完整 512 条 Loss 和 512 条优化器更新记录，且正常退出才能生成本汇总。末 50 条均值接近也不能替代逐步判定；该训练长度没有验证最终收敛。

| 核验对照 | 实耗输入完全相同 | 初始优化器参数 | 学习率序列 |
| --- | ---: | --- | --- |
| dyn_vs_cinn / default | 512/512 | 相同 | 相同 |
| dyn_vs_cinn / off | 512/512 | 相同 | 相同 |
| default_vs_off / dynamic | 512/512 | 相同 | 相同 |
| default_vs_off / cinn | 512/512 | 相同 | 相同 |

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

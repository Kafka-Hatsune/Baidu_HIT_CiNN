# MobileNetV4 关闭 mcDNN TF32 后的时钟与吞吐复测

## 说明

[GitHub 模型目录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/main/mobilenetv4_hybrid_large)。本次专门复查先前关闭 TF32 后，CINN 吞吐为 247.58 与 265.20 图像/秒的差别。原两组 Dyn 吞吐分别为 247.02 与 243.34，故提升为 0.23% 与 8.98%；其中 CINN 自身变化为 +7.11%，Dyn 为 −1.49%。[原始两轮记录](../mcdnn-tf32-performance-2026-12-11/README.md#关闭-tf32-后训练的重复性)

使用同一张 MetaX C500 卡 0，按 Dyn → CINN → CINN 串行启动三个独立训练进程。沿用原 `train.sh`、训练配置、预训练权重、在线增强、EMA 与每 epoch 保存/导出，batch 64、224 裁剪、seed 42、32 epoch、512 步、AdamW 峰值学习率 0.13。三次均设置 `MCDNN_TF32_OVERRIDE=0`、`FLAGS_cudnn_deterministic=true`，未设置算子黑名单。CPU governor 为 `performance`。训练入口与配置的 SHA-256 保存在 [config.json](config.json)。实际加载的 Paddle、CINN 和 MetaX 插件二进制指纹与上一轮一致。[环境及加载库指纹](environment.json)

进程外约每秒调用一次 `mx-smi`，保存时钟、利用率、温度、功耗、限频原因和 GPU 进程列表；不在训练中插入张量拷贝或精度探针。统计训练日志时间所在 UTC 秒内的硬件采样，避开启动、编译及轮间保存的空闲时间。另对 GPU 利用率 ≥50% 的训练样本单独统计。采样无法排除短于采样间隔的变化。[复测脚本](../../../diagnostics/monitor_mcdnn_training.py) · [汇总脚本](../../../diagnostics/summarize_mcdnn_clocks.py)

## 结果

**旧的 247.58 图像/秒低速未复现。** 本次两次 CINN 分别为 261.40、262.49，相对本次 Dyn 提升 5.56%、6.00%。按本次约定，将旧低速暂记为偶发降频；这是未复现后的归类，尚无旧运行期间的连续时钟记录来直接证明 CPU 或 GPU 曾降频。

本次纳入训练统计的 434 个采样点，核心与 MC 时钟始终为 1125 / 1800 MHz，没有活动的限频原因。仅保留 GPU 利用率 ≥50% 的 327 个采样点，结论相同。本次没有观察到训练期间的温度或功耗限频，也没有复现持续的 CINN 异常降速。

| 运行 | 稳态吞吐（图像/秒）† | 相对本次 Dyn | 完整作业（秒） | 训练秒内采样数 | GPU 核心 MHz（最小 / 中位 / 最大） | MC MHz（最小 / 中位 / 最大） | 最高热点温度（℃） | 最高板卡功耗（W） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 本次 Dyn | 247.64 | — | 635.1 | 147 | 1125 / 1125 / 1125 | 1800 / 1800 / 1800 | 51.25 | 160.45 |
| 本次 CINN 1 | 261.40 | +5.56% | 805.8 | 146 | 1125 / 1125 / 1125 | 1800 / 1800 / 1800 | 50.75 | 164.67 |
| 本次 CINN 2 | 262.49 | +6.00% | 831.2 | 141 | 1125 / 1125 / 1125 | 1800 / 1800 / 1800 | 50.50 | 162.16 |

两次 CINN 都与同一次本轮 Dyn 比较。吞吐继续使用去掉前 5 条后，余下 507 条日志 `ips` 的中位数；完整作业耗时包括启动、编译、每轮保存、导出和归档。三次均完成 512 步且正常退出，日志 Loss 全部有限。

312/512 和 270/512 个 CINN 日志 Loss 分别超出 `0.001 + 0.01 × abs(Dyn)`，所以 † 表示这些数值用于性能定位，不能当作训练精度已对齐的结果。日志 Loss 是 PaddleClas 的 epoch 内样本加权均值。[既有训练精度定位](../../training-alignment-2026-12-11/README.md)

[本次 Dyn 原始日志](dynamic/train.log) · [CINN 1 原始日志](cinn-1/train.log) · [CINN 2 原始日志](cinn-2/train.log) · [逐项统计](summary.json)

硬件原始记录分别为 [Dyn](dynamic/hardware.jsonl)、[CINN 1](cinn-1/hardware.jsonl)、[CINN 2](cinn-2/hardware.jsonl)，每个采样保留完整 `mx-smi` 输出。`Idle` / `Low Usage` 若出现在启动或轮间空闲阶段，不算作训练降频。

CINN 2 的完整记录有一个轮间空闲采样同时列出额外的 44 MiB `python3` GPU 上下文，当时 GPU 利用率为 0%；该进程已退出，来源未捕获。所有纳入训练秒统计的样本均只列出一个 GPU 进程。该空闲采样保留在原始记录中。

从模型目录复现和重算：

```bash
source /data/env.sh
export TZ=UTC
work=$(mktemp -d)
python diagnostics/monitor_mcdnn_training.py --output "$work/runs"
python diagnostics/summarize_mcdnn_clocks.py "$work/runs"
# 或对仓库内已经归档的结果重算
python diagnostics/summarize_mcdnn_clocks.py results/metax-c500/mcdnn-clocks-2026-12-11
```

# MobileNetV4_hybrid_large 在 MetaX C500 上的 mcDNN TF32 性能对照

## 学习率

MetaX C500 与 NVIDIA A100 的基准训练共用 AdamW 峰值学习率 **0.13**。对照两端 Dyn、CINN 的 `lr_used`，四条 512 步序列完全一致。按从 0 开始的步号，实际更新学习率依次为步 0 的 0、步 1 的 0.001625、步 79 的 0.128375 和步 80 的 0.13，随后余弦衰减。PaddleClas 在更新调度器后打印 `lr`，因此第一行日志显示 0.001625。0.001 是先前精度实验单独设置的低学习率对照。[训练配置](../../../train_config.yaml) · [MetaX 实际学习率](../training-alignment-2026-12-11/original-dynamic/steps.jsonl) · [A100 实际学习率](../../a100/training-alignment-2026-12-11/original-dynamic/steps.jsonl) · [PaddleClas 训练循环](https://github.com/PaddlePaddle/PaddleClas/blob/0d029b6b57b169a7c5c4896ed94be057c5be6f67/ppcls/engine/train/train.py)

## 稳态性能

| MetaX mcDNN 设置 | Dyn 训练（图像/秒） | CINN 训练（图像/秒） | 训练提升 | Dyn 推理（ms） | CINN 推理（ms） | 推理提升 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 默认（未设置） | 284.53 | 315.61 | +10.93% | 13.096 | 7.861 | +66.59% |
| `MCDNN_TF32_OVERRIDE=0` | 247.02 | 247.58 | +0.23% | 23.344 | 18.734 | +24.61% |

上表训练取首轮配对，推理取三次独立进程的时延中位数。关闭 TF32 后，三轮推理都是 CINN 更快。训练的稳态优势随重复运行而变，首轮为 0.23%，交换顺序后为 8.98%。计入启动、编译及每轮权重保存和导出后，两轮完整训练都是 Dyn 更早完成。

以各模式的默认结果为参照，关闭 mcDNN TF32 后，首轮 Dyn 训练吞吐下降 13.18%，CINN 下降 21.55%。反序复测相对同一默认值分别下降 14.48% 和 15.97%。推理时延增加 78.25%（Dyn）和 138.31%（CINN）。同设置的训练提升按 `CINN FPS / Dyn FPS − 1` 计算，推理提升按 `Dyn ms / CINN ms − 1` 计算。

同一张 C500（卡 0）串行运行。Paddle 版本是 `3.5.0.dev20261207+68a13f1cb72`，PaddleClas 提交为 `0d029b6b57b1`。训练和推理沿用本仓 `3bee2d3` 的入口、权重和输入设置。两种设置只切换 MetaX 的 `MCDNN_TF32_OVERRIDE`。训练入口保留 `FLAGS_cudnn_deterministic=true`，推理入口原有的 `NVIDIA_TF32_OVERRIDE=0` 在两组中一致。这里测量的是 MetaX 的开关效应。A100 的 CUDA 路径使用单独的 NVIDIA 开关。[测试次序、开关与退出码](runs.tsv) · [设备信息](device-before.log) · [推理入口](../../../infer_impl.py)

训练使用原 `train.sh`、原 `train_config.yaml`、单卡 FP32、Flowers 102、裁剪 224、batch 64、seed 42。每次运行 32 个 epoch，共 512 批。默认设置下每种模式各一次，关闭 TF32 后每种模式各两次。吞吐沿用视觉模型主表口径，舍去前 5 条日志，取余下 507 条 `ips` 的中位数。训练保留常规数据增强、优化器和 EMA。测速时没有逐批张量拷贝、哈希或梯度探针。这里的稳态吞吐不包含完整作业的启动和每个 epoch 的模型导出时间。[训练入口](../../../train.sh) · [双平台训练精度实验](../../training-alignment-2026-12-11/README.md)

推理使用官方权重、同一份固定输入 `[1,3,448,448]`，每个条件各启动 3 个独立进程。每个进程先完成首次前向，再预热 30 次，对随后的 200 次前向整体同步计时，计算单次平均耗时。表中取三个进程均值的中位数。三轮变换运行顺序，首次调用含编译的时间另存于各次 `inference.json`。历史主表使用预热 5 次、测量 50 次，本次开关变化只比较同轮新测结果。

| 轮次 | 默认 Dyn（ms） | 默认 CINN（ms） | 关闭 TF32 Dyn（ms） | 关闭 TF32 CINN（ms） |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 12.610 | 7.861 | 23.344 | 18.734 |
| 2 | 13.256 | 7.851 | 23.241 | 18.561 |
| 3 | 13.096 | 9.386 | 23.424 | 19.345 |

12 次推理的输入 SHA-256 均为 `6cdb10f60d9827152524f25df8d9c6738a3c36b76b2555ad17031b26383d015f`。每轮同设置下 Dyn/CINN 的输出均通过 `2e-3` 的绝对误差阈值，所有轮次的最大绝对差为 0.000191048。6 次训练均产生 512 条有限 Loss。按 `|CINN − Dyn| > 0.001 + 0.01 × |Dyn|`，首轮默认和关闭 TF32 后的训练日志分别有 306/512 和 281/512 个点超限，训练吞吐仅作为测速结果。[逐次汇总](summary.json)

关闭 TF32 后，推理首次前向的三进程中位数为 Dyn 5.70 秒、CINN 197.46 秒。计时从模型加载后开始，CINN 的首次前向包含编译。

从调用训练入口到入口退出，默认设置下 Dyn 用时 626 秒、CINN 804 秒。关闭 TF32 后 Dyn 用时 671 秒、CINN 841 秒。这里包含进程启动、CINN 首次编译、数据加载、每轮权重保存与模型导出，以及入口的归档步骤。上述完整作业时间取首轮，反序重复的结果另见下表。

## 关闭 TF32 后训练的重复性

第一次两种模式的稳态吞吐只差约 0.23%，因此额外在新进程中按相反顺序各跑了完整 512 步。以下每行按同一轮的两次训练配对比较。

| 运行顺序 | Dyn（图像/秒） | CINN（图像/秒） | CINN 相对 Dyn | CINN 更快的 epoch | Dyn 完整作业（秒） | CINN 完整作业（秒） | 日志 Loss 超限 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 先 CINN 后 Dyn | 247.02 | 247.58 | +0.23% | 20/32 | 671 | 841 | 281/512 |
| 先 Dyn 后 CINN | 243.34 | 265.20 | +8.98% | 32/32 | 644 | 813 | 238/512 |

两次运行之间，Dyn 自身吞吐下降 1.49%，CINN 自身吞吐上升 7.11%。这两轮都观察到正的训练吞吐差，增幅随运行而变。[第一次配对](round-1/off) · [反序配对](round-2/off)

## 复现与原始记录

在 C500 容器的模型目录执行以下命令，选一张空闲卡完成所有串行测量。

```bash
source /data/env.sh
export GPU_ID=0 OUT=$(mktemp -d)
bash diagnostics/benchmark_mcdnn_tf32.sh
python diagnostics/summarize_mcdnn_tf32.py "$OUT/raw" > "$OUT/summary.json"
```

可直接对本仓归档重算汇总。

```bash
python diagnostics/summarize_mcdnn_tf32.py results/metax-c500/mcdnn-tf32-performance-2026-12-11
```

首轮保存了四次训练及四次推理的逐次日志、配置摘要和数据。后两轮重复推理，第二轮还包含关闭 TF32 后反序重复的训练。各轮均包含 Dyn/CINN 推理输出比较。[第一轮](round-1) · [第二轮](round-2) · [第三轮](round-3) · [测速脚本](../../../diagnostics/benchmark_mcdnn_tf32.sh) · [汇总脚本](../../../diagnostics/summarize_mcdnn_tf32.py)

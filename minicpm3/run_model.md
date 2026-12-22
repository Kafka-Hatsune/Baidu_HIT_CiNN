# MiniCPM3 tiny 动态图与 CINN

> 运行入口会按需下载并校验固定输入。可在本目录先执行 `python3 prepare_inputs.py`，再用 `python3 prepare_inputs.py --check` 离线复核。
>
> 历史记录见 [results 分支](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/minicpm3/results)。文中读取历史 `results/` 的命令请在该分支的模型目录执行。

## 目录与入口

| 文件或目录 | 用途 |
| --- | --- |
| `run_model.sh` / `run_model_cinn.sh` | 分别运行动态图和 CINN 训练、推理 |
| `train.sh` / `infer.sh` | 通过 `MODE` 选择执行模式的单任务入口 |
| `run_model_common.sh` | 准备本模型环境、保存日志、调用 Python 和结果比较 |
| `run_model.py` | 本模型的构建、输入、训练与推理实现，接收 `--mode`、`--task`、`--output` |
| `compare.py` | 比较本模型的运行数据，核验两平台归档 |
| `paddleformers.commit` | 本模型使用的 PaddleFormers 提交 |
| `results/{metax-c500,a100}/` | 各平台的原始日志、逐步指标、推理输出和比较结果 |

本地 tokenizer、GSM8K 样本和源码补丁分别位于 `assets/`、`data/` 和 `patches/`。

## 双平台基准（2026-12-08）

使用 PaddleFormers 的 `tiny_minicpm3_config` 构建两层 MLA 文本模型，词表大小 2048。输入取自本目录的 [GSM8K 样本](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/minicpm3/data/gsm8k_24.jsonl) 和 [测试 tokenizer](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/minicpm3/assets/tokenizer.json)，与历史基准使用的文件逐字节一致。每条样本拼接问题、换行和答案，构造 64 个位置的下一 token 预测。CINN 编译完整文本前向。GSM8K 的数据来源和许可证见 [grade-school-math](https://github.com/openai/grade-school-math)。

启动时在临时源码副本应用 [MiniCPM3 跟踪补丁](patches/trace-forward.patch)，移除影响 dy2static 的前向文档装饰器，并用 `astype` 执行两处同设备 FP32 转换。

装饰器的影响已于 2026-12-09 做五组独立进程隔离复现：固定 `astype` 改写，仅改变三处装饰器是否保留。全部 eager 输出逐位一致；任意一处装饰器单独保留，CPU `to_static(full_graph=True)` 都报装饰器参数数量错误；全部删除后通过，静态输出与 eager 的最大绝对差为 0。该失败发生在 CINN 编译之前，原因是当前 dy2static 对接受可变参数的装饰器工厂进行了错误的调用重建。见 [原因、复现命令和完整日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/minicpm3/results/decorator-audit-20261209/README.md)。这项诊断不更新原双平台性能结果。

在 MXC500 使用 `source /data/env.sh`，在 A100 使用 `source /work/env.sh`。该次运行的 Paddle 构建分别为 `3.5.0.dev20261127` 和 `3.5.0.dev20261116`。将 `PADDLEFORMERS_DIR` 指向 [PaddleFormers 固定版本](https://github.com/yicycyc/PaddleFormers/tree/37661f1c716bcb98a7163722430210ddb30576a4)，入口会校验本目录的 [paddleformers.commit](paddleformers.commit)。

```bash
cd minicpm3
export PADDLEFORMERS_DIR=/path/to/PaddleFormers
export RESULTS_DIR="$(mktemp -d)"
./run_model.sh
./run_model_cinn.sh
python compare.py "$RESULTS_DIR"
```

两个入口各运行训练和推理。单项复测可在新的 `RESULTS_DIR` 下运行 `MODE=dynamic ./train.sh` 或 `MODE=cinn ./infer.sh`。默认写入本模型的 `results/`，已有同名运行目录会报错。原有 `./benchmark.sh dynamic|cinn [train|infer|all]` 入口仍可用，默认写入 `results/benchmark/`。

同一任务的 Dyn 和 CINN 均成功后，入口自动调用本目录 `compare.py`，生成 `comparison-train.json`、`comparison-infer.json` 及相应比较日志。

FP32，单卡，batch 1。NumPy 按固定种子 20260922 初始化权重，AdamW 学习率为 2e-5。训练轮转前 20 个样本，预热 5 步、计时 500 步。推理使用相同初始权重和第一个留出样本做 prefill，预热 10 次、计时 200 次。设备同步包围完整训练步或前向，取稳态中位数。可通过 `TRAIN_WARMUP`、`TRAIN_ITERS`、`INFER_WARMUP`、`INFER_ITERS` 调整次数。原测试在 A100 上使用物理卡 5，复测可通过 `GPU_ID` 选卡。

### 归档与核验

| 平台 | Dyn 最终 Loss | CINN 最终 Loss | Dyn 最大绝对 logits | CINN 最大绝对 logits | logits 最大绝对误差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [MXC500](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/minicpm3/results/metax-c500/comparison.json) | 7.225867 | 7.225868 | 0.779356 | 0.779356 | 0 |
| [A100](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/minicpm3/results/a100/comparison.json) | 7.225872 | 7.225872 | 0.779365 | 0.779365 | 1.192e-07 |

以 A100 为基准，两端 CINN 最终 Loss 的相对误差为 5.279e-07。推理误差取完整 logits 逐元素绝对差的最大值。

| 平台 | Dyn 推理 ms | CINN 推理 ms | 推理提升 | Dyn 训练样本/s | CINN 训练样本/s | 训练提升 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MXC500 | 4.705 | 0.806 | 483.8% | 96.03 | 320.20 | 233.5% |
| A100 | 5.838 | 0.678 | 760.9% | 88.25 | 337.48 | 282.4% |

提升比例均按 `(Dyn 中位耗时 / CINN 中位耗时 − 1) × 100%` 计算。

单项结果可用 `python compare.py "$RESULTS_DIR" --task train --report "$RESULTS_DIR/comparison-train.json"` 比较并保存，推理使用 `--task infer`。

在本目录运行 `python compare.py`，即可用 NumPy 从两端的逐步 Loss、逐次耗时和完整 logits 重算 8 组运行的对照值。`python compare.py results/metax-c500 results/a100` 输出两平台同模式的比较。各次运行的完整日志为 `results/<平台>/<模式>-<任务>/run.log`，同级 `data/` 含指标、初始权重与输入哈希，以及推理的 `logits.npy`。[跨平台对照与测试条件](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/minicpm3/results/comparison.json) · [MXC500 原始记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/minicpm3/results/metax-c500) · [A100 原始记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/minicpm3/results/a100)

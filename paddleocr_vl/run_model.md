# PaddleOCR-VL tiny 动态图与 CINN

> 历史记录见 [results 分支](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/paddleocr_vl/results)。文中读取历史 `results/` 的命令请在该分支的模型目录执行。

视觉 RoPE 开关 Triton 的独立消融见 [triton_ablation.md](triton_ablation.md)，完整日志与结果单独保存在 [results/triton/](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/paddleocr_vl/results/triton)。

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

图像及标签由本模型 `run_model.py` 生成，模型源码补丁位于 `patches/`。故障诊断资料随对应失败运行保存在 `results/metax-c500/cinn-train-unrestricted/`。

## 双平台基准（2026-12-08）

使用 PaddleFormers 的两层视觉与两层文本测试配置，词表大小 256。`run_model.py` 生成 24 个 28×28 的七段数字图样，每张图切成 4 个图块，并给出对应数字的转写标签。CINN 编译全部视觉编码块和语言解码块，计时覆盖完整图文前向。

启动时在临时源码副本应用 [视觉 RoPE 补丁](patches/native-rope.patch)，在两端使用原生 Paddle 实现。PaddleOCR-VL 的 CINN 训练默认排除 `slice` 融合，两端推理沿用原融合配置。未排除算子的 [MetaX 失败记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/paddleocr_vl/results/metax-c500/cinn-train-unrestricted/README.md) 和 [A100 对照](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/paddleocr_vl/results/a100/cinn-train-unrestricted) 单独保存。最终入口读回的实际设置见 [MetaX 短测](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/paddleocr_vl/results/metax-c500/entry-check) 和 [A100 短测](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/paddleocr_vl/results/a100/entry-check)。

在 MXC500 使用 `source /data/env.sh`，在 A100 使用 `source /work/env.sh`。该次运行的 Paddle 构建分别为 `3.5.0.dev20261127` 和 `3.5.0.dev20261116`。将 `PADDLEFORMERS_DIR` 指向 [PaddleFormers 固定版本](https://github.com/yicycyc/PaddleFormers/tree/37661f1c716bcb98a7163722430210ddb30576a4)，入口会校验本目录的 [paddleformers.commit](paddleformers.commit)。

```bash
cd paddleocr_vl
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
| [MXC500](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/paddleocr_vl/results/metax-c500/comparison.json) | 0.860310 | 0.860667 | 0.713698 | 0.713698 | 0 |
| [A100](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/paddleocr_vl/results/a100/comparison.json) | 0.860487 | 0.860487 | 0.713749 | 0.713749 | 2.384e-07 |

以 A100 为基准，两端 CINN 最终 Loss 的相对误差为 0.0002098。推理误差取完整 logits 逐元素绝对差的最大值。

| 平台 | Dyn 推理 ms | CINN 推理 ms | 推理提升 | Dyn 训练样本/s | CINN 训练样本/s | 训练提升 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MXC500 | 10.808 | 7.949 | 36.0% | 49.99 | 54.76 | 9.5% |
| A100 | 14.192 | 7.525 | 88.6% | 50.82 | 72.04 | 41.8% |

提升比例均按 `(Dyn 中位耗时 / CINN 中位耗时 − 1) × 100%` 计算。

单项结果可用 `python compare.py "$RESULTS_DIR" --task train --report "$RESULTS_DIR/comparison-train.json"` 比较并保存，推理使用 `--task infer`。

在本目录运行 `python compare.py`，即可用 NumPy 从两端的逐步 Loss、逐次耗时和完整 logits 重算 8 组运行的对照值。`python compare.py results/metax-c500 results/a100` 输出两平台同模式的比较。各次运行的完整日志为 `results/<平台>/<模式>-<任务>/run.log`，同级 `data/` 含指标、初始权重与输入哈希，以及推理的 `logits.npy`。[跨平台对照与测试条件](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/paddleocr_vl/results/comparison.json) · [MXC500 原始记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/paddleocr_vl/results/metax-c500) · [A100 原始记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/paddleocr_vl/results/a100)

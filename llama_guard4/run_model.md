# Llama Guard4 图文 tiny 动态图/CINN

> 运行入口会按需下载并校验固定输入。可在本目录先执行 `python3 prepare_inputs.py`，再用 `python3 prepare_inputs.py --check` 离线复核。
>
> 历史记录见 [results 分支](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/llama_guard4/results)。文中读取历史 `results/` 的命令请在该分支的模型目录执行。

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

本地配置、tokenizer 和样本位于 `assets/`、`data/`。外部 checkpoint 的运行逻辑在同目录 `checkpoint_impl.py`，由 `run_checkpoint.sh` 调用。

## 双平台基准（2026-12-08）

使用 PaddleFormers 的 `get_tiny_config` 构建图文模型，词表大小 202048。输入是本目录的 24 张 ImageNet 缩略图及其类别 ID 文本，图像尺寸 28×28，序列长度 64。CINN 编译全部视觉编码块和语言解码块，图文打包和投影也计入端到端耗时。

在 MXC500 使用 `source /data/env.sh`，在 A100 使用 `source /work/env.sh`。该次运行的 Paddle 构建分别为 `3.5.0.dev20261127` 和 `3.5.0.dev20261116`。将 `PADDLEFORMERS_DIR` 指向 [PaddleFormers 固定版本](https://github.com/yicycyc/PaddleFormers/tree/37661f1c716bcb98a7163722430210ddb30576a4)，入口会校验本目录的 [paddleformers.commit](paddleformers.commit)。

```bash
cd llama_guard4
export PADDLEFORMERS_DIR=/path/to/PaddleFormers
unset CHECKPOINT_DIR  # 使用双平台基准的确定性初始化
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
| [MXC500](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/llama_guard4/results/metax-c500/comparison.json) | 1.139786 | 1.139784 | 0.839650 | 0.839650 | 5.99e-06 |
| [A100](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/llama_guard4/results/a100/comparison.json) | 1.139791 | 1.139791 | 0.839521 | 0.839522 | 3.576e-07 |

以 A100 为基准，两端 CINN 最终 Loss 的相对误差为 5.962e-06。推理误差取完整 logits 逐元素绝对差的最大值。

| 平台 | Dyn 推理 ms | CINN 推理 ms | 推理提升 | Dyn 训练样本/s | CINN 训练样本/s | 训练提升 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MXC500 | 7.765 | 4.439 | 74.9% | 52.72 | 103.33 | 96.0% |
| A100 | 8.257 | 4.364 | 89.2% | 53.56 | 85.94 | 60.4% |

提升比例均按 `(Dyn 中位耗时 / CINN 中位耗时 − 1) × 100%` 计算。

单项结果可用 `python compare.py "$RESULTS_DIR" --task train --report "$RESULTS_DIR/comparison-train.json"` 比较并保存，推理使用 `--task infer`。

在本目录运行 `python compare.py`，即可用 NumPy 从两端的逐步 Loss、逐次耗时和完整 logits 重算 8 组运行的对照值。`python compare.py results/metax-c500 results/a100` 输出两平台同模式的比较。各次运行的完整日志为 `results/<平台>/<模式>-<任务>/run.log`，同级 `data/` 含指标、初始权重与输入哈希，以及推理的 `logits.npy`。[跨平台对照与测试条件](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/llama_guard4/results/comparison.json) · [MXC500 原始记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/llama_guard4/results/metax-c500) · [A100 原始记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/llama_guard4/results/a100)

## 使用外部 checkpoint 的历史测试

设置 `CHECKPOINT_DIR` 后，相同的标准入口通过本目录的 `run_checkpoint.sh` 调用本目录 `checkpoint_impl.py`。以下为该配置的运行说明和历史数据。

本目录是随机初始化的框架测试模型（25997120参数），不是完整 Llama Guard4，也不评价安全分类能力。仅图文，不含音频。FP32、关闭TF32、batch1、seq64、28×28图像；文本为图像类别ID描述，20训练/4留出真实图片。实际网络由固定源码 `tests/transformers/llama4/test_multimodal.py:get_tiny_config` 构建，将文本词表设为202048、image token设为200092；assets/config.json来自上游缩层资产，不用它构建本次tiny，实际配置保存在运行产物config/中。

### 环境和源码

Python3.10.20、Paddle3.5.0.dev20260722，commit `08de6be508389d5277b02e78fbc8742f1ed78160`，编译CUDA12.6，V100S 32GB，驱动580.105.08。依赖 transformers5.3.0、tokenizers0.22.2、numpy1.26.4、Pillow12.3.0；按PaddleFormers requirements准备其余依赖。单卡无AMP、无DP/PP/MP。

```bash
git clone https://github.com/yicycyc/PaddleFormers.git /path/to/PaddleFormers
git -C /path/to/PaddleFormers checkout 37661f1c716bcb98a7163722430210ddb30576a4
```

脚本验证paddleformers.commit与干净工作树，不自动改模型源码。模型适配仅是Python侧config.get与编译边界：视觉wrapper返回Tensor，外层恢复ModelOutput；逐文本decoder层编译，图文组装、loss和optimizer留在动态图，不称全图编译。CINN日志必须有 `Compiling subgraph with CINN backend`，否则入口失败。

### 权重与数据

权重不上传、不自动下载；CHECKPOINT_DIR应包含initial.pdparams（共同随机起点）、inference.pdparams（历史动态图300步权重，两端推理共用）。大小和SHA256见asset_manifest.json。缺少权重直接报错，不自动创建。恢复状态只加载可信来源文件。

data/images24.npz与images_manifest.json是历史测试的小图像集与来源记录；沿用ImageNet子集类别ID，RGB通过PIL resize到28×28，再/127.5-1。文本 `Image class ID: <id>.`，前插图像token，不加额外特殊token，最多65token构造64token输入和下一tokenlabels，padding labels=-100。assets中的tokenizer继承上游Llama Guard4资产，使用时遵守Meta Llama4许可证及上游条款：https://huggingface.co/meta-llama/Llama-Guard-4-12B 。不将本仓解释为对上游资产重新授权。

### 运行

```bash
cd llama_guard4
export PADDLEFORMERS_DIR=/path/to/PaddleFormers
export CHECKPOINT_DIR=/path/to/local-guard4-weights
export PYTHON_BIN=/path/to/python
./run_model.sh
./run_model_cinn.sh
```

默认快速入口分别执行20步训练及独立进程推理（预热10/计时30），训练是AdamW lr=2e-5真实参数更新，不是零学习率。GPU_ID默认0；重复运行需新的RESULTS_DIR，拒绝覆盖。正式训练/独立推理：

```bash
MODE=dynamic STEPS=10000 RESULTS_DIR=results/full ./train.sh
MODE=cinn STEPS=10000 RESULTS_DIR=results/full ./train.sh
MODE=dynamic RESULTS_DIR=results/infer1 ./infer.sh
MODE=cinn RESULTS_DIR=results/infer1 ./infer.sh
MODE=dynamic STEPS=10000 RESUME=/path/to/training_state.pdstate \
  RESULTS_DIR=results/resumed ./train.sh
```

每500步及结束保存模型/优化器/RNG；每100步评估4条留出数据。20步只证明入口可用，不能替代已有10000步子集拟合证据。本次交付回归不重新执行完整长跑。

### 结果

results/<mode>-train下有逐步loss.jsonl、validation.jsonl、grads.npz、final.pdparams及training_state.pdstate；<mode>-infer下有logits.npy和inference.json（逐次耗时、均值、中位数）；run.json记录权重参数哈希与版本，inputs.npz记录输入。结果与权重不入Git。

推理是固定图文前向，非generate，计时不含预处理/H2D，每次前后GPU同步，排除预热及首次编译。训练首步含诊断保存，不计入稳态。吞吐提升=(dynamic_ms/cinn_ms-1)×100%；延迟下降=(1-cinn_ms/dynamic_ms)×100%。该tiny结果不代表完整模型部署性能。

2026-10-07新入口本地回归：动态/CINN各20步训练及独立推理正常退出，CINN两任务均有编译标志。20步loss最大差1.19e-7；对齐视觉wrapper参数名前缀后，63个首步梯度最大差5.25e-6，无非零梯度丢失。推理最大差5.36e-6；动态图输入、权重哈希和logits与历史验收一致。本轮前向中位8.750/4.065ms，仅单次入口回归。动态断点step20恢复到22通过，未重跑10000步。

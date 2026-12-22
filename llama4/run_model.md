# Llama4 text tiny 动态图/CINN 复现

> 运行入口会按需下载并校验固定输入。可在本目录先执行 `python3 prepare_inputs.py`，再用 `python3 prepare_inputs.py --check` 离线复核。
>
> 历史记录见 [results 分支](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/llama4/results)。文中读取历史 `results/` 的命令请在该分支的模型目录执行。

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

使用本目录 `assets/config.json` 构建两层 MoE 文本模型。用本地测试 tokenizer 将 24 条 GSM8K 问答转换为长度 64 的下一 token 预测样本。CINN 编译完整文本前向。

在 MXC500 使用 `source /data/env.sh`，在 A100 使用 `source /work/env.sh`。该次运行的 Paddle 构建分别为 `3.5.0.dev20261127` 和 `3.5.0.dev20261116`。将 `PADDLEFORMERS_DIR` 指向 [PaddleFormers 固定版本](https://github.com/yicycyc/PaddleFormers/tree/37661f1c716bcb98a7163722430210ddb30576a4)，入口会校验本目录的 [paddleformers.commit](paddleformers.commit)。

```bash
cd llama4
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
| [MXC500](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/llama4/results/metax-c500/comparison.json) | 7.276876 | 7.276875 | 0.549112 | 0.549112 | 2.757e-07 |
| [A100](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/llama4/results/a100/comparison.json) | 7.276898 | 7.276898 | 0.549151 | 0.549151 | 8.941e-08 |

以 A100 为基准，两端 CINN 最终 Loss 的相对误差为 3.276e-06。推理误差取完整 logits 逐元素绝对差的最大值。

| 平台 | Dyn 推理 ms | CINN 推理 ms | 推理提升 | Dyn 训练样本/s | CINN 训练样本/s | 训练提升 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MXC500 | 6.110 | 1.265 | 383.2% | 81.78 | 253.00 | 209.4% |
| A100 | 6.448 | 1.059 | 508.7% | 81.60 | 269.49 | 230.3% |

提升比例均按 `(Dyn 中位耗时 / CINN 中位耗时 − 1) × 100%` 计算。

单项结果可用 `python compare.py "$RESULTS_DIR" --task train --report "$RESULTS_DIR/comparison-train.json"` 比较并保存，推理使用 `--task infer`。

在本目录运行 `python compare.py`，即可用 NumPy 从两端的逐步 Loss、逐次耗时和完整 logits 重算 8 组运行的对照值。`python compare.py results/metax-c500 results/a100` 输出两平台同模式的比较。各次运行的完整日志为 `results/<平台>/<模式>-<任务>/run.log`，同级 `data/` 含指标、初始权重与输入哈希，以及推理的 `logits.npy`。[跨平台对照与测试条件](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/llama4/results/comparison.json) · [MXC500 原始记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/llama4/results/metax-c500) · [A100 原始记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/llama4/results/a100)

## 使用外部 checkpoint 的历史测试

设置 `CHECKPOINT_DIR` 后，相同的标准入口通过本目录的 `run_checkpoint.sh` 调用本目录 `checkpoint_impl.py`。以下为该配置的运行说明和历史数据。

### 范围

这是框架测试用随机 tiny，不是完整 Llama4 或原始预训练权重缩层。152992 参数、2 层、hidden32、4 个本地专家、FP32、batch1、seq64、eager attention、TF32 关闭。训练使用 GSM8K 固定20条训练/4条留出样本；目标是训练子集拟合，不是回答质量。Llama Guard4 不包含在本目录。

本目录保留历史实验计算路径。CINN 编译整个文本 forward wrapper；loss、optimizer 和数据循环在 wrapper 外执行，反向穿过已编译 forward。唯一配置适配是用 `not_to_static` 包裹实例的 `config.get`，避免 AST 追踪配置对象；没有修改 PaddleFormers 源文件。CINN 生效以日志中的 `Compiling subgraph with CINN backend` 为准，启动脚本缺少标志即失败。

### 环境和源码

验证环境：V100S 32GB，Python3.10.20，Paddle3.5.0.dev20260722，Paddle commit `08de6be508389d5277b02e78fbc8742f1ed78160`，编译CUDA12.6；驱动580.105.08。FP32，无AMP、无分布式。依赖包括 transformers5.3.0、tokenizers0.22.2、numpy1.26.4、Pillow12.3.0；PaddleFormers 使用源码而不是 pip 安装包。

使用与历史验收一致的提交，不自动切换最新 develop：

```bash
git clone https://github.com/yicycyc/PaddleFormers.git /path/to/PaddleFormers
git -C /path/to/PaddleFormers checkout 37661f1c716bcb98a7163722430210ddb30576a4
```

在兼容的 Paddle GPU 环境中按上游 requirements 安装依赖。脚本校验 HEAD 与 `paddleformers.commit` 一致且无已跟踪文件修改；不会自动改你的源码工作树。不同模型需要不同提交时，请使用独立 worktree。

### 本地权重（本次不上传）

设置 `CHECKPOINT_DIR` 指向包含以下文件的目录：

- `initial.pdparams`：原随机初始化，训练两端共同起点。
- `inference.pdparams`：原300步动态图训练后的 checkpoint，两端推理共同使用；这也是543.33%复核的权重，不是30000步最终权重。

配置和小型测试 tokenizer 位于 assets；所有文件大小与SHA256位于 `asset_manifest.json`。脚本不在缺少权重时重新随机初始化，不自动下载、不上传权重。第三方仍需由维护者单独提供这两个文件。

### 入口

```bash
cd llama4
export PADDLEFORMERS_DIR=/path/to/PaddleFormers
export CHECKPOINT_DIR=/path/to/llama4-local-weights
export PYTHON_BIN=/path/to/python
./run_model.sh
./run_model_cinn.sh
```

每个入口依次启动独立的训练和推理进程。默认训练20步，AdamW lr=2e-5（真实更新，沿用原默认weight_decay）；默认推理预热50次、计时200次。`GPU_ID` 默认0。重复运行必须指定新的 `RESULTS_DIR`，不会覆盖旧结果。

单任务或完整训练：

```bash
MODE=dynamic STEPS=30000 RESULTS_DIR=results/full ./train.sh
MODE=cinn STEPS=30000 RESULTS_DIR=results/full ./train.sh
MODE=dynamic RESULTS_DIR=results/repeat1 ./infer.sh
MODE=cinn RESULTS_DIR=results/repeat1 ./infer.sh
# 从本入口生成的完整训练状态续跑，仍提供同一 initial.pdparams
MODE=dynamic STEPS=30000 RESUME=/path/to/training_state.pdstate \
  RESULTS_DIR=results/resumed ./train.sh
```

checkpoint/optimizer/RNG每500步及结束保存；RESUME只能加载可信来源文件。20步只是快速验证，不能替代30000步的历史子集拟合证据。数据预处理：question + 换行 + answer，tokenizer不添加特殊token，最多65token，构造成64token输入及下一token标签，padding label=-100；固定顺序轮转20条，每100步评估4条留出样本。GSM8K来源：https://github.com/openai/grade-school-math （MIT）；本目录只包含24条测试样本，tokenizer是测试资产，不是官方完整Llama4 tokenizer。

### 产物与性能定义

- `results/<mode>-train/loss.jsonl`：每步loss及耗时；另有 validation.jsonl、完整恢复状态和 final.pdparams。
- `results/<mode>-infer/inference.json`：预热后每次耗时、平均值、中位数；logits.npy用于数值比较。
- `run.json`：参数哈希、源码/Paddle版本；inputs.npz记录实际输入。
- 同级 `.log`：完整运行日志；结果和训练产生的权重默认不入 Git。

推理是同一固定输入的完整logits前向，不是自回归生成。不包含数据读取、预处理及H2D；每次计时前后同步GPU，排除预热/首次编译。训练首步还包含诊断输出保存，不能计入稳态。吞吐提升=(动态耗时/CINN耗时-1)×100%；延迟下降=(1-CINN耗时/动态耗时)×100%，两者不可混用。

历史独占GPU三组复测：动态6.593/6.542/6.598ms，CINN1.013/1.025/1.026ms，跨组中位耗时对应吞吐+543.33%、延迟-84.46%，logits最大差3.58e-6。仅说明该tiny固定前向的收益，不推广到完整模型。正式复核建议交替动态/CINN顺序，运行三组。

本次交付入口只做短程训推及续训接口回归，不宣称重新执行30000步；已有长跑证据与新入口回归分开记录。

2026-10-07 本地入口回归通过：动态/CINN均20步训练且均完成独立推理；共同初始权重哈希一致，20步loss最大差9.54e-7、首步梯度最大差9.54e-7，无非零梯度消失。推理输入/参数哈希与历史实验一致，logits最大差3.58e-6；本轮推理中位6.719/1.046ms，仅作入口回归，不替换三组正式复核。动态恢复从step20正确继续执行step20、21。CINN训练与推理日志均有编译标志，进程正常退出。原始本地日志未提交；[results 分支的 reference_results](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/llama4/reference_results) 提供历史三组复核摘要。

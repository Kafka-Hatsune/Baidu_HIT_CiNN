# DINOv3 ViT-S/16 encoder：Dyn / CINN 双平台测试

> 运行入口会按需下载并校验固定输入。可在本目录先执行 `python3 prepare_inputs.py`，再用 `python3 prepare_inputs.py --check` 离线复核。
>
> 历史记录见 [results 分支](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/dinov3_encoder/results)。文中读取历史 `results/` 的命令请在该分支的模型目录执行。

源码来自 [PaddleClas PR #3401](https://github.com/PaddlePaddle/PaddleClas/pull/3401)，固定提交 `1ce866e67db55ae21761acbf7df1d3f466fe0936`。截至 2026-12-08，该 PR 仍未合并。完整源文件及许可证保存在 `upstream/`，来源和 SHA-256 见 `source.json`。

采用原始 ViT-S/16：12 层、384 维、6 个注意力头、4 个 register token、卷积 patch embedding 和二维 RoPE。输入 224×224，推理输出全部 201 个归一化 token。训练附加固定 NumPy 种子初始化的 1000 类线性分类头，更新全部 encoder 参数，以真实 ImageNet 标签计算交叉熵。这是 encoder 的监督微调数值与性能测试；训练 Loss 不代表 DINO 自监督预训练损失。

## 本目录文件

| 文件 | 用途 |
| --- | --- |
| `run_model.sh` / `run_model_cinn.sh` | eager / CINN 的训练与推理入口 |
| `train.sh` / `infer.sh` | 单项任务入口，通过 `MODE` 选择模式 |
| `run_model_common.sh` / `run_model.py` | 环境、日志、模型、训练、推理和计时 |
| `prepare_assets.py` / `source.json` | 校验源码及官方预训练权重，必要时下载权重 |
| `upstream/` / `patches/` | 固定源码、许可证和独立导入补丁 |
| `data/` / `prepare_data.py` | 固定输入及重建脚本 |
| `compare.py` | 核验原始数据，进行模式内和跨平台比较 |
| `results/{metax-c500,a100}/` | 完整日志、逐步指标、推理特征和对照结果 |

仅在临时副本去掉未调用的 PaddleClas 权重下载器导入；权重由本目录执行 SHA-256 和全部参数名、形状校验后加载。补丁不改模型计算。

## 运行

先加载设备环境：MetaX 使用 `source /data/env.sh`，A100 使用 `source /work/env.sh`。需要 Paddle（含对应设备及 CINN 支持）和 NumPy。默认下载官方权重到本目录 `.cache/`；也可用 `CHECKPOINT_PATH` 指定已下载文件，仍校验相同哈希。

```bash
cd dinov3_encoder
export GPU_ID=0
export RESULTS_DIR="$PWD/results/metax-c500" # A100 改为 results/a100
./run_model.sh
./run_model_cinn.sh
python compare.py "$RESULTS_DIR" --report "$RESULTS_DIR/comparison.json"
```

单项任务：`MODE=cinn ./train.sh` 或 `MODE=dynamic ./infer.sh`。已有运行目录会被拒绝覆盖；复测请设置新的 `RESULTS_DIR`。每项 Dyn/CINN 均成功后自动生成 `comparison-train.json` 或 `comparison-infer.json`。

## 固定测试条件

- FP32，显式设置并读回 `FLAGS_cublas_allow_tf32=false`、`FLAGS_cudnn_allow_tf32=false`，同时设置 `NVIDIA_TF32_OVERRIDE=0`、`MCDNN_TF32_OVERRIDE=0`，种子 20260922；使用相同官方预训练 encoder 权重，推理独立重新加载初始权重。
- 数据为仓库既有 RGB224 ImageNet 子集的平衡选择：10 类各 4 张训练图，另有 4 张验证图；文件列表和哈希见 `data/manifest.json`。除固定 ImageNet mean/std 外不做随机增强。
- 训练 batch 4，AdamW，学习率 `2e-6`，weight decay `0.01`，预热 5 步后计时 500 步。循环使用固定训练顺序；日志保存全部 505 步。
- 推理 batch 1，固定首张验证图预热 10 次、计时 200 次；另保存全部 4 张验证图的完整特征，用于逐元素比较。
- GPU 同步包围完整训练步（前向、反向、优化器）或前向；不含数据预处理、H2D 和日志写入。稳态中位数不含预热和首次编译。
- CINN 使用 `paddle.jit.to_static(..., full_graph=True, backend="CINN")`。完整模型参与转换，日志须有 CINN 编译标记。失败保留日志及已完成的逐步记录。

可用 `TRAIN_WARMUP`、`TRAIN_ITERS`、`INFER_WARMUP`、`INFER_ITERS` 调整短测次数。正式结果与短测分别保存。

原始数据位于 `<平台>/<模式>-<任务>/data/`：`run.json` 为配置和输入/权重/源码标识，`steps.jsonl` 为每步 Loss 与耗时，`metrics.json` 为完整数值序列，`outputs.npz` 为推理特征。吞吐为 `batch×1000/median_ms`；性能提升为 `(Dyn_ms/CINN_ms−1)×100%`。本测试衡量数值一致性与执行性能，不等同于完整 ImageNet 精度评测。

两端测试结束后执行 `python compare.py --report results/comparison.json`，核验原始记录并生成双平台对照。安装 NumPy、matplotlib 后，执行 `python render_report.py` 重建结果表及全部训练步骤的曲线。

使用上述 shell 入口会在导入 Paddle 前固定底层库精度，并将实际环境写入 `launch.json`。MetaX 的 mcDNN 默认数学模式可能对 FP32 卷积采用 TF32；只设置 Paddle TF32 flags 不能替代 `MCDNN_TF32_OVERRIDE=0`。直接调用 `run_model.py` 时，也须先导出该环境变量。A100 不使用 mcDNN，此变量不改变其计算。

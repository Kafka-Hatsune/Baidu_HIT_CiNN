# YOLO11-n 目标检测：Dyn / CINN 双平台测试

> 运行入口会按需下载并校验固定输入。可在本目录先执行 `python3 prepare_inputs.py`，再用 `python3 prepare_inputs.py --check` 离线复核。
>
> 历史记录见 [results 分支](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/yolo11_det/results)。文中读取历史 `results/` 的命令请在该分支的模型目录执行。

源码来自 [PaddlePaddle/PaddleYOLO](https://github.com/PaddlePaddle/PaddleYOLO/tree/d33257e0b91566006807094a7ea7c09a0a5491be/configs/yolo11)，固定提交 `d33257e0b91566006807094a7ea7c09a0a5491be`，配置为 `configs/yolo11/yolo11_n_600e_coco.yml`。本目录测试完整的 80 类目标检测网络。仓库已有 `yolo11/` 为独立的分类模型测试。

## 本目录文件

官方转换权重额外包含固定的 `model.model.23.dfl.conv.weight`。入口严格验证其形状为 `[1,16,1,1]`、数值为 `0…15`，与 PaddleYOLO 的 `paddle.arange(16)` 投影一致后移除这一冗余项；其余参数名和形状必须全部匹配。

| 文件 | 用途 |
| --- | --- |
| `run_model.sh` / `run_model_cinn.sh` | eager / CINN 的训练与推理入口 |
| `train.sh` / `infer.sh` | 单项任务入口，通过 `MODE` 选择模式 |
| `run_model_common.sh` / `run_model.py` | 环境、日志、模型、训练、推理和计时 |
| `prepare_assets.py` / `source.json` / `source_files.json` | 固定源码和官方权重的下载与 SHA-256 校验 |
| `patches/import-indent.patch` | 修复固定源码中 `ppdet/utils/check.py` 的文档字符串缩进 |
| `data/` / `prepare_data.py` | COCO128 固定图像、标注及重建脚本 |
| `compare.py` | 核验原始数据，进行模式内和跨平台比较 |
| `results/{metax-c500,a100}/` | 完整日志、逐步指标、推理输出和对照结果 |

## 运行

先加载设备环境：MetaX 使用 `source /data/env.sh`，A100 使用 `source /work/env.sh`。依赖为对应 Paddle、NumPy 和 PaddleYOLO 的运行依赖。默认在本目录 `.cache/` 下载源码及官方权重，校验固定哈希并应用导入补丁；也可指定 `CHECKPOINT_PATH` 与 `PADDLEYOLO_DIR`，仍校验权重、提交标识及全部登记的源码文件。

```bash
cd yolo11_det
export GPU_ID=0
export RESULTS_DIR="$PWD/results/metax-c500" # A100 改为 results/a100
./run_model.sh
./run_model_cinn.sh
python compare.py "$RESULTS_DIR" --report "$RESULTS_DIR/comparison.json"
```

单项任务：`MODE=cinn ./train.sh` 或 `MODE=dynamic ./infer.sh`。已有运行目录会被拒绝覆盖；复测请设置新的 `RESULTS_DIR`。每项 Dyn/CINN 均成功后自动生成 `comparison-train.json` 或 `comparison-infer.json`。

## 固定测试条件

- FP32，显式设置并读回 `FLAGS_cublas_allow_tf32=false`、`FLAGS_cudnn_allow_tf32=false`，同时设置 `NVIDIA_TF32_OVERRIDE=0`、`MCDNN_TF32_OVERRIDE=0`，种子 20260922，单设备原生 BatchNorm。模型结构及 80 类头保持官方配置，推理独立加载同一初始权重。
- 数据来自公开 COCO128，按文件名取前 24 张；前 20 张训练，后 4 张用于推理。使用真实 COCO80 类别及检测框。离线固定 RGB640 letterbox 输入，运行时除以 255；不做随机增强。来源、预处理和每张图的哈希见 `data/manifest.json`。
- 训练使用原始 TaskAlignedAssigner、BCE、CIoU 和 DFL 损失，`num_gpus=1`；batch 4，AdamW，学习率 `1e-5`，weight decay `0.01`；预热 5 步、稳态计时 500 步，保存全部 505 步及损失分量。
- 推理 batch 1，完整网络、解码与 NMS 均计时；固定首张留出图预热 10 次、计时 200 次，另保存 4 张留出图的密集分数、距离预测、检测框及检测数。
- 同步计时覆盖完整训练步或推理前向；排除预处理、H2D、日志和首次编译。原生 BN 保留，其余算子沿用 CINN 默认分解。
- CINN 使用 `paddle.jit.to_static(..., full_graph=True, backend="CINN")`。完整模型参与转换，日志须有 CINN 编译标记。失败保留日志及已完成的逐步记录。

可用 `TRAIN_WARMUP`、`TRAIN_ITERS`、`INFER_WARMUP`、`INFER_ITERS` 调整短测次数。正式结果与短测分别保存。

原始数据位于 `<平台>/<模式>-<任务>/data/`：`run.json` 为配置和输入/权重/源码标识，`steps.jsonl` 为每步 Loss、各损失分量与耗时，`metrics.json` 为完整数值序列，`outputs.npz` 为推理输出。密集分数和距离逐元素比较；NMS 检测结果按类别、分数与坐标容差做一对一无序匹配，并记录未匹配数量。此测试衡量数值一致性与执行性能，不等同于 COCO 全量 mAP 评测。

吞吐为 `batch×1000/median_ms`；性能提升为 `(Dyn_ms/CINN_ms−1)×100%`。两端测试结束后执行 `python compare.py --report results/comparison.json`，核验原始记录并生成双平台对照。安装 NumPy、matplotlib 后，执行 `python render_report.py` 重建结果表及全部训练步骤的曲线。

使用上述 shell 入口会在导入 Paddle 前固定底层库精度，并将实际环境写入 `launch.json`。MetaX 的 mcDNN 默认数学模式可能对 FP32 卷积采用 TF32；只设置 Paddle TF32 flags 不能替代 `MCDNN_TF32_OVERRIDE=0`。直接调用 `run_model.py` 时，也须先导出该环境变量。A100 不使用 mcDNN，此变量不改变其计算。

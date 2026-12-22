# MobileNetV4_hybrid_large（PaddleX 官方分类模型）

> 历史记录见 [results 分支](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/mobilenetv4_hybrid_large/results)。文中读取历史 `results/` 的命令请在该分支的模型目录执行。

- **来源**：PaddleX 3.7 官方模型 `MobileNetV4_hybrid_large`，图像分类，官方推理输入 **448×448**。架构来自
  `paddlex/configs/modules/image_classification/MobileNetV4_hybrid_large.yaml`。
- **推理依赖**：`paddle.inference`（PIR / `enable_cinn()`），官方权重 `inference.json`+`inference.pdiparams`。
- **训练依赖**：PaddleClas（经 PaddleX `--install`）。

单卡 FP32。推理入口设置 `NVIDIA_TF32_OVERRIDE=0`。MetaX 的 mcDNN 开关是 `MCDNN_TF32_OVERRIDE`，基准训练和推理沿用进程环境。默认设置和显式关闭后的速度见 [C500 训练与推理性能对照](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/mobilenetv4_hybrid_large/results/metax-c500/mcdnn-tf32-performance-2026-12-11/README.md)。

## 环境依赖

```bash
source /data/env.sh
paddlex --install PaddleClas --no_deps -y
pip install --no-deps opencv-python-headless==4.6.0.66 easydict faiss-cpu gast==0.3.3
```

## 推理流程（eager baseline vs CINN）

```bash
./run_model.sh        # dynamic
./run_model_cinn.sh   # cinn, 自动生成 results/comparison.json
```

- 权重默认 `~/.paddlex/official_models/MobileNetV4_hybrid_large`（`CHECKPOINT_DIR` 可覆盖，校验 SHA256）。
- 输入 `x:[1,3,448,448]`；**官方输入必须 448×448**，用 224 会因子图 reshape 尺寸不符报错。
- CINN 生效判定：`Compiling subgraph with CINN backend`。

实测（metax_gpu:0，CPU performance 调频，eager baseline）：dynamic 17.09 ms、cinn 7.57 ms，**2.26x**，
`max_abs_diff = 8.58e-5` ≤ 2e-3，**PASS**。

实测（A100 GPU，CPU performance 调频，eager baseline，2026-12-04）：dynamic 11.70 ms、cinn 9.87 ms，**1.19x**（轮次
1.03–2.56 双峰，受 GPU 停在 1095/1410 MHz 影响），`max_abs_diff = 4.47e-8` ≤ 2e-3，**PASS**；与 MetaX 同模式输出差 ≤ 6.2e-4。

## 训练流程（dynamic vs CINN，叠加 loss 曲线）

```bash
MODE=dynamic ./train.sh
MODE=cinn    ./train.sh
python plot_loss.py --dynamic results/dynamic-train/train.log \
    --cinn results/cinn-train/train.log --out results/train --title "MobileNetV4_hybrid_large (224 crop)"
```

- 共用 `train_config.yaml`（PaddleX 生成的 PaddleClas 配置）+ 同一 `seed=42`，CINN 走 `use_cinn→backend="CINN"`。
- 默认 `EPOCHS=32`，Flowers 每个 epoch 有 16 个批次，共 512 步。PaddleClas 日志中的 `loss` 是本 epoch 截至当前批次、按样本数加权的平均值。`results/train/loss_curve.png` 叠加 Dyn 和 CINN 的日志值。
- MetaX 和 A100 的默认峰值学习率都是 0.13，从 0 预热 5 个 epoch 后按余弦衰减。精度诊断中的 0.001 是另一次对照。

训练加载官方预训练权重。诊断逐张量核对后，664 个状态张量与 checkpoint 完全相同，分类头由 1000 类改为 102 类。主报告中的 MetaX Dyn 和 CINN 有 322/512 个日志点超出 `0.001 + 0.01 × |Dyn Loss|`。按批次记录的 Loss、学习率对照及双平台输入核验见[训练精度定位](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/mobilenetv4_hybrid_large/results/training-alignment-2026-12-11/README.md)。

## 注意点

- **训练用 224 裁剪，不是 448**。在 384/448 分辨率下该模型的 conv 触发 MetaX `MCDNN_STATUS_NOT_SUPPORTED`
  （`cudnn_exhaustive_search` 也无效），改 224 裁剪后可正常训练。因此 `train_config.yaml` 的
  `RandCropImage/CropImage/TimmAutoAugment` 均改为 224。**推理仍用官方 448 图**，两者不冲突。
- 原始分类配置的 `TimmAutoAugment` 为 `rand-m9-inc1-mstd1.0`，高强度会触发 PIL `posterize` 的
  `bits must be between 1 and 8` 报错；已软化为 `rand-m1-mstd0.5-inc1`（只影响增广，不影响 loss 对比）。
- 不在 METAX_GPU_WHITELIST，`train.sh` 已设 `PADDLE_PDX_DISABLE_DEV_MODEL_WL=true`。
- `train.sh` 默认 `DETERMINISTIC=1`，导出 `FLAGS_cudnn_deterministic=true`。该开关作用于卷积算法选择。两次独立的 MetaX Dyn 运行在相同输入和初始权重下仍观察到数值差异。双平台的重复训练和逐批指纹见[训练精度定位](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/mobilenetv4_hybrid_large/results/training-alignment-2026-12-11/README.md)。
- `results/` 下的完整产物只留本地；`train.sh` / `run_model*.sh` 跑完自动把小型对齐结果（train.log、losses.npz、train.json、inference.json、≤2 MiB 的 outputs.npz、comparison.*）整理到本机的 `results/<platform>/`，需要保留时另行提交到 `results` 分支。platform 自动识别（CUDA 取 GPU 型号如 `a100`，`metax_gpu`→`metax-c500`），`CINN_PLATFORM` 可覆盖。

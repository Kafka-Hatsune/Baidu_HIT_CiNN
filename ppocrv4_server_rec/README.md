# PP-OCRv4_server_rec（PaddleX 官方文本识别模型）

- **来源**：PaddleX 3.7 官方模型 `PP-OCRv4_server_rec`，文本识别（CTC），输入 48×320。架构来自
  `paddlex/configs/modules/text_recognition/PP-OCRv4_server_rec.yaml`。
- **推理依赖**：`paddle.inference`（PIR / `enable_cinn()`），官方权重 `inference.json`+`inference.pdiparams`。
- **训练依赖**：PaddleOCR（经 PaddleX `--install`）。

单卡，训练配置关闭 AMP，MetaX 设备为 `metax_gpu:0`。旧 `train.sh` 未显式设置 TF32 override，不能据此认定归档训练关闭了 TF32。

## 环境依赖

```bash
source /data/env.sh
paddlex --install PaddleOCR --no_deps -y
pip install -c <(echo "numpy==1.26.4") shapely pyclipper scikit-image lmdb rapidfuzz albumentations albucore
```

## 推理流程（eager baseline vs CINN）

```bash
./run_model.sh        # dynamic
./run_model_cinn.sh   # cinn, 自动生成 results/comparison.json
```

- 输入 `x:[1,3,48,320]`；CINN 生效判定：`Compiling subgraph with CINN backend`。

实测（metax_gpu:0，CPU performance 调频，eager baseline）：dynamic 7.16 ms、cinn 4.50 ms，**1.59x**，
`max_abs_diff = 4.09e-4` ≤ 2e-3，**PASS**。

实测（A100 GPU，CPU performance 调频，eager baseline，2026-12-04）：dynamic 5.13 ms、cinn 4.68 ms，**1.10x**，
`max_abs_diff = 5.36e-7` ≤ 2e-3，**PASS**；与 MetaX 同模式输出差 ≤ 4.3e-4。

## 训练流程（dynamic vs CINN，叠加 loss 曲线）

```bash
MODE=dynamic ./train.sh    # PaddleX+PaddleOCR, ocr_rec_dataset_examples
MODE=cinn    ./train.sh     # FLAGS_use_cinn=1 + FLAGS_prim_all + Train.dy2st=True
python plot_loss.py --dynamic results/dynamic-train/stdout.log \
    --cinn results/cinn-train/stdout.log --out results/train --title "PP-OCRv4_server_rec"
```

- `EPOCHS=1`，4468 张图；多尺度 `[320,32] / [320,48] / [320,64]`、`fix_bs=false`，实际 batch 为 8 / 5 / 4，共 789 步，含末批补齐共处理 4471 个样本。
- 默认 `DETERMINISTIC=1` 每步打印一次，但 `log_smooth_window=20` 仍使 Loss 成为最近 20 步的**滑动中位数**。`plot_loss.py` 叠加的是已平滑的总 Loss（CTC + NRTR），不是原始逐步 CTC Loss。

**2026-12-09 排查：归档训练未完成精度对齐。** 四个任务均完成，但跨平台有 537 / 789 步的 batch 大小不同。按采样源码重建，MetaX 全部 789 个 batch 大小与 dataset shuffle seed=1024 一致，A100 全部与 seed=0 一致；旧 A100 环境未保存，不能从重建结果推断其具体启动命令。22.75% 是两端 CINN 最后 50 条已平滑总 Loss 的相对差，不能单独归因于 CINN。

同平台 batch 大小、学习率序列相同，但未保存输入张量、标签和初始权重指纹，不能证明全部输入相同。MetaX / A100 的 Dyn/CINN 日志 Loss 差异分别在第 125 / 128 步首次超过 1%；一个 epoch 的验证准确率分别为 53.39% / 61.48% 和 61.96% / 60.86%。正常退出和单模式可复现均不能代替精度验收。

复算归档证据：

```bash
python audit_training.py --output results/alignment-audit-2026-12-09.json
```

固定输入诊断使用 `probe_training.py` 保存真实 batch 和初始 state，然后用同一份 fixture 分别运行 Dyn/CINN。默认关闭 Dropout 和 TF32，保留 train-mode BatchNorm，记录原始 CTC/NRTR/总 Loss 以及首步输出、梯度；`--dropout keep` 用于单独检查随机层影响。此实验重复固定 batch，**不替代完整多尺度训练和验证集验收**。详见 [排查记录](training_alignment_2026-12-09.md)。

## 源码补丁（patch.sh）

`train.sh` 每次训练前执行 `patch.sh apply`：逐项检查 PaddleX 安装的仓库（`$PADDLEX/paddlex/repo_manager/repos`）是否已打补丁，
未打则按原文精确替换后再打上，已打则跳过；上游代码对不上时报错退出，需要手工处理。
`./patch.sh check` 只检查（未全部打上时返回 1），`./patch.sh revert` 还原成上游代码。

- `ocr_metax_device`（`PaddleOCR/tools/program.py`）：metax 设备串拼成了 `"metax:{id}"`，应为 `"metax_gpu:{id}"`，否则 `paddle.set_device` 报设备格式错误。CUDA 上不走这段代码。
- `ocr_dataset_seed`（`PaddleOCR/ppocr/data/simple_dataset.py`）：`SimpleDataSet` 构建时 `seed=None`（这个参数兼作 epoch 编号），随后 `random.seed(None)` 从系统熵重新播种，每次训练的样本顺序都不同。补丁让 `seed=None` 时改用 `CINN_TRAIN_SEED`。

种子补丁只在设置了 `CINN_TRAIN_SEED` 时生效。`train.sh` 默认 `DETERMINISTIC=1`，此时会导出 `CINN_TRAIN_SEED=${SEED:-1024}`、
`FLAGS_cudnn_deterministic=true`、`FLAGS_embedding_deterministic=1`，并传 `-o Train.log_interval=1` 逐步记 loss；
`DETERMINISTIC=0` 时不设种子，打过补丁的仓库行为与上游一致。

历史记录称补丁后 A100 的 dynamic 和 CINN 各自重复运行可得到相同的 789 个日志点；这只说明同模式重复性，不能证明 Dyn/CINN 或跨平台对齐。当前归档没有保存这些重复运行的完整输入指纹。

## 注意点

- CINN 用 `FLAGS_use_cinn=1 + dy2st=True`（PaddleOCR 的 `apply_to_static` 无 CINN backend 参数，走 FLAGS 路径），
  识别训练使用 CTC + NRTR MultiLoss；尚无证据将本次差异归因于检测模型的 BCE 问题。
- **PaddleOCR 的 MetaX 设备名 bug**：由 `patch.sh` 的 `ocr_metax_device` 修正（见上「源码补丁」）。
- 不在 METAX_GPU_WHITELIST，`train.sh` 已设 `PADDLE_PDX_DISABLE_DEV_MODEL_WL=true`。
- `results/` 下的完整产物只留本地；`train.sh` / `run_model*.sh` 跑完自动把小型对齐结果（train.log、losses.npz、train.json、inference.json、≤2 MiB 的 outputs.npz、comparison.*）归档到 `results/<platform>/` 入库。platform 自动识别（CUDA 取 GPU 型号如 `a100`，`metax_gpu`→`metax-c500`），`CINN_PLATFORM` 可覆盖。

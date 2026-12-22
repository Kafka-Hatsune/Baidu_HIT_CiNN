# PP-OCRv4_server_rec（PaddleX 官方文本识别模型）

> 历史记录见 [results 分支](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/ppocrv4_server_rec/results)。文中读取历史 `results/` 的命令请在该分支的模型目录执行。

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

**2026-12-10 修复后整轮复测**　C500 加载了含 grid sync 和 FP32 argmax 修复的 CINN 库及 MetaX 插件。保留 CINN BatchNorm 后，三次训练均跑完 789 步，三项原始 loss 全程有限。和 A100 的逐步精度对齐结果、C500 原版入口的两次重复及进程退出情况见[完整复测](training_alignment_retest_2026-12-10.md)。 标准 PaddleX 入口的两次 CINN 训练均正常导出模型。相同多尺度 FP32 输入上，C500 预热后动态图为 64.23 张/秒，CINN 为 71.57 张/秒，见[标准训练与吞吐](training_alignment_retest_2026-12-10.md#标准训练入口与单卡吞吐)。

**2026-12-09 续测：采样差异已修复，MetaX 动态 shape BatchNorm 异常已定位到 CINN 跨块归约；完整训练轨迹仍未通过对齐。** A100 当前源码的 `random.seed(seed or 0)` 忽略了 `CINN_TRAIN_SEED`，已扩展 `patch.sh` 并在 A100 应用修复。两端采用相同 PaddleOCR 源码及初始 state，独立生成的 789 个训练 batch、260 个验证 batch 的全部输入张量哈希完全一致。

在此条件下，MetaX 原 CINN 于第 4 步出现 NaN。逐层对比将问题缩小到 `backbone.stem[2].bn`，再以真实 `[5,128,24,160]` 输入独立复现：同一 BN 固定 shape 编译正常，动态 shape 编译出现约 27% 相对 L2 误差及 NaN；A100 同一 fixture 正常。`align_training.py --native-bn` 同时禁止 BN 前向、反向的 primitive 分解，其余部分继续使用 CINN。两端 BN 绕过版均已完成 789 步和 2077 张验证图，MetaX / A100 准确率为 61.8199% / 62.6384%，但按原始逐步 Loss 的诊断阈值 `atol=1e-3, rtol=1%` 仍未通过；不能仅凭验证准确率接近宣称全轨迹对齐。

BN 独立复核中，原生动态图、显式 PHI 静态图和固定 shape CINN 都正常；动态 CINN 仅前向也会出错。`GetSupportsCooperativeLaunchImpl(CustomDeviceArch)` 硬编码返回 true，而 MetaX 实际采用普通 kernel launch 且没有 grid sync。动态分桶选中跨块归约后便出现读写竞态：本例归约长度 16000 正常，16800 跨过 16384 阈值后错误。保持 `FLAGS_cinn_enable_grid_reduce=1`，仅在进程中将能力查询设为 false，三次独立复验的前向/输入梯度误差恢复至 `6.84e-8 / 7.52e-8`，且所有前向和梯度张量哈希与固定 shape CINN 一致。真实 6 个多尺度 batch 的 stem 和完整 backbone 均完成前后向、全部有限；backbone 最大前向/输入梯度相对 L2 为 `3.77e-6 / 1.46e-3`，仍保留梯度差异。[对应源码补丁](patches/cinn-custom-device-capability.patch)仅是暂时关闭未接通的软件路径，尚未构建安装或复验整轮训练，见[根因与保护开关对照](training_alignment_2026-12-09.md#63-根因customdevice-能力上报与-runtime-同步协议不匹配)。

**2026-12-10 修复前的隔离实验：已实测确认 C500 的原生 MACA 和 cu-bridge Driver API 均支持 cooperative launch。** 另外发现动态调度器按 256 线程的 block 估算驻留容量，却生成 1024 线程的 block：原始 BN 共 512 个 block，实际驻留上限仅 208，直接改协同启动会返回 720。捕获的真实 BN 前向 kernel 调整为 256 个 block × 512 线程，并配齐协同启动和 `grid.sync()` 后，5 次输出哈希一致，相对 L2 为 `7.28256e-8`；合法 grid 下缺少屏障仍有约 21% 误差。该结果证明硬件支持及三处软件适配问题；当前仅为隔离前向实验，尚未集成通用调度器、验证协同版反向或完成全轮训练。[源码、实验矩阵与修复范围](training_alignment_2026-12-09.md#66-c500-协同启动实测与调度容量错误2026-12-10)。

另发现 MetaX 原生动态图重复性差异：同一脚本和输入重复全轮训练，验证准确率为 57.5831% / 61.7236%；A100 的原始 Loss 和最终全部 state 张量则完全一致。`MCDNN_USE_DETERMINISTIC_ALGO=1` 消除了已测固定 batch 的首步梯度差异，但完整多尺度复验仍漂移。继续定位到 NRTR 的 `decoder.0.mlp.fc2`，并独立复现原生 FP32 Linear/MatMul 在完全相同输入下重复 10 次产生 10 份不同输出，最大差 `2.38e-7`。这个量级可能来自浮点归约顺序，现有证据不足以认定为实现错误或完整训练偏差主因；优先处理已确认的 BN 大幅数值错误。

完整复测、最小 BN 复现及逐项对照见 [排查记录](training_alignment_2026-12-09.md#5-a100-恢复后的完整续测)。大批次张量和权重留在远端，元数据、原始 Loss、验证结果及失败日志归档于两端 `results/<platform>/alignment-2026-12-09/`。本次采用严格 FP32 精度开关；张量回放包含读取、哈希和同步，不作为训练吞吐基准。

旧归档的四个任务虽均完成，但跨平台有 537 / 789 步的 batch 大小不同，MetaX / A100 的序列分别匹配 dataset seed=1024 / 0。22.75% 是旧 CINN 最后 50 条已平滑总 Loss 的跨平台相对差，不能单独归因于 CINN，也不能与本次原始单步 Loss 混用。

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

该补丁同时支持 A100 旧的 `seed or 0` 版本；不设置环境变量时保留该版本原来的 seed=0 行为，`revert` 精确恢复对应原文。两种版本的 apply/check、重复 apply、显式 seed=0、环境 seed=1024 和 revert 均已验证。

种子补丁只在设置了 `CINN_TRAIN_SEED` 时生效。`train.sh` 默认 `DETERMINISTIC=1`，此时会导出 `CINN_TRAIN_SEED=${SEED:-1024}`、
`FLAGS_cudnn_deterministic=true`、`FLAGS_embedding_deterministic=1`，并传 `-o Train.log_interval=1` 逐步记 loss；
`DETERMINISTIC=0` 时不设种子，打过补丁的仓库行为与上游一致。

历史记录称 A100 的 dynamic 和 CINN 各自可重复，但未保存当时的输入指纹。本轮在输入、权重、源码指纹齐全的条件下确认了 A100 动态图的 789 步原始 Loss 与最终 state 可重复；同模式可重复仍不能证明 Dyn/CINN 或跨平台对齐。普通 `train.sh` 尚未自动启用 BN 绕过，12 月 9 日的绕过实验使用 `align_training.py --native-bn`。

## 注意点

- CINN 用 `FLAGS_use_cinn=1 + dy2st=True`（PaddleOCR 的 `apply_to_static` 无 CINN backend 参数，走 FLAGS 路径），
  识别训练使用 CTC + NRTR MultiLoss；尚无证据将本次差异归因于检测模型的 BCE 问题。
- **PaddleOCR 的 MetaX 设备名 bug**：由 `patch.sh` 的 `ocr_metax_device` 修正（见上「源码补丁」）。
- 不在 METAX_GPU_WHITELIST，`train.sh` 已设 `PADDLE_PDX_DISABLE_DEV_MODEL_WL=true`。
- `results/` 下的完整产物只留本地；`train.sh` / `run_model*.sh` 跑完自动把小型对齐结果（train.log、losses.npz、train.json、inference.json、≤2 MiB 的 outputs.npz、comparison.*）整理到本机的 `results/<platform>/`，需要保留时另行提交到 `results` 分支。platform 自动识别（CUDA 取 GPU 型号如 `a100`，`metax_gpu`→`metax-c500`），`CINN_PLATFORM` 可覆盖。

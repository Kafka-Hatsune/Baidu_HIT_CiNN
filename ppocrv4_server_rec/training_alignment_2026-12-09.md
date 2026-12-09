# PP-OCRv4_server_rec 训练精度排查（2026-12-09）

跨平台旧训练记录没有使用相同的采样随机状态，不能用其中的 22.75% Loss 差异判定 CINN 计算错误。同平台旧记录确有训练轨迹和验证准确率差异；本次 MetaX 固定输入、固定初始权重的小实验中，关闭 TF32 相关开关显著缩小了前向、梯度及短程 Loss 差异。**尚未完成统一条件下的双平台完整 epoch 重测，训练精度状态仍为未对齐。**

## 1. 跨平台采样随机状态不一致：已复现

四条归档轨迹均有 789 步，配置为 4468 张训练图、一个 epoch，多尺度 `[320,32] / [320,48] / [320,64]`，`first_bs=8, fix_bs=false`。相应 batch 为 8 / 5 / 4，末批补齐后共处理 4471 个样本。

| 检查项 | MetaX Dyn / CINN | A100 Dyn / CINN |
| --- | --- | --- |
| 首批大小 | 8 / 8 | 4 / 4 |
| 首条总 Loss | 77.228577 / 77.222908 | 108.526772 / 108.539001 |
| 同平台 batch 大小序列 | 789 / 789 相同 | 789 / 789 相同 |
| 与 dataset shuffle seed=1024 的 batch 序列匹配数 | 789 / 789 | 252 / 789 |
| 与 dataset shuffle seed=0 的 batch 序列匹配数 | 252 / 789 | 789 / 789 |

跨平台有 **537 / 789 步**的 batch 大小不同。同平台序列相同只证明 batch 大小一致，不能证明增强后的图像、标签和初始权重一致。

源码中的 `SimpleDataSet` 会在数据顺序 shuffle 前重设 Python random；`MultiScaleSampler.__init__` 的 `random.shuffle(self.batch_list)` 接着消费这个随机状态，之后 `__iter__` 再用 epoch=0 排列 batch。因此数据集 shuffle seed 会影响整个 epoch 的多尺度 batch 顺序。

不仅做了独立算法重建，还在当前 MetaX 安装的 PaddleOCR 上实际调用 `build_dataloader(..., CPUPlace())`：保持全局模型 seed=1024，只将 `CINN_TRAIN_SEED` 改为 0 或 1024，就分别完整复现 A100 或 MetaX 的 789 个 batch 大小。该检查不执行图像增强或 GPU 计算。

这强烈指向两端数据集采样随机状态未统一；**旧 A100 的环境和入口源码指纹没有归档，尚不能确认 seed=0 来自环境变量、传参还是旧源码补丁。**

证据：[归档统计](results/alignment-audit-2026-12-09.json)、[真实 DataLoader 验证](results/metax-c500/alignment-diagnostic-2026-12-09/sampler-runtime.json)、[验证脚本](results/metax-c500/alignment-diagnostic-2026-12-09/check_sampler.py)、[采样器源码快照](results/metax-c500/alignment-diagnostic-2026-12-09/multi_scale_sampler-source.txt)。

## 2. 旧日志不能作为原始逐步 Loss 对齐记录

`Global.log_smooth_window=20`，`TrainingStats.get()` 通过 `np.median` 分别平滑总 Loss、CTCLoss 和 NRTRLoss。即使每步打印，记录的也不是原始单步损失；各分量的中位数之和也不必等于总 Loss 的中位数。

| 指标 | MetaX Dyn | MetaX CINN | A100 Dyn | A100 CINN |
| --- | ---: | ---: | ---: | ---: |
| 最后 50 条已平滑总 Loss 的均值 | 10.749348 | 11.866604 | 9.892554 | 9.667219 |
| 一个 epoch 后验证准确率 | 53.3943% | 61.4829% | 61.9644% | 60.8570% |

同平台 Dyn/CINN 日志 Loss 相对差首次超过 1% 的位置为 MetaX 第 125 步、A100 第 128 步；这只是**平滑后日志出现差异的位置**，不能定位到首次发生误差的算子。两端同平台日志学习率序列相同。最后 50 点均值的同平台相对差为 10.39% / 2.28%；跨平台 CINN 相对差为 22.75%。

原训练仅一个 epoch，而配置 `warmup_epoch=5`，仍处于学习率预热阶段。不能以这些短程曲线声称最终收敛相同。旧 README 中“CTC loss”“收敛相当”和每 10 步打印的说明已修正。

证据：[统计源码快照](results/metax-c500/alignment-diagnostic-2026-12-09/stats-source.txt)、[MetaX Dyn 日志](results/metax-c500/dynamic-train/train.log)、[MetaX CINN 日志](results/metax-c500/cinn-train/train.log)、[A100 Dyn 日志](results/a100/dynamic-train/train.log)、[A100 CINN 日志](results/a100/cinn-train/train.log)。所有四份原始日志的 SHA-256 均已与 `train.json` 校验一致。

## 3. MetaX 固定输入与初始权重诊断

使用当前 PaddleOCR 的原模型、CTC + NRTR MultiLoss 和 Adam 配置，保存一个真实训练 batch 以及加载预训练权重后的完整 state。每个进程加载同一份 fixture，校验文件哈希和加载后的全部 state tensor 哈希；重复该 batch 20 步，保留 train-mode BatchNorm，记录原始 Loss，保存首步前向输出与全部可用参数梯度。

所有对比均使用同一 seed、batch、初始 state 和学习率序列。关闭 TF32 的实验显式设置 `NVIDIA_TF32_OVERRIDE=0`、`MCDNN_TF32_OVERRIDE=0`、`FLAGS_cudnn_allow_tf32=false`、`FLAGS_cublas_allow_tf32=false`；默认精度实验移除这四项设置。旧 `train.sh` 没有显式设置这四项，旧任务也没有保存它们的实际值。

| 条件 | 20 步最大原始总 Loss 相对差 | 首步全参数梯度相对 L2 差 | 首步 CTC logits 最大绝对差 |
| --- | ---: | ---: | ---: |
| 关闭 Dropout，关闭 TF32 | 0.007154% | 1.83935e-5 | 2.13861e-4 |
| 保留 Dropout，关闭 TF32 | 0.009659% | 1.06081e-4 | 1.61648e-4 |
| 保留 Dropout，默认精度开关 | 0.116623% | 4.98081e-3 | 8.07686e-2 |

在保留 Dropout 的相同条件下，关闭 TF32 相关开关使最大 Loss 相对差约缩小 **12.1 倍**，首步梯度相对 L2 差约缩小 **47 倍**，CTC logits 最大绝对差约缩小 **500 倍**。这确认精度开关会显著影响当前环境的 Dyn/CINN 数值差异；本次短程实验没有发现 Dropout 掩码严重不一致的迹象。

**边界**：该实验只覆盖 MetaX 的一个固定 batch、20 步；不覆盖完整多尺度样本流、全部形状或 A100，不能证明旧记录全部误差都由 TF32 导致，也不能替代完整训练验收。旧运行缺少完整软件指纹，不能保证与本次环境完全一致。此次 A100 的已登录 IDE 可见，但自动控制通道报错，未完成新的固定输入复测。

证据：[关闭 TF32 的比较](results/metax-c500/alignment-diagnostic-2026-12-09/comparison.json)、[默认精度开关的比较](results/metax-c500/alignment-diagnostic-2026-12-09/default-tf32-comparison.json)、[环境与源码指纹](results/metax-c500/alignment-diagnostic-2026-12-09/source-evidence.json)。各任务的 `metadata.json`、`trace.json`、`completed.json` 和运行日志保存在同一诊断目录。

## 4. 复查入口及后续验收条件

在本模型目录复算旧记录：

```bash
python audit_training.py --output results/alignment-audit-2026-12-09.json
```

固定输入诊断示例（先 `source /data/env.sh`，使用独立的新输出目录）：

```bash
python probe_training.py \
  --ocr /data/PaddleX-release-3.7/paddlex/repo_manager/repos/PaddleOCR \
  --config results/dynamic-train/config.yml --device metax_gpu:0 \
  --fixture /tmp/rec-alignment-fixture --capture \
  --mode dynamic --dropout keep --tf32 off --steps 20 \
  --output /tmp/rec-alignment/dynamic-keep
python probe_training.py \
  --ocr /data/PaddleX-release-3.7/paddlex/repo_manager/repos/PaddleOCR \
  --config results/dynamic-train/config.yml --device metax_gpu:0 \
  --fixture /tmp/rec-alignment-fixture \
  --mode cinn --dropout keep --tf32 off --steps 20 \
  --output /tmp/rec-alignment/cinn-keep
python compare_probe.py --root /tmp/rec-alignment \
  --pair dynamic-keep cinn-keep --output /tmp/rec-alignment/comparison.json
```

本次完整 fixture 和首步张量保留在 MetaX `/data/Baidu_HIT_CiNN/ppocrv4_server_rec/results/alignment-diagnostic-2026-12-09/`；大文件不入库，小型元数据、日志、统计结果已归档。输入为 `[8,3,32,320]`，CTC logits 为 `[8,40,6625]`，不是推理概率。

完整对齐重测应先统一两端代码、数据、字典和初始权重，并明确全局 seed 与数据集 seed；逐批校验增强后输入和标签指纹，必要时直接回放同一批次文件。使用上述严格精度开关和 `log_smooth_window=1` 保存原始分量 Loss，先对齐首步前向和梯度，再跑完整多尺度 epoch 并比较验证指标。当前证据不足以把归档中的训练吞吐标为精度通过后的性能结果。

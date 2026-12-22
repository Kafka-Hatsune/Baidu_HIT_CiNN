# PP-OCRv4_server_rec 训练精度排查（2026-12-09）

**最新状态（2026-12-10）：C500 确实支持 Cooperative Launch，原生 MACA 和 cu-bridge Driver API 均已实测成功。BN 故障来自软件链路的三处缺口：普通 launch、缺少 grid sync、动态调度生成的 grid 超出协同驻留上限。** 原始 BN 为 512 个 block × 1024 线程，实际只能同时驻留 208 个 block；直接改用协同启动会返回 720。对捕获的真实 BN 前向 kernel 手动调整为 256 个 block × 512 线程，并配套协同启动和 grid sync 后，5 次结果哈希一致，相对 L2 为 **7.28256e-8**。详见[第 6.6 节](#66-c500-协同启动实测与调度容量错误2026-12-10)。此前能力返回 false 的补丁仅是暂时关闭未接通的软件路径，不能理解为硬件不支持。尚未集成框架、验证协同版反向或完成全轮训练复验；A100 采样差异已修复，完整 Loss 轨迹仍未通过对齐。Linear 的约 2.38e-7 重复输出差异可能来自浮点归约顺序，尚不足以认定为实现错误或训练偏差主因。第 1—4 节保留第一轮证据。

旧跨平台记录采样随机状态不同，22.75% 的 Loss 差异不能直接归因于 CINN。第一轮 MetaX 固定 batch、固定权重的 20 步诊断表明，关闭 TF32 相关开关显著缩小了数值误差；后续完整多尺度回放揭示了单个固定 batch 无法覆盖的 BN 问题。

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

证据：[归档统计](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/alignment-audit-2026-12-09.json)、[真实 DataLoader 验证](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/alignment-diagnostic-2026-12-09/sampler-runtime.json)、[验证脚本](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/alignment-diagnostic-2026-12-09/check_sampler.py)、[采样器源码快照](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/alignment-diagnostic-2026-12-09/multi_scale_sampler-source.txt)。

## 2. 旧日志不能作为原始逐步 Loss 对齐记录

`Global.log_smooth_window=20`，`TrainingStats.get()` 通过 `np.median` 分别平滑总 Loss、CTCLoss 和 NRTRLoss。即使每步打印，记录的也不是原始单步损失；各分量的中位数之和也不必等于总 Loss 的中位数。

| 指标 | MetaX Dyn | MetaX CINN | A100 Dyn | A100 CINN |
| --- | ---: | ---: | ---: | ---: |
| 最后 50 条已平滑总 Loss 的均值 | 10.749348 | 11.866604 | 9.892554 | 9.667219 |
| 一个 epoch 后验证准确率 | 53.3943% | 61.4829% | 61.9644% | 60.8570% |

同平台 Dyn/CINN 日志 Loss 相对差首次超过 1% 的位置为 MetaX 第 125 步、A100 第 128 步；这只是**平滑后日志出现差异的位置**，不能定位到首次发生误差的算子。两端同平台日志学习率序列相同。最后 50 点均值的同平台相对差为 10.39% / 2.28%；跨平台 CINN 相对差为 22.75%。

原训练仅一个 epoch，而配置 `warmup_epoch=5`，仍处于学习率预热阶段。不能以这些短程曲线声称最终收敛相同。旧 README 中“CTC loss”“收敛相当”和每 10 步打印的说明已修正。

证据：[统计源码快照](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/alignment-diagnostic-2026-12-09/stats-source.txt)、[MetaX Dyn 日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/dynamic-train/train.log)、[MetaX CINN 日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/cinn-train/train.log)、[A100 Dyn 日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/a100/dynamic-train/train.log)、[A100 CINN 日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/a100/cinn-train/train.log)。所有四份原始日志的 SHA-256 均已与 `train.json` 校验一致。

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

证据：[关闭 TF32 的比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/alignment-diagnostic-2026-12-09/comparison.json)、[默认精度开关的比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/alignment-diagnostic-2026-12-09/default-tf32-comparison.json)、[环境与源码指纹](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/alignment-diagnostic-2026-12-09/source-evidence.json)。各任务的 `metadata.json`、`trace.json`、`completed.json` 和运行日志保存在同一诊断目录。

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

## 5. A100 恢复后的完整续测

本次直接检查了 A100 安装的 `simple_dataset.py`：四处采样调用使用 `random.seed(seed or 0)` / `random.seed(self.seed or 0)`，没有读取 `CINN_TRAIN_SEED`。这确认了当前源码的 seed=0 来源，并与旧轨迹重建一致；仍不把当前文件指纹当作历史任务启动时的完整环境证明。`patch.sh` 已支持该变体并在 A100 应用，保留无环境变量时的原行为，支持精确回退。

证据：[修复差异](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/a100/alignment-2026-12-09/seed-fix.diff)、[修复前后指纹](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/a100/alignment-2026-12-09/seed-fix.json)、[apply/check 日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/a100/alignment-2026-12-09/seed-patch.log)、[两种源文件变体的可逆性检查](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/a100/alignment-2026-12-09/patch-check.json)。

`align_training.py capture` 在两端 CPU 上独立生成完整数据流，然后 `run` 在设备上逐批核对并回放。使用同一份 PaddleOCR 源码、字典、配置和初始 state；保留原始多尺度、CTC + NRTR、Adam、学习率计划和 Dropout。关闭 AMP 及四项 TF32 开关，记录未经平滑的 Loss。每轮单独重建模型、优化器并加载 fixture；不复用已经训练的参数。

| 核验项 | 结果 |
| --- | --- |
| 训练集 | 4468 张图，789 批，补齐后消费 4471 个样本；全部张量相同 |
| 验证集 | 2077 张图，260 批；全部张量相同 |
| 训练 tensor stream SHA-256 | `6ffc4b6b99cf9f73490b5ec81208a69601e865d7c9794333748acd476a341d5d` |
| 验证 tensor stream SHA-256 | `3e0de724940aaced698c0dd17039370574eb56a4784d5ecdeb7383e7a2927d53` |
| 字典 `dict.txt` SHA-256 | `28b2362ad4ab2dc38769aa72feb535e3a9ddb3fd2a7585a05920e6393b1dc7f7` |
| 加载后 initial state tensor SHA-256 | `9a10d884f06b464942334691931c29ade7e4cc363e66e429534730457cc7b83b` |
| PaddleOCR 源码树 SHA-256 | `b3879c1af8db98fe1103671d76e30db62f608fdd0f119e1c85720928322c8037` |
| MetaX Paddle | `3.5.0.dev20261127+a5742fbc676`；运行时 commit 字段见 metadata |
| A100 Paddle | `3.5.0.dev20261116+10a99906f58` |

两端框架构建版本不同，不能称为完全相同的软件环境。[MetaX 批次清单](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/alignment-2026-12-09/batch-manifest.json)、[A100 批次清单](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/a100/alignment-2026-12-09/batch-manifest.json)记录了每个 batch 的形状、dtype 和图像/标签 tensor 哈希；各完成任务还记录实际消费的训练与验证 stream 哈希。

A100 四个固定 batch 20 步任务也已完成。关闭 TF32 后，保留 Dropout 的 A100 Dyn/CINN 最大原始总 Loss 相对差为 **0.004186%**，首步全参数梯度相对 L2 差为 **3.12270e-5**；MetaX Dyn 对 A100 Dyn 的对应值为 **0.014535% / 1.14133e-4**。这些短程结果没有覆盖多尺度切换，不能代替以下完整测试。证据：[固定 batch 比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/a100/alignment-2026-12-09/probe-comparison.json)。

## 6. MetaX 动态 shape BatchNorm 问题、归约定位与绕过验证

统一输入的原 CINN 任务在第 1 步与动态图接近；第 2 步切到 `[5,3,48,320]` 时，总 Loss 从参考的 **27.683779** 偏至 **30.836115**，第 4 步产生 NaN。第 1 步学习率为 0，第二步前参数没有发生优化器更新，因此这不是长程优化误差的解释范围。

定位过程依次剥离了识别头、Loss、优化器和网络 stage：

- 不执行任何优化器更新的 HGNet backbone 仍复现：第二批输出相对 L2 差约 **0.547**，第三批含 NaN。
- 暴露 stem 与四个 stage 的中间结果后，第二批 stem 已有约 **0.233** 相对 L2 差。
- stem 逐算子比较显示，第三个卷积输出仍接近参考（相对 L2 约 **1.81e-7**），其后的 `backbone.stem[2].bn` 首先产生 NaN。
- 真实 BN 输入为 `[5,128,24,160]`，所有元素有限；该输入与 BN 权重被单独保存，直接以 float64 的均值、中心化方差公式作参考。

| 单独 BN 测试 | 输出相对 L2 差（对 float64 参考） | 3 次前后向 |
| --- | ---: | --- |
| MetaX Dyn | 9.09346e-8 | 全部有限 |
| MetaX CINN，固定 InputSpec | 6.83682e-8 | 全部有限 |
| MetaX CINN，动态 InputSpec | 第 1 次 0.275876；第 2 次 0.270696 | 第 3 次输出 1,855,488 个非有限元素，梯度非有限 |
| A100 Dyn，同一 fixture | 1.10357e-7 | 全部有限 |
| A100 CINN，动态 InputSpec，同一 fixture | 7.41179e-8 | 全部有限 |

第一轮将异常缩小到 **MetaX 的动态 shape BN primitive/CINN 路径**。本轮进一步检查前向、反向及实际生成的 kernel，结果见下文；目前验证的是绕过方案，尚未修复底层编译器。

证据：[backbone 比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/alignment-2026-12-09/shape-backbone.json)、[stem 逐算子比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/alignment-2026-12-09/shape-stem-stages.json)、[MetaX 动态 shape BN](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/alignment-2026-12-09/bn-cinn-dynamic-shape.json)、[固定 shape 对照](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/alignment-2026-12-09/bn-cinn-native.json)、[A100 同 fixture 对照](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/a100/alignment-2026-12-09/bn-cinn-dynamic-shape.json)。

`align_training.py --native-bn` 提供针对性绕过：

```python
# 必须在 import paddle 前设置；实际入口会合并已有的 forward blacklist。
os.environ["FLAGS_prim_forward_blacklist"] = "pd_op.batch_norm;pd_op.batch_norm_"
import paddle
paddle.base.core._set_prim_backward_blacklist(
    "batch_norm", "batch_norm_", "batch_norm_grad"
)
```

**前向和反向需要同时处理。** 只禁止前向分解后，stem 前向可以相同，但输入梯度仍有巨大偏差；同时禁止两者后，6 个真实多尺度 batch 的 stem 中间输出及输入梯度全部与 native 参考逐元素相同。[完整前后向对照](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/alignment-2026-12-09/shape-stem-native-bn-fwd-bwd.json)。CINN 保持启用，Dropout、训练中的 BN 统计更新、网络参数、优化器及学习率计划保持原配置。

逐步重新设 seed、关闭 Dropout、动态 height InputSpec、关闭 inplace 优化均未解决原异常。额外叠加 `FLAGS_deny_cinn_ops=batch_norm;batch_norm_` 的定位试验触发了自定义设备插件编译阶段 SIGSEGV，未采用该设置；对应失败日志也保留在归档中。

### 6.1 独立复核：前向已经出错，PHI 对照正常

新增 [confirm_batchnorm.py](confirm_batchnorm.py)，继续使用同一个真实 `[5,128,24,160]` fixture，epsilon 为 `1e-5`。每个条件独立启动进程；在反向之前读取输出，再使用固定外部上游梯度验证输入及参数梯度，参考计算全部使用 NumPy FP64。每个进程重复三次，不执行优化器、不包含随机层，也不改变实际输入形状。固定/动态 CINN 对照仅改变 InputSpec。所有测试的输入均未被前向修改，已测输出在反向前后哈希相同。

| MetaX 条件 | 前向相对 L2 误差 | 输入梯度相对 L2 误差 | 三次结果 |
| --- | ---: | ---: | --- |
| 原生动态图 | 9.09346e-8 | 7.02788e-8 | 正常 |
| PHI 静态图，显式 `backend=None` | 9.09346e-8 | 7.02788e-8 | 正常 |
| PHI 静态图 + primitive 开关 | 9.09346e-8 | 7.51808e-8 | 正常；不据此声称 BN 前向已完全分解 |
| PHI 静态图，手写中心化均值/方差 | 6.89497e-8 | 7.02610e-8 | 正常 |
| CINN 固定 InputSpec | 6.83682e-8 | 7.51650e-8 | 正常 |
| CINN 动态 InputSpec | 首次 **0.273497** | 首次 **0.170005** | 第二、三次前向含非有限值 |
| CINN 动态 InputSpec，仅前向 | **0.272511 / 13.949152 / 0.057387** | 不计算 | 三次均明显错误 |
| CINN 动态 InputSpec，禁用 grid reduce | **6.83682e-8** | **7.51650e-8** | 三个独立进程、共九次全部正常 |

独立重复原始最小脚本三次，也都得到首次约 **0.273–0.275** 的相对 L2 误差及第三次 NaN。新脚本仅动态 batch、仅动态 height 都可复现；换为均匀分布 `[-1,1]` 的普通随机输入、gamma=1、beta=0，首次前向误差仍有 **0.005404**。真实输入数值范围约 `[-15.03,13.16]`，不能用一般 FP32 的微小舍入差异解释这里的量级。

实验中发现当前安装的 `paddle.jit.to_static` 默认参数是 `backend="CINN"`，只设置 `FLAGS_use_cinn=0` 不足以隔离 PHI。初始归档中的 `pir-dynamic`、`prim-dynamic` 实际进入了 CINN，**已排除为 PHI 对照**；修正脚本显式传 `backend=None` 后，`pir-explicit`、`prim-explicit`、`pir-centered` 均正常，且日志中不再出现 CINN 编译 pass。初版脚本和失效对照保留，避免误读历史文件名。证据：[汇总审计](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/bn-confirmation-2026-12-09/audit.json)、[动态 CINN](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/bn-confirmation-2026-12-09/cinn-explicit/result.json)、[仅前向](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/bn-confirmation-2026-12-09/cinn-explicit-forward-only/result.json)、[JIT 默认 backend 源码](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/bn-confirmation-2026-12-09/jit-default-backend.txt)。

### 6.2 生成 kernel 的跨块同步缺失及开关对照

捕获实际由 mxcc 编译的临时 `.cu`，未修改框架代码。该输入每个通道的归约长度为 `N*H*W=19200`，命中生成代码的 `>=16385` 分支；每个通道使用 **4 个 block** 分担归约。各 block 将部分和、Welford 方差统计写入全局临时数组，随后直接调用 `cinn_grid_reduce_sum_*` 读取所有 block 的部分结果。

这段 kernel **没有块间同步或 semaphore 调用**；`cinn_grid_reduce_sum_*` 的 runtime 实现仅循环读取 `mem[y * spatial_size + spatial_index]`，也不等待其他块完成。runtime 虽定义了 `cinn_grid_reduce_update_semaphore`，生成 kernel 并未调用。因此存在读取其他块尚未完成写入的数据、多个块覆盖同一最终统计量的竞态。证据：[实际命中的 kernel](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/bn-confirmation-2026-12-09/dynamic-selected-kernel.txt)、[grid reduce runtime](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/bn-confirmation-2026-12-09/grid-reduce-runtime.txt)、[完整前向生成代码](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/bn-confirmation-2026-12-09/cinn-code-generated/cinn_metax_2492339_0.cu)。

保持动态 InputSpec 和相同 BN 计算，只在启动前设置 `FLAGS_cinn_enable_grid_reduce=0`，三个独立进程的全部三次前向、输入梯度、weight 梯度、bias 梯度都恢复正常，**全部张量哈希与固定 shape CINN 对照一致**。禁用后的实际生成 kernel 不再含跨块归约调用。手写中心化 BN 也从原先约 55% 的首次输出误差恢复为 `6.98458e-8`。这组开关对照与生成代码共同将故障定位到 **MetaX CINN 动态跨块归约路径**，而非 BN 公式本身。证据：[进程 1](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/bn-confirmation-2026-12-09/cinn-no-grid-1/result.json)、[进程 2](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/bn-confirmation-2026-12-09/cinn-no-grid-2/result.json)、[进程 3](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/bn-confirmation-2026-12-09/cinn-no-grid-3/result.json)、[手写公式对照](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/bn-confirmation-2026-12-09/cinn-centered-no-grid/result.json)。

这个开关是全局调度绕过，可能影响其他算子的性能，**本轮只验证了 BN 最小复现，未用它重跑完整训练**；不能据此将完整精度对齐标为通过，也不能把全局关闭 grid reduce 当作底层同步逻辑的修复。后续修复应保证跨块部分结果就绪后再消费，例如拆分 kernel 或实现正确的同步与消费调度；仅加入块内 `__syncthreads()` 不足以处理该依赖。原有 `--native-bn` 的整轮验证仍有效。

本次实际执行 Paddle 为 `3.5.0.dev20261127+a5742fbc676`，安装包报告 commit `e104051d09bb378120fd2416a02bb4b03b0d10b7`。远端源码 checkout 与 wheel 的 commit 不同，因此代码证据以**实际捕获的编译输入**为准；本地源码定位和指纹另存于 [source-metadata.json](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/bn-confirmation-2026-12-09/source-metadata.json)，未将 checkout 状态冒充 wheel 的完整构建来源。

### 6.3 根因：CustomDevice 能力上报与 runtime 同步协议不匹配

BN 的 primitive 分解使用均值、方差、`rsqrt(var + epsilon)` 及 affine 计算，见 [batch_norm_decomp 源码](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/bn-root-cause-2026-12-09/batch_norm_decomp.h.excerpt.txt)。错误发生在这些归约被 CINN 调度、降级到 CustomDevice 的过程中，定位链如下：

| 环节 | 具体位置 | 已确认的行为 |
| --- | --- | --- |
| 设备能力 | `paddle/cinn/common/target.cc:564` | `GetSupportsCooperativeLaunchImpl(CustomDeviceArch)` **无条件返回 true** |
| 调度入口 | `hlir/framework/pir/op_lowering_impl.cc:151` | 只有能力为 false 才禁止 grid reduce；true 放行了尚未接通同步协议的 MetaX 软件路径 |
| 动态 shape 分桶 | `ir/group_schedule/config/group_tile_config.cc:1010` | 当前通道数和设备配置下，归约长度大于 `4 * 4 * 1024 = 16384` 时选用 4 个 block |
| host launch 生成 | `backends/codegen_device_util.cc:282–294` | NVIDIA 按需求选择 cooperative launch；CustomDevice 总是走普通 custom-device launch，未区分同步需求 |
| MetaX host/runtime | `cinn/runtime/cinn_runtime.cc:70`、`cinn/compiler/compiler.cc:783` | 前者调用普通 `cuLaunchKernel`；后者的 `CINN_GRID_REDUCE_IMPL` 直接读取部分结果，没有全局同步 |

相应源码片段：[能力上报](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/bn-root-cause-2026-12-09/target.cc.excerpt.txt)、[调度保护](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/bn-root-cause-2026-12-09/op_lowering_impl.cc.excerpt.txt)、[分桶阈值](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/bn-root-cause-2026-12-09/group_tile_config.cc.excerpt.txt)、[host launch 分支](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/bn-root-cause-2026-12-09/codegen_device_util.cc.excerpt.txt)、[MetaX launch](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/bn-root-cause-2026-12-09/cinn_runtime.cc.excerpt.txt)、[MetaX 归约 runtime](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/bn-root-cause-2026-12-09/compiler.cc.excerpt.txt)。

CINN 在提交 `2cd86ea55f` 中已将跨块归约从 semaphore 机制迁移到 **cooperative groups**，删除旧 semaphore 插入逻辑，并在 CUDA 的归约 runtime 中加入 `cooperative_groups::this_grid().sync()`，host 端配套使用 `cuLaunchCooperativeKernel`。因此当前生成代码不调用旧 semaphore helper 符合新的 lowering 设计；MetaX 适配没有补齐这套同步机制，却在能力查询中放行了它。`853a4666f44` 将 CustomDevice 的能力从 false 改为 true。证据：[同步机制变更](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/bn-root-cause-2026-12-09/2cd86ea55f.diff)、[能力变更](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/bn-root-cause-2026-12-09/853a4666f44.diff)、[CUDA grid sync](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/bn-root-cause-2026-12-09/cuda-runtime.cuh.excerpt.txt)、[CUDA cooperative launch](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/bn-root-cause-2026-12-09/cuda_util.cc.excerpt.txt)。本结论针对当前软件适配链路；后续第 6.6 节已实测确认 C500 硬件和驱动支持 cooperative launch。

进一步消除了前述源码/wheel 版本边界：涉及的 10 个 Paddle 文件与安装包报告的 commit **逐字节一致**；已安装 `libcinnapi.so` 的反汇编也确认 CustomDevice 能力函数返回常量 1。MetaX runtime 源字符串与实际捕获的 `.cu` 前缀完全一致。[来源审计](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/bn-root-cause-2026-12-09/source-audit.json)、[已安装二进制反汇编](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/bn-root-cause-2026-12-09/installed-capability-disassembly.txt)。

### 6.4 能力查询和形状阈值的因果对照

新增进程级 [能力查询探针](probe_cinn_capability.cc)，通过 `LD_PRELOAD` 将 `Target::get_supports_cooperative_launch()` 的返回值设为 false；仅用于独立 MetaX 测试进程，未替换系统库。所有组都显式保持 **`FLAGS_cinn_enable_grid_reduce=1`**，不加入 BN primitive blacklist，且日志验证探针实际被调用。对应临时源码补丁只修改 `CustomDeviceArch` 的实现，不改变 NVIDIA 等其他 target。本节的“能力修正”指阻止未完成的软件适配路径被选中，不表示 C500 硬件能力为 false。

| 条件 | 实际输入 / 每通道归约长度 | 首次前向相对 L2 | 后续两次 |
| --- | --- | ---: | --- |
| 原始能力 true | `[5,128,24,160]` / 19200 | 0.274248 | NaN |
| 能力 false，三个独立进程 | 同一 fixture / 19200 | **6.83682e-8** | 全部正常 |
| 原始能力 true，阈值以下 | `[5,128,20,160]` / 16000 | **7.13297e-8** | 全部正常 |
| 原始能力 true，阈值以上 | `[5,128,21,160]` / 16800 | **0.280430** | NaN |
| 能力 false，阈值以上 | 同一 16800 fixture | **6.98256e-8** | 全部正常 |

三个原始 fixture 的能力修正进程中，九次前向与输入/weight/bias 梯度均和固定 shape CINN 对照**逐元素一致**。生成 kernel 中不再出现跨块归约调用。手写中心化 BN 同样恢复，前向/输入梯度误差为 `6.98458e-8 / 7.02405e-8`。这组实验验证了具体能力保护条件，并解释了动态 shape 分桶为什么会触发错误。[结果审计](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/bn-root-cause-2026-12-09/audit.json)、[运行脚本及每组参数](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/bn-root-cause-2026-12-09/run-root-cause.py)。

真实 OCR stem 的 6 个 batch（包含高 32/48/64、batch 8/5/4）在能力修正、保留 BN primitive 分解的情况下完成前后向，全部有限；9 个中间输出的最大相对 L2 为 **4.07859e-7**，输入梯度最大为 **9.16203e-7**。[stem 结果](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/bn-root-cause-2026-12-09/stem-capability-false-serial.json)。

完整 backbone 的相同 6 个 batch 也已完成：stem、4 个 stage、池化输出和输入梯度全部有限。所有前向中间结果最大相对 L2 为 **3.77271e-6**，最终池化输出最大为 **2.78663e-6**，输入梯度最大为 **1.46180e-3（0.14618%）**。相较修正前的约 0.547 前向误差和 NaN，异常已消除；仍保留上述梯度差异，未将本实验标为全模型逐元素一致或整轮训练通过。[backbone 结果](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/bn-root-cause-2026-12-09/backbone-capability-false-serial.json)。本轮没有优化器更新，沿用 `MCDNN_USE_DETERMINISTIC_ALGO=1` 隔离已知的部分原生卷积非确定性。

首次扩大到 stem 时，默认并行编译在 `cdrtc::Compiler::operator()` 内发生 SIGSEGV，尚未进入本次 CINN kernel 的厂商编译或运行。安装包对应的 `CinnCustomDevicePlugin::GetInstance` 缺少 map 并发保护，当前源码 HEAD 已增加加锁；崩溃位置与这个首次初始化竞态相符，但本轮未单独完成崩溃根因验证。后续设置 `FLAGS_cinn_compile_thread_num=1` 和 `FLAGS_cinn_parallel_compile_thread=1` 隔离编译并发，再进行数值复验。原始崩溃及串行运行日志均保留，不把编译期崩溃计为 BN 数值失败。[原始失败](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/bn-root-cause-2026-12-09/stem-capability-false.log)、[串行命令](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/bn-root-cause-2026-12-09/run-shape-control-serial.sh)。

### 6.5 修复范围与复现

临时保护方案已整理为 [cinn-custom-device-capability.patch](patches/cinn-custom-device-capability.patch)，通过远端源码的 `git apply --check`：在当前 custom-device ABI 尚未接通 cooperative launch 和 grid sync 时，能力返回 false，使 CINN 使用已有的块内归约路径。BN 仍可走 primitive/CINN，全局 `FLAGS_cinn_enable_grid_reduce` 可以保持开启；这并非对 C500 硬件能力的真实查询。完整修复需要接通 host dispatch、驱动协同启动和 device grid sync，并校验调度 grid 的实际驻留容量；第 6.6 节已验证保留跨块归约的修复方向。单独补 `__syncthreads()` 或只在 runtime 加 grid barrier 都不构成完整修复。

**当前验证方式是进程级能力探针，源码补丁尚未重新构建、安装；完整训练尚未复验，也未评估性能。** 因此此处完成的是根因定位、源码修复方案及针对性验证。

```bash
# MetaX：source /data/env.sh 后，位于 ppocrv4_server_rec 目录。
c++ -shared -fPIC -O2 probe_cinn_capability.cc -o /tmp/bn-capability-probe.so
BN_FIXTURE=results/alignment-2026-12-09/bn-fixture.npz
LD_PRELOAD=/tmp/bn-capability-probe.so FLAGS_cinn_enable_grid_reduce=1 \
  python confirm_batchnorm.py --fixture "$BN_FIXTURE" --backend cinn \
  --output /tmp/bn-capability-check
# 本地仓库归档检查（位于 ppocrv4_server_rec 目录）：
python audit_bn_root_cause.py --results results/metax-c500/bn-root-cause-2026-12-09
```

### 6.6 C500 协同启动实测与调度容量错误（2026-12-10）

**C500 支持 Cooperative Launch。** 当前设备通过 MACA 返回 `mcDeviceAttributeCooperativeLaunch=1`、`mcDeviceProp_t.cooperativeLaunch=1`，cu-bridge Driver API 也返回 `CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH=1`。设备为 104 个 SM、每 SM 最多 2048 线程、每 block 最多 1024 线程、warp size 64。这里既检查了属性，也执行了原生协同 kernel 和真实 BN kernel；不是仅凭 API 符号存在推断支持。[原生实测](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/cooperative-launch-2026-12-10/probe.jsonl)、[Driver API 与 BN 实测](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/cooperative-launch-2026-12-10/replay-linked/result.json)。官方[曦云系列通用计算 GPU 运行时 API 编程指南](https://developer.metax-tech.com/api/client/document/preview/378/C500_RuntimeAPIProgrammingGuide_CN.html)也给出了 `mcLaunchCooperativeKernel` 使用示例。

#### 原生 API：协同启动不会自动插入全局屏障

[最小探针](probe_cooperative_launch.cu)使用 8 个 block × 128 线程，每块先写自己的部分和，再读全部部分和；人为延迟最后一个 block，让缺失同步稳定暴露。各成功条件重复 5 次：

| 启动方式 | 显式 `grid.sync()` | `this_grid().is_valid()` | 结果 |
| --- | --- | --- | --- |
| 普通 | 无 | 8 块均为 false | 每次 7 / 8 个和错误 |
| 协同 | 无 | 8 块均为 true | 每次 7 / 8 个和错误 |
| 协同 | 有 | 8 块均为 true | **5 次全部正确** |

因此只替换 host launch API 不能修复缺少屏障的 BN。反过来，普通启动下的 grid group 无效，也不能只加入 `grid.sync()`。已安装 [MACA grid group 实现](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/cooperative-launch-2026-12-10/sdk-grid-sync.excerpt.txt)依赖协同启动提供的隐式 barrier 指针。

#### 动态调度：按 256 线程估算驻留，却生成 1024 线程的 block

`group_tile_config.cc:983–994` 的 CustomDevice 分支用 `small_warp_num=max_warp_cnt/4` 估算每 SM 可驻留 block 数；但 `1022–1030` 的大归约分桶使用 `max_warp_num` 和 `max_threads`。对本次 C500 和 128 通道 BN，展开为：

```text
small_warp_num = (1024 / 64) / 4 = 4
est_thr_per_block = 4 * 64 = 256
estimated_blocks_per_sm = 2048 / 256 = 8
rd_block_num = FloorPow2(104 * 8 / 128) = 4
rd_threshold = 4 * 4 * 1024 = 16384

N*H*W = 19200 > 16384 → 选中大归约分桶
实际生成：grid=(128,4,1)，block=(1024,1,1)，总共 512 个 block
实际 occupancy：2 blocks/SM * 104 SM = 208 blocks
512 > 208 → CooperativeLaunchTooLarge（720）
```

原始 BN kernel 的 208 上限由 **`cuOccupancyMaxActiveBlocksPerMultiprocessor` 对实际已编译函数查询**得到，该 kernel 报告 33 registers、动态共享内存 512 bytes；不是单凭线程数估计。原生最小探针以相同 launch shape 也返回 720。SDK 明确规定 cooperative grid 不能超过“实际 kernel occupancy × SM 数”。[调度源码](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/cooperative-launch-2026-12-10/scheduler.excerpt.txt)、[SDK 限制](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/cooperative-launch-2026-12-10/sdk-cooperative-launch.excerpt.txt)。调度文件与安装包报告 commit 的内容逐字节一致，见[源码指纹](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/cooperative-launch-2026-12-10/source-evidence.json)。这解释了为什么补齐 launch 和 sync 后仍会失败。

另外，mxcc 明确警告 `__launch_bounds__(1024,2)` 的最小 block 数参数会被忽略，见[构建日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/cooperative-launch-2026-12-10/build.log)。它不能代替真实 occupancy 查询；这是额外的适配约束，不将其单独认定为本例容量错误的原因。

#### 捕获的真实 BN：三个条件同时满足后恢复

[回放脚本](replay_bn_cooperative.py)通过 [cu-bridge Driver API 适配器](probe_cooperative_driver.cc)直接运行此前捕获的 BN 前向 kernel。输入仍为真实 `[5,128,24,160]` fixture，源文件与前一轮捕获逐字节一致。四个源码变体仅控制是否加入 grid sync、是否手动调整当前分支的划分：由每通道 4 块 × 1024 线程改为 2 块 × 512 线程，并同步修改归约和输出循环步长。调整后实际 occupancy 为 4 blocks/SM，总容量 416；256 个 block 在限制内，报告 37 registers、动态共享内存仍为 512 bytes。

每次都恢复同一输入、参数及 running stats，并将临时缓冲区清零，与 FP64 BN 前向公式比较。清零只是统一初始条件，不是同步修复；因此本次原始版本表现为有限的大误差，不要求重现原 Paddle 分配器状态下后续的 NaN。

| 划分 / 启动 / 屏障 | 总 block 数 / 驻留上限 | 5 次前向相对 L2 或启动结果 |
| --- | ---: | --- |
| 原始 / 普通 / 无 | 512 / 208 | 0.27205–0.27692 |
| 原始 / 协同 / 无 | 512 / 208 | 720，未执行 |
| 原始 / 协同 / 有 | 512 / 208 | 720，未执行 |
| 调整划分 / 普通 / 无 | 256 / 416 | 0.20967–0.21490 |
| 调整划分 / 协同 / 无 | 256 / 416 | 0.20745–0.21222 |
| **调整划分 / 协同 / 有** | **256 / 416** | **5 次均为 7.28256e-8** |

最后一组全部有限，最大绝对误差 `4.59600e-6`，5 次输出 SHA-256 均为 `71563a4693356d43adae0bd3c15f9629355c9d434e62a2218da3145fcdcca3e5`。[原始结果](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/cooperative-launch-2026-12-10/replay-linked/result.json)、[结果审计](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/cooperative-launch-2026-12-10/audit.json)。这组实验保留了跨块归约，直接证明 C500 能正确执行这一 BN 前向；之前将能力返回 false 只是在绕开尚未接通的路径。

#### 框架修复应覆盖的范围

1. **Host dispatch**：将 CINN 的协同启动需求通过 CustomDevice ABI 传给 MetaX，对需要全局同步的 kernel 调用 `cuLaunchCooperativeKernel`。不能仅用 `grid.y > 1` 猜测，也不宜把所有普通 kernel 都改为协同启动。
2. **Device runtime**：在对应 grid reduce 实现中补齐与上游匹配的 `cooperative_groups::this_grid().sync()`，保证所有参与线程到达屏障。
3. **调度与容量检查**：用实际选择的 block 大小估算配置，编译后依据实际 registers/shared memory 的 occupancy 校验总 grid；超限时重新划分或退回不需要全局同步的归约方案。
4. **能力查询**：区分设备能力与软件链路是否就绪。C500 的硬件查询应为 true；实现未接通前可以保留临时保护，不能把返回 false 当成最终硬件适配。

**本轮完成的是隔离环境中真实前向 kernel 的因果验证。** 手动划分不等于通用调度器补丁；未替换 Paddle 库，未验证协同版 BN 反向、running stats 更新、全模型训练或性能。上一节能力保护路径的前后向通过，也不能替代协同路径的反向验证。首次回放的 harness 仅链接 `libsymbol_cu` 时因缺少 `libruntime_cu` 符号而未进入 GPU 执行；补齐依赖后得到表中结果，失败日志仍保留，不计作数值对照。

复现（MetaX，先 `source /data/env.sh`，位于模型目录；`COOP_RUN` 选择新路径）：

```bash
COOP_RUN=/tmp/ppocr-cooperative-check
mkdir "$COOP_RUN"
/opt/maca/mxgpu_llvm/bin/mxcc -x maca -O2 probe_cooperative_launch.cu \
  -o "$COOP_RUN/probe" >"$COOP_RUN/build.log" 2>&1
"$COOP_RUN/probe" >"$COOP_RUN/probe.jsonl" 2>"$COOP_RUN/probe.stderr.log"
python replay_bn_cooperative.py \
  --source results/bn-confirmation-2026-12-09/cinn-code-generated/cinn_metax_2492339_0.cu \
  --fixture results/alignment-2026-12-09/bn-fixture.npz \
  --output "$COOP_RUN/replay-linked"
# 本地归档的审计，不需要 Paddle/GPU：
python audit_cooperative_launch.py \
  --results results/metax-c500/cooperative-launch-2026-12-10
```

## 7. MetaX 动态图自身的重复性问题

在相同入口版本、输入流、初始权重和精度开关下，另起两个独立进程重复完整动态图训练：

| 条件 | 两次验证准确率 | 最终全部 state 张量哈希 | 原始总 Loss |
| --- | --- | --- | --- |
| A100 Dyn | 59.7496% / 59.7496% | 完全一致 | 789 / 789 逐元素一致；CTC、NRTR 分量也完全一致 |
| MetaX Dyn，已有 `FLAGS_cudnn_deterministic=true` | 57.5831% / 61.7236% | 不同 | 787 / 789 不同，首个总 Loss 差异在第 3 步 |
| MetaX Dyn，另加 `MCDNN_USE_DETERMINISTIC_ALGO=1` | 61.7718% / 64.0828% | 不同 | 788 / 789 不同，首个总 Loss 差异在第 2 步 |

MetaX 未加 mcDNN 开关的复验中，NRTRLoss 分量在第 2 步已经出现微小差异，总 Loss 因 FP32 舍入到第 3 步才表现不同。两端每对复验都使用相同的运行入口 SHA-256，不将跨脚本版本比较当作重复性证据。

针对第一批 `[8,3,32,320]` 又进行了固定输入的前后向检查：两次独立进程的三个识别输出均逐元素一致，262 组参数梯度中有 **37 组卷积权重梯度**不同，其余参数梯度相同；全参数梯度相对 L2 差为 **4.49115e-8**，最大单组差出现在 `backbone.stem.1.conv.weight`（相对 L2 **7.18938e-7**）。

在当前安装的 mcDNN 库中确认存在 `MCDNN_USE_DETERMINISTIC_ALGO` 开关；设置为 1 后，该固定 batch 的全部 262 组首步参数梯度与三个前向输出逐元素一致，3 步的 CTC/NRTR/总 Loss 也一致。但上表的完整多尺度复验仍失败，说明它只能解决已测形状中的一部分非确定性，**不能把该开关列为完整修复**。完整序列第二批的 Loss 差异发生在首次非零学习率更新之前，不能全归因于优化器累积舍入误差。

证据：[未加 mcDNN 开关的首步比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/alignment-2026-12-09/gradient-repeat-comparison.json)、[37 组差异梯度](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/alignment-2026-12-09/gradient-repeat-differing-tensors.json)、[启用开关的固定 batch 比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/alignment-2026-12-09/gradient-deterministic-comparison.json)、[相应环境与启动命令](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/alignment-2026-12-09/run-gradient-deterministic.sh)、[Paddle flag 实际读回与库指纹](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/alignment-2026-12-09/precision-runtime.json)。完整复验的逐步数据和最终 state 哈希见各 `dynamic-repeat*`、`dynamic-deterministic*` 目录。

对第二批 `[5,3,48,320]` 单独做相同 fixture 的前后向复验时，即使启用 mcDNN 开关，两个 CTC 分支输出仍逐元素一致，而 NRTR logits 最大绝对差为 **6.07967e-6**，全部梯度相对 L2 差为 **1.80874e-7**。进一步在不计算梯度、不执行优化器的情况下，对 NRTR 子层记录输入、输出：首个差异位于 **`head.gtc_head.decoder.0.mlp.fc2` 的输出**，最大绝对差 **1.19209e-7**；该 Linear 的输入 `[5,16,1536]` 完全一致。差异经后续 decoder 扩大到 logits 约 **6.67572e-6**。这排除了“先由反向误差更新权重再导致前向不同”作为该最小现象的解释。层 hook 会同步设备张量，因此这里单独标记为带同步的前向定位实验。

证据：[高 48 batch 前后向复验](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/alignment-2026-12-09/gradient48-deterministic-comparison.json)、[NRTR 层级首个差异](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/alignment-2026-12-09/nrtr-trace-comparison.json)、[层级跟踪脚本](probe_nrtr_repro.py)。

将该 Linear 的真实输入、权重、bias 再提取为独立 fixture（`x=[5,16,1536]`、`weight=[1536,384]`、`bias=[384]`），在没有模型、BN、Dropout、反向或优化器的情况下连续重复 10 次，两个独立进程得到相同结论：

| 原生 FP32 操作 | 每个进程的不同输出数 / 10 | 最大重复输出绝对差 |
| --- | ---: | ---: |
| `functional.linear(x, weight, bias)` | 10 / 10 | 2.38419e-7 |
| `matmul(x, weight) + bias` | 10 / 10 | 2.38419e-7 |
| 展平为 `[80,1536]` 后 `matmul + bias` | 10 / 10 | 2.38419e-7 |

这已独立复现 **MetaX 原生 FP32 Linear/MatMul 输出不逐位确定**，但 `2.38e-7` 的量级可能来自并行归约顺序及浮点舍入；现有证据不足以认定为实现错误，也没有证明它是完整训练轨迹偏差的主因。此前直接称该路径“待修复”的表述过强，应修正为待评估的数值重复性现象。真实 fixture 的 SHA-256 为 `84cfcbab353661d354e200b4c07aba1335d01a3c37edaa481feafc7983241661`。证据：[最小复现脚本](probe_linear_repro.py)、[第一次结果](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/alignment-2026-12-09/linear-repeat1/result.json)、[第二次结果](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/alignment-2026-12-09/linear-repeat2/result.json)、[fixture 来源与指纹](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/alignment-2026-12-09/linear-fixture-manifest.json)。

原生 MetaX 基线自身存在逐位重复性差异，因此不能把所有 Dyn/CINN 或跨平台轨迹差异都归因于 CINN；同样，不能仅凭微小 Linear 差异推导其必须修复或阻断后续精度验证。当前优先处理第 6 节已确认的大幅 BN 数值错误，再结合重复实验和验证集指标评估长程训练漂移。A100 自身的 Dyn/CINN 长程轨迹差异也仍保留为独立未通过项。

## 8. 完整训练验收与剩余偏差

按与本仓其他模型一致的显式**诊断**容差检查每个原始 Loss 点：`abs(candidate-reference) <= 1e-3 + 0.01*abs(reference)`。该阈值不是用户预先指定的最终 OCR 业务验收标准；同时报告验证集准确率，不以尾部均值或正常退出代替逐步检查。

| 平台与模式 | 完成训练 / 验证批数 | 尾部 50 步原始总 Loss 均值 | 验证准确率 |
| --- | ---: | ---: | ---: |
| MetaX Dyn | 789 / 260 | 10.014608 | 61.2422% |
| MetaX 原 CINN | 第 4 步 NaN / 未验证 | N/A | N/A |
| MetaX CINN + native BN 前后向 | 789 / 260 | 10.660510 | 61.8199% |
| A100 Dyn | 789 / 260 | 10.622266 | 59.7496% |
| A100 原 CINN | 789 / 260 | 10.287874 | 63.1680% |
| A100 CINN + native BN 前后向 | 789 / 260 | 9.955534 | 62.6384% |
| MetaX Dyn + mcDNN 确定性开关，第 1 次 | 789 / 260 | 10.270053 | 61.7718% |
| MetaX Dyn + mcDNN 确定性开关，第 2 次 | 789 / 260 | 9.974461 | 64.0828% |
| MetaX CINN + native BN + mcDNN 确定性开关 | 789 / 260 | 10.233498 | 63.2162% |

| 原始总 Loss 比较 | 超容差步数 / 789 | 首个超容差步 | 验证准确率差（候选−参考） |
| --- | ---: | ---: | ---: |
| MetaX Dyn → CINN + native BN | 567 | 107 | +0.5778 个百分点 |
| A100 Dyn → 原 CINN | 565 | 106 | +3.4184 个百分点 |
| A100 Dyn → CINN + native BN | 555 | 94 | +2.8888 个百分点 |
| A100 CINN + native BN → MetaX 同模式 | 573 | 107 | −0.8185 个百分点 |
| A100 Dyn → MetaX Dyn | 562 | 118 | +1.4925 个百分点 |
| MetaX Dyn（mcDNN 开关）→ 同条件 CINN + native BN | 544 | 108 | +1.4444 个百分点 |
| A100 CINN + native BN → MetaX 同模式 + mcDNN 开关 | 565 | 116 | +0.5778 个百分点 |
| MetaX Dyn（mcDNN 开关）重复两次 | 552 | 108 | +2.3110 个百分点 |

关闭 Dropout 的跨平台 Dyn 对照同样未通过：564 / 789 点超容差，首次出现在第 86 步。由此不能把全部剩余误差归因于随机层。本轮已解决阻止 MetaX 完整训练的 BN 异常；MetaX 原生基线重复性问题尚未解决，约百步后逐渐放大的轨迹差异尚未完成归因，**训练精度状态仍为未对齐**。单轮训练处于 5-epoch warmup 内，未验证最终收敛，也不将这些含回放、哈希和同步的耗时计为性能结果。

原始数据和分量 Loss 统计见 [完整轨迹审计](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/alignment-audit-replay-2026-12-09.json)、[MetaX 修复版完成记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/alignment-2026-12-09/cinn-native-bn/completed.json)、[A100 BN 绕过版完成记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/a100/alignment-2026-12-09/cinn-native-bn/completed.json)。比较器会拒绝未完成训练/验证、输入哈希不同、初始 state 不同或学习率不同的记录；这些拒绝分支已实测，[检查结果](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/a100/alignment-2026-12-09/comparator-check.json)。运行入口版本差异单独记录，模型源码、输入、权重与配置一致性仍严格核验。

最近一组 MetaX Dyn/CINN 的尾部 50 步均值相对差只有 **0.356%**，但仍有 544 个原始总 Loss 点超容差；尾均值会掩盖逐步漂移。图中 MetaX 主对比使用 mcDNN 开关实验，重复性参考线使用未加该开关的两个独立动态图任务；柱图均为单次结果，不代表稳定均值。

![完整训练轨迹误差及验证准确率](https://raw.githubusercontent.com/Kafka-Hatsune/Baidu_HIT_CiNN/results/ppocrv4_server_rec/results/metax-c500/alignment-2026-12-09/training-trajectory.png)

## 9. 复现入口

完整回放使用 [align_training.py](align_training.py)。先按第 4 节用 `probe_training.py --capture` 保存共同初始 state，再独立采集并比较两端 manifest；复用同一批次目录分别运行：

```bash
source /data/env.sh
python align_training.py capture --ocr "$OCR" --config "$CONFIG" --batches "$BATCHES"
python align_training.py run --ocr "$OCR" --config "$CONFIG" \
  --batches "$BATCHES" --fixture "$FIXTURE" --device metax_gpu:0 \
  --mode dynamic --output "$RESULTS/dynamic"
python align_training.py run --ocr "$OCR" --config "$CONFIG" \
  --batches "$BATCHES" --fixture "$FIXTURE" --device metax_gpu:0 \
  --mode cinn --native-bn --output "$RESULTS/cinn-native-bn"
python compare_training.py --root "$RESULTS" \
  --pair dynamic cinn-native-bn --output "$RESULTS/comparison.json"
```

所有输出目录必须是新目录。A100 先 `source /work/env.sh`，选择空闲卡并使用 `--device gpu:0`。`--steps 6` 只生成诊断前缀，完成状态为 `diagnostic-prefix`，不会被比较器误判成完整 epoch。

单独复现 mcDNN 开关试验时，在同样的命令前设置 `MCDNN_USE_DETERMINISTIC_ALGO=1`；这是定位条件，尚不能保证完整多尺度训练可重复。

最小 BN 复现使用 [probe_batchnorm.py](probe_batchnorm.py)，在同一 fixture 上只改变 InputSpec：

```bash
python probe_batchnorm.py --device metax_gpu:0 --fixture "$BN_FIXTURE" \
  --mode cinn --output "$RESULTS/bn-fixed.json"
python probe_batchnorm.py --device metax_gpu:0 --fixture "$BN_FIXTURE" \
  --mode cinn --dynamic-shape --output "$RESULTS/bn-dynamic.json"
```

本轮前向/反向独立复核及 grid reduce 开关对照：

```bash
# 在 MetaX 已 source /data/env.sh 的 shell 中，切到本模型目录。
BN_FIXTURE=/data/Baidu_HIT_CiNN/ppocrv4_server_rec/results/alignment-2026-12-09/bn-fixture.npz
python confirm_batchnorm.py --fixture "$BN_FIXTURE" --backend pir --output /tmp/bn-phi-check
python confirm_batchnorm.py --fixture "$BN_FIXTURE" --backend cinn --output /tmp/bn-cinn-check
FLAGS_cinn_enable_grid_reduce=0 python confirm_batchnorm.py \
  --fixture "$BN_FIXTURE" --backend cinn --output /tmp/bn-cinn-no-grid-check
python audit_batchnorm.py --results results/bn-confirmation-2026-12-09
```

本地归档的审计目录为 `results/metax-c500/bn-confirmation-2026-12-09`。每个 `--output` 需是尚不存在的目录。`--forward-only` 可排除反向影响，`--spec fixed` 提供固定 shape 对照，`--implementation centered` 使用显式均值/方差公式。完整 BN 复核产物在 MetaX 的 `results/bn-confirmation-2026-12-09/`；仓库保存了小型结果、日志、版本脚本与实际生成的 kernel，大型首步张量继续保留在远端。

原生 Linear 的最小复现不需要 PaddleOCR 源码或完整模型：

```bash
python probe_linear_repro.py --device metax_gpu:0 \
  --fixture "$REMOTE_RESULTS/linear-fixture.npz" --output "$RESULTS/linear-repro"
```

每种操作重复 10 次，输出每次哈希、与 float64 参考的误差和重复输出差异；脚本固定关闭 TF32，并启用本轮使用的确定性开关。用于抓取 NRTR 首个差异的 `probe_nrtr_repro.py` 使用与 `probe_training.py` 相同的真实 batch/初始 state fixture。

真实 BN fixture SHA-256 为 `71276a62a5ac3065320b1222f3b99dcc8dfa69e872ae4c534846beeb2da1b2a7`。MetaX 完整产物在 `/data/Baidu_HIT_CiNN/ppocrv4_server_rec/results/alignment-2026-12-09/`，A100 在 `/work/rec-alignment-dec09/`；普通 `train.sh` 未自动启用本轮的 BN 绕过；复现本轮结果请使用上述回放入口。初始模型 fixture 位于 MetaX 前一轮 `alignment-diagnostic-2026-12-09/fixture/` 和 A100 `fixture/`。`probe_shape_ops.py` 可从相同源码与 fixture 复现 backbone/stem 分层对比。大文件不入库，所有用于结论的小型统计、日志和输入清单已归档。早期失败诊断中的非有限摘要在 JSON/JSONL 中规范为 `null`，原始 `NaN` 文本另存于同名 `.raw.txt`，有限性标记和原始日志保持完整。

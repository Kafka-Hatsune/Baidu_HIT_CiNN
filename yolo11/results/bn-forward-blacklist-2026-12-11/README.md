# YOLO11-cls-n 的 BN 前向黑名单对照

2026-12-11 在同一张 MetaX C500（卡 0）和同一张 A100（卡 4）上依次运行 `off`、`on`。两端共有 16 次正式训练或推理，每次使用独立进程。关闭黑名单允许 Paddle 分解 BN 前向，保留时仅添加 `pd_op.batch_norm` 和 `pd_op.batch_norm_`。两种配置都保留相同的反向设置，`FLAGS_deny_cinn_ops` 为空，`FLAGS_cinn_enable_grid_reduce` 沿用框架默认值。[正式测试提交](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/commit/40a6176aec95d1aa42faa2841fc14efe6f2ffb06) · [模型、数据和复现命令](../../run_model.md)

## 黑名单对精度与性能的影响

| 平台 | 模式 | 保留训练 FPS | 去掉训练 FPS | 训练速度变化 | 保留推理 ms | 去掉推理 ms | 推理速度变化 | 逐步 Loss 最大绝对差 | logits 最大绝对差 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MetaX C500 | Dyn | 825.29 | 829.84 | +0.55% | 5.455 | 5.467 | -0.22% | 4.0531e-06 | 0 |
| MetaX C500 | CINN | 1032.71 | 1080.40 | +4.62% | 5.127 | 3.926 | +30.59% | 2.6226e-06 | 1.2875e-05 |
| A100 | Dyn | 544.12 | 596.20 | +9.57% | 7.017 | 7.000 | +0.24% | 0 | 0 |
| A100 | CINN | 797.43 | 819.98 | +2.83% | 3.153 | 2.412 | +30.72% | 1.6689e-06 | 6.6757e-06 |

表中训练和推理的速度变化均按“保留时的中位耗时 / 去掉后的中位耗时 − 1”计算，正值表示去掉黑名单后更快。训练 FPS 为图像/秒，推理 ms 为每批 16 张。每种配置只运行一次。A100 Dyn 训练吞吐在两次运行间变化 +9.57%，超过同卡 CINN 训练的 +2.83%。因此 A100 的训练增幅只表示本轮观测。[MetaX 同卡比较](on-to-off-metax-c500.json) · [A100 同卡比较](on-to-off-a100.json)

## 双平台结果

**去掉黑名单，主表（推理及性能为 MetaX C500）**

| MetaX Dyn Loss | MetaX CINN Loss | NV Dyn Loss | NV CINN Loss | 训练误差 | 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.124018297 | 0.124018267 | 0.124021515 | 0.124021702 | 2.7694e-05 | 21.150341034 | 21.150339127 | 1.2398e-05 | 5.467 | 3.926 | 39.25% | 829.84 | 1080.40 | 30.19% |

**去掉黑名单，A100 补充表**

| 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 21.150344849 | 21.150341034 | 9.5367e-06 | 7.000 | 2.412 | 190.24% | 596.20 | 819.98 | 37.53% |

**保留黑名单，主表（推理及性能为 MetaX C500）**

| MetaX Dyn Loss | MetaX CINN Loss | NV Dyn Loss | NV CINN Loss | 训练误差 | 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.124018058 | 0.124017887 | 0.124021515 | 0.124021634 | 3.0218e-05 | 21.150341034 | 21.150344849 | 1.4305e-05 | 5.455 | 5.127 | 6.40% | 825.29 | 1032.71 | 25.13% |

**保留黑名单，A100 补充表**

| 推理动态图 | 推理 CINN | 推理误差 | 动态图耗时（ms） | CINN 耗时（ms） | 推理提升 | 动态图 FPS | CINN FPS | 训练提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 21.150344849 | 21.150342941 | 8.5831e-06 | 7.017 | 3.153 | 122.57% | 544.12 | 797.43 | 46.55% |

训练误差是两端 CINN 末步 Loss 的相对差。推理值是 16×1000 个 logits 中的最大绝对值，推理误差是同平台 Dyn/CINN 逐元素最大绝对差。主表的推理及训练提升均以本策略的 Dyn 为基准。[off 双平台比较](off/comparison.json) · [on 双平台比较](on/comparison.json)

| 前向黑名单 | 比较 | 逐步 Loss 最大绝对差 | 超阈值训练步数 | logits 最大绝对差 | 概率最大绝对差 | top-1 一致 |
| --- | --- | --- | --- | --- | --- | --- |
| off | MetaX Dyn/CINN | 2.861e-06 | 0/505 | 1.2398e-05 | 1.4082e-06 | 16/16 |
| off | A100 Dyn/CINN | 1.5497e-06 | 0/505 | 9.5367e-06 | 8.3447e-07 | 16/16 |
| off | MetaX/A100 Dyn | 4.1127e-05 | 0/505 | 2.0981e-05 | 2.3544e-06 | 16/16 |
| off | MetaX/A100 CINN | 4.0293e-05 | 0/505 | 2.861e-05 | 2.9206e-06 | 16/16 |
| on | MetaX Dyn/CINN | 4.0531e-06 | 0/505 | 1.4305e-05 | 1.6391e-06 | 16/16 |
| on | A100 Dyn/CINN | 1.4305e-06 | 0/505 | 8.5831e-06 | 8.9407e-07 | 16/16 |
| on | MetaX/A100 Dyn | 4.0412e-05 | 0/505 | 2.0981e-05 | 2.3544e-06 | 16/16 |
| on | MetaX/A100 CINN | 3.9816e-05 | 0/505 | 1.9073e-05 | 3.2783e-06 | 16/16 |

训练比较覆盖全部 505 步（`atol=1e-3, rtol=1%`），推理对 logits 和 softmax 概率逐元素比较（`atol=rtol=1e-4`）。两端、两种配置和执行模式对 16 张验证图的 top-1 预测逐张相同，均有 9 张预测正确。训练数据为 10 类共 320 张图，分类头有 1000 类。这批数据用于数值回归。

## 实际执行时间与条件

以下为 2026-12-11 北京时间。链接中的 `launch.json` 使用 UTC，包含编译、预热、取数和保存输出的墙钟时间。正式性能仅使用同步计时中位数，训练排除前 5 步后统计 500 步，推理排除前 10 次后统计 200 次。训练包括前向、交叉熵、反向和 AdamW 更新。

| 设备 | 前向黑名单 | Dyn 训练 | Dyn 推理 | CINN 训练 | CINN 推理 |
| --- | --- | --- | --- | --- | --- |
| [MetaX C500](off/metax-c500/) | off | [11:05:45–11:06:19](off/metax-c500/dynamic-train/launch.json) | [11:06:19–11:06:44](off/metax-c500/dynamic-infer/launch.json) | [11:06:44–11:11:04](off/metax-c500/cinn-train/launch.json) | [11:11:05–11:12:35](off/metax-c500/cinn-infer/launch.json) |
| [A100](off/a100/) | off | [11:06:48–11:07:13](off/a100/dynamic-train/launch.json) | [11:07:13–11:07:23](off/a100/dynamic-infer/launch.json) | [11:07:24–11:12:39](off/a100/cinn-train/launch.json) | [11:12:40–11:14:19](off/a100/cinn-infer/launch.json) |
| [MetaX C500](on/metax-c500/) | on | [11:12:35–11:13:09](on/metax-c500/dynamic-train/launch.json) | [11:13:09–11:13:34](on/metax-c500/dynamic-infer/launch.json) | [11:13:34–11:17:08](on/metax-c500/cinn-train/launch.json) | [11:17:08–11:18:41](on/metax-c500/cinn-infer/launch.json) |
| [A100](on/a100/) | on | [11:14:20–11:14:45](on/a100/dynamic-train/launch.json) | [11:14:46–11:14:56](on/a100/dynamic-infer/launch.json) | [11:14:56–11:19:08](on/a100/cinn-train/launch.json) | [11:19:08–11:20:42](on/a100/cinn-infer/launch.json) |

FP32，batch 16，seed 20260915，AdamW lr=1e-5，weight decay=0.01，沿用官方初始权重和同一批次索引。CINN 对完整分类网络执行 `to_static(full_graph=True, backend="CINN")`。两端关闭 TF32，启用确定性卷积，CINN 编译线程数与 OMP 线程数均为 1。两端采集到的 CPU governor 均为 `performance`。MetaX 使用 Paddle `3.5.0.dev20261207+68a13f1cb72`，A100 使用 `3.5.0.dev20261116+10a99906f58`。正式和诊断运行加载的 MetaX CINN 库及插件的 SHA-256 与修复版 wheel 一致。[构建比对](../metax-c500/build-libraries.json) · [C500 进程库记录](off/metax-c500/cinn-train/data/runtime.json) · [A100 进程库记录](off/a100/cinn-train/data/runtime.json)

正式 CINN 训练日志中，BN 缓存形状提示的计数为MetaX C500 off 有 0 条，A100 off 有 0 条，MetaX C500 on 有 46 条，A100 on 有 46 条。8 次训练均完成 505 步。每个运行目录含标准输出/错误、逐步耗时、loss 或推理张量、批次索引、设备状态及启动元数据。[12 月 10 日原生 BN 历史比较](../comparison.json)

## MetaX 上 BN 与 grid_reduce 的执行证据

**关闭黑名单后，MetaX 的 BN 训练前向实际使用了修复后的跨 block 归约。** 一步完整训练中，39 个 BN 方差计算分布在 37 次前向统计量 kernel 启动里。其中 7 次（6 个不同的编译函数）使用 `grid_reduce` 和协同启动，另外 30 次走普通启动。整步还能看到 7 次带 BN 反向来源的协同启动。保留黑名单时仍能观察到反向的这 7 次协同启动。

| 前向黑名单 | 阶段 | 原生 BN 前向调用 | BN 前向统计量归约的 JIT 启动 | 其中走 grid_reduce | 带 BN 反向来源的协同启动¹ | 全网协同启动 / 全部 JIT 启动 | 证据 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| off | 训练 1 步 | 0 | 37 | 7 | 7 | 14 / 117 | [原始行摘录](diagnostics/off-train/kernel-evidence.log) · [逐函数清单](diagnostics/off-train/launch-summary.json) |
| on | 训练 1 步 | 39 | 0 | 0 | 7 | 7 / 98 | [原始行摘录](diagnostics/on-train/kernel-evidence.log) · [逐函数清单](diagnostics/on-train/launch-summary.json) |
| off | 推理 2 次前向 | 0 | 0 | 0 | 0 | 0 / 92 | [原始行摘录](diagnostics/off-infer/kernel-evidence.log) · [逐函数清单](diagnostics/off-infer/launch-summary.json) |
| on | 推理 2 次前向 | 78 | 0 | 0 | 0 | 0 / 92 | [原始行摘录](diagnostics/on-infer/kernel-evidence.log) · [逐函数清单](diagnostics/on-infer/launch-summary.json) |

¹ 反向列统计 PIR 中带 `comp_op_name:"pd_op.batch_norm__grad"` 的融合组，它们也可以包含其他算子。推理诊断含一次测量前向和一次保存 logits 的前向。表内次数均为运行时启动数，同一编译函数可被多层复用。原生 BN 列统计 Phi 执行器成功返回的独立 BN 前向调用。

以首个 BN 的输入 `[16, 16, 112, 112]` 为例，编译和运行记录可以通过完整函数名 `fn_sum_variance_scale_reshape_scale_bc_add_reshape_assign_out__4395195424434853118` 对齐。

1. PIR 在原始训练日志第 4673592 行开始列出该融合组。第 4673593、4673594 行分别是沿 `[0,2,3]` 的通道求和和带 `pd_op.batch_norm_` 来源标记的方差。该组还包含更新运行统计量的 `pd_op.assign_out_`。[对应 PIR 原始行](diagnostics/off-train/kernel-evidence.log#L12)
2. 该函数唯一的设备 kernel 在 `generated.cu` 第 392 行定义，第 424、428 行实际调用 `cinn_grid_reduce_sum_welford_fp32` 和 `cinn_grid_reduce_sum_fp32`。[生成代码摘录](diagnostics/off-train/kernel-evidence.log#L47) · [完整设备代码](diagnostics/off-train/generated.cu.gz)
3. 线程 151135 在原始训练日志第 24880035–24880037 行依次记录同名 JIT 函数的 `Start Run`、`Grid(16,6,1) cooperative=1 Block(1024,1,1)` 和 `End Run`。训练步随后完成设备同步并返回有限 loss。进程加载的 CINN 库与 MetaX 插件哈希和修复版 wheel 一致。该版本的 grid reduce 实现在读取跨 block 中间结果前调用 `cooperative_groups::this_grid().sync()`，插件的协同分支调用 `LaunchCooperativeKernel`。[实际启动原始行](diagnostics/off-train/kernel-evidence.log#L30) · [进程库哈希](diagnostics/off-train/cinn-train/data/runtime.json) · [wheel 对照](../metax-c500/build-libraries.json) · [设备归约实现](https://github.com/Kafka-Hatsune/Paddle-Metax/blob/15d6c98bb3f2619840985641cf118297677df508/cinn/compiler/compiler.cc#L784) · [插件协同启动实现](https://github.com/Kafka-Hatsune/Paddle-Metax/blob/15d6c98bb3f2619840985641cf118297677df508/cinn/runtime/cinn_runtime.cc#L86)

**保留黑名单时**，同一训练步记录到 39 次原生 BN 前向，BN 前向统计量的 CINN 协同启动为 0。**关闭黑名单的推理**有 39 条 BN 前向分解记录，使用已保存的运行均值和方差，归一化、缩放等逐元素运算进入 CINN 融合组。保留黑名单的两次推理另有 78 次独立的原生 BN 调用，去掉后为 0。两种配置各有 92 次 JIT 启动，均为 `cooperative=0`。推理计时的改善不能归因于 BN 的跨 block 归约。[关闭黑名单推理摘录](diagnostics/off-infer/kernel-evidence.log) · [保留黑名单训练摘录](diagnostics/on-train/kernel-evidence.log)

诊断运行与正式运行使用相同的模型、权重、输入形状和运行库，另开 `GLOG_v=6`、PIR 和设备代码打印。正式性能表只使用关闭这些诊断输出的 16 次运行。每个诊断目录含 `cinn-*/run.log.xz`（完整 GLOG/PIR）、`generated.cu.gz`、启动元数据、数值输出和计数。解压后的行号与摘录一致。[诊断采集脚本](../../trace_bn_metax.sh) · [执行路径核对脚本](../../analyze_bn_trace.py) · [压缩日志与代码的 SHA-256](diagnostics/SHA256SUMS) · [复现命令](../../run_model.md)

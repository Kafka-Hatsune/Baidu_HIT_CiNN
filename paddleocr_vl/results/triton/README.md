# PaddleOCR-VL 视觉 RoPE：Triton 开关消融

测试日期：2026-12-09（北京时间）。沿用仓库的 **PaddleOCR-VL tiny、FP32、batch 1**，共 6,092,426 个参数；两层视觉 encoder、两层文本 decoder，词表 256，28×28 合成图像。CINN 编译全部视觉和文本 block，计时覆盖完整图文前向及训练步。

**原生 Paddle 与上游 Triton 的动态图均可运行；上游 Triton + CINN 在两端均转图失败。** `native-rope.patch` 让视觉 RoPE 走可转图的 Paddle 算子，从而使当前 block CINN 测试继续运行。它没有修复先前文本 RoPE 的 `TransformReduceLoopRange` 故障；本次 CINN 训练仍统一排除 `slice` 融合。

在这个 tiny 用例中，启用视觉 Triton 的整模型 Dyn 推理提升为 A100 **-2.56%**、MetaX **+15.86%**。负值表示变慢。同平台首步输出/视觉梯度通过严格逐元素检查，但 505 步训练后的部分 logits 超过该阈值，详见精度表，不能表述为所有精度检查全部通过。

MetaX 原生 Dyn 推理三轮为 `12.54/10.64/12.48 ms`，Triton 为 `10.77/10.80/10.77 ms`，第二轮未加速。`+15.86%` 是这三轮的中位数比，尚不能视为稳定收益。两端整模型训练也没有观察到稳定的 Triton 加速。

## 完整模型：训练 Loss、推理与训练性能

每个成功组合跑三轮独立进程，第二轮倒序。推理预热 10 次后测量 200 次；训练预热 5 步后测量 500 步。下表耗时为“三个进程各自稳态中位数”的中位数；Loss 为第 505 步 Loss 的三轮中位数。训练样本/s = 1000 / 训练步耗时，batch=1。失败组合首次记录后跳过后续重复。

| 平台 | 模式 | 视觉 Triton | 最终 Loss | 推理 ms | 训练步 ms | 训练样本/s |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| A100 | Dyn | 关闭 | 0.860486507 | 11.0766 | 19.4527 | 51.407 |
| A100 | Dyn | 开启 | 0.860486269 | 11.3676 | 19.7941 | 50.520 |
| A100 | CINN | 关闭 | 0.860486746 | 7.4677 | 13.8907 | 71.991 |
| A100 | CINN | 开启 | 转图失败 | N/A | N/A | N/A |
| MetaX C500 | Dyn | 关闭 | 0.860449791 | 12.4833 | 20.1053 | 49.738 |
| MetaX C500 | Dyn | 开启 | 0.860449553 | 10.7749 | 20.0673 | 49.832 |
| MetaX C500 | CINN | 关闭 | 0.860449433 | 8.0358 | 18.0112 | 55.521 |
| MetaX C500 | CINN | 开启 | 转图失败 | N/A | N/A | N/A |

| 平台 | 比较（基准 → 对照） | 推理提升 | 训练提升 |
| --- | --- | ---: | ---: |
| A100 | Dyn 原生 → Dyn Triton | -2.56% | -1.72% |
| A100 | Dyn 原生 → CINN 原生 | +48.33% | +40.04% |
| MetaX C500 | Dyn 原生 → Dyn Triton | +15.86% | +0.19% |
| MetaX C500 | Dyn 原生 → CINN 原生 | +55.35% | +11.63% |

提升 = `(基准耗时 / 对照耗时 − 1) × 100%`。CINN 原生一行衡量编译整个 block 的收益，不能当作视觉 Triton kernel 的收益。

## 精度

推理使用固定初始权重的完整 prefill logits；训练比较第 1 步前向输出、两层视觉 Q/K 投影的全部权重及偏置梯度、505 个 Loss，以及第 505 步更新前的 logits。逐元素阈值固定 `rtol=1e-5, atol=1e-6`，表中误差均取三轮最大值。没有使用预训练权重或真实 OCR 评测集，本测试不衡量识别准确率。

| 平台 | 比较 | 推理 logits 最大绝对差 | 首步视觉梯度最大绝对差 | 最终 Loss 绝对差 | 全轨迹 Loss 最大绝对差 | 末步 logits 最大绝对差 | 末步 logits 严格检查 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| A100 | Dyn 原生/Triton | 1.788e-07 | 8.004e-11 | 2.384e-07 | 9.537e-07 | 1.258e-05 | 未通过（最多 113/1280 元素） |
| A100 | 原生 Dyn/CINN | 2.384e-07 | 8.731e-11 | 2.384e-07 | 1.311e-06 | 7.093e-06 | 未通过（最多 63/1280 元素） |
| MetaX C500 | Dyn 原生/Triton | 2.980e-07 | 1.310e-10 | 2.384e-07 | 3.338e-06 | 1.162e-05 | 未通过（最多 81/1280 元素） |
| MetaX C500 | 原生 Dyn/CINN | 2.980e-07 | 1.091e-10 | 3.576e-07 | 1.311e-06 | 1.711e-05 | 未通过（最多 154/1280 元素） |

上表所有推理 logits、首步训练 logits 和首步视觉梯度均通过该阈值；末步 logits 的超差保留在 JSON 中。Loss 的接近不能替代所有输出逐元素对齐，也不能据此断言补丁完全不影响数值。各张量相对 L2 误差及超差元素数见 [comparison.json](comparison.json)。

### 跨平台同配置对比

以下将 A100 与 MetaX 的相同模式、相同 RoPE 路径逐轮比较，权重与输入哈希一致。两端 Paddle 构建不同，误差同时包含框架和硬件差异；不计算跨硬件性能提升。

| 配置 | 推理 logits 最大绝对差 | 推理严格检查 | 最终训练 Loss 绝对差 | 末步训练 logits 最大绝对差 |
| --- | ---: | --- | ---: | ---: |
| Dyn 原生 | 4.768e-07 | 通过 | 3.672e-05 | 1.142e-04 |
| Dyn Triton | 4.768e-07 | 通过 | 3.672e-05 | 1.144e-04 |
| CINN 原生 | 4.768e-07 | 通过 | 3.731e-05 | 1.144e-04 |

## 独立视觉 RoPE

Q/K 为 `[1,4,4,36]`，cos/sin 为 `[4,18]`，与 tiny 模型一致。反向使用固定随机上游梯度，保存完整 Q/K 输入梯度；反向计时含前向、标量目标构造、反向与清梯度，无优化器。下表是包含 Python 调度与设备同步的调用时间，不是纯 GPU kernel 时间。

| 平台 | 路径 | 前向 ms | 前向+反向 ms |
| --- | --- | ---: | ---: |
| A100 | Dyn 原生 | 0.3320 | 0.9354 |
| A100 | Dyn Triton | 0.2844 | 0.8888 |
| A100 | CINN 原生 | 0.3011 | 0.8406 |
| A100 | CINN Triton | 转图失败 | 转图失败 |
| MetaX C500 | Dyn 原生 | 0.2280 | 0.9875 |
| MetaX C500 | Dyn Triton | 0.1141 | 0.6472 |
| MetaX C500 | CINN 原生 | 0.2921 | 1.1209 |
| MetaX C500 | CINN Triton | 转图失败 | 转图失败 |

| 平台 | Dyn 启用 Triton 前向提升 | Dyn 启用 Triton 前向+反向提升 | 前向最大绝对差 | Q/K 梯度最大绝对差 |
| --- | ---: | ---: | ---: | ---: |
| A100 | +16.75% | +5.24% | 2.384e-07 | 4.657e-10 |
| MetaX C500 | +99.79% | +52.58% | 2.384e-07 | 4.657e-10 |

独立算子的原生/Triton 以及原生 Dyn/CINN 输出与 Q/K 梯度均通过上述严格阈值。独立 RoPE 的 CINN 反向也沿用 deny-slice 配置，不代表允许 slice 融合时的最优性能。算子结果只覆盖这个小形状，不能外推到生产模型的大图像序列、BF16 或其他布局。

## 为什么 Triton + CINN 失败

两端独立 RoPE 和完整模型的推理、训练都在第一次前向转静态图时失败，共 8 条正式失败记录。调用链为视觉 attention → `apply_rotary_pos_emb_vision` → `ApplyRotaryPosEmbVision.apply` → `apply_rotary`。上游封装在调用 `_rotary_kernel` 前读取 `out.strides[0]`；此时 `out` 已是符号 `paddle.base.libpaddle.pir.Value`，没有 eager Tensor 的 `strides` 属性。

```text
AttributeError: 'paddle.base.libpaddle.pir.Value' object has no attribute 'strides'
```

这是当前上游 Triton Python/PyLayer 封装与本次 `to_static(full_graph=True, backend="CINN")` 路径的接口问题，发生在 Triton kernel launch 之前。它不说明 Triton 的旋转公式错误，也不等同于先前文本 RoPE 的 CINN `TransformReduceLoopRange` 反向融合问题。测试保留原有转图边界，失败项按失败记录，没有对应的性能数据。

- [A100 模型 CINN 推理失败完整堆栈](a100/runs/repeat-1/model/triton-cinn-infer/run.log)；[训练失败](a100/runs/repeat-1/model/triton-cinn-train/data/failure.json)。
- [MetaX 模型 CINN 推理失败完整堆栈](metax-c500/runs/repeat-1/model/triton-cinn-infer/run.log)；[训练失败](metax-c500/runs/repeat-1/model/triton-cinn-train/data/failure.json)。
- [先前文本 RoPE 故障分析](../metax-c500/cinn-train-unrestricted/README.md)。本次所有 CINN 训练均设置 `FLAGS_deny_cinn_ops=slice`，两端推理均为空。

## 环境与复现

| 项目 | A100 | MetaX C500 |
| --- | --- | --- |
| Python | `3.10.12 (main, Aug 31 2026, 10:18:17) [GCC 11.4.0]` | `3.12.16 (main, Oct 26 2026, 11:37:43) [GCC 15.3.0]` |
| Paddle | `3.5.0.dev20261116+10a99906f58` | `3.5.0.dev20261127+a5742fbc676` |
| Paddle commit | `10a99906f58b72c55c0948b0309c9d430a390780` | `e104051d09bb378120fd2416a02bb4b03b0d10b7` |
| triton | `3.6.0` | `3.6.0+metax3.8.3.1` |
| use-triton-in-paddle | `0.1.0` | `0.1.0` |
| torch | `未安装` | `2.10.0+metax3.8.3.1` |
| numpy | `1.26.4` | `1.26.4` |
| 硬件/设备 | A100-SXM4 40GB，物理卡 5 | C500 64GB，卡 0，MACA SDK 3.8.4.9 |
| CPU governor | performance | performance |
| TF32 | 两个 Paddle allow_tf32 flag 均为 false | 同左，另设 MCDNN_TF32_OVERRIDE=0 |

PaddleFormers 固定 `37661f1c716bcb98a7163722430210ddb30576a4`。源码审计确认模型、视觉 Triton kernel、dispatch 工具和测试配置这四个文件与官方 `bcbe98573ee2286480ab9b422f10a300d2f76bb0` 逐字节相同，见 [source-audit.json](source-audit.json)；没有把整个 fork 视为与主仓完全相同。

MetaX 厂商 Triton 的 `MacaDriver` 依赖官方配套 PyTorch 进行设备和 stream 查询，`use-triton-in-paddle==0.1.0` 没有替它改成 Paddle 驱动。初次缺少 torch 的失败保存在 `metax-c500/attempt-without-torch/`。装入隔离目录后，测试脚本再通过 `torch.cuda.ExternalStream` 将驱动绑定到 Paddle 的 stream，并断言一致；模型、张量运算和上游 kernel 未改为 PyTorch。三轮正式矩阵均使用绑定后的配置，不能用原始 stream 不一致的短测性能替代。

A100 未安装 torch，兼容包使用 Paddle stream。两端实际驱动和 stream 检查见 [A100 environment.json](a100/setup/environment.json) 与 [MetaX environment.json](metax-c500/setup/environment.json)。依赖安装只写入测试专用目录；`setup/` 留有安装日志。

入口、安装步骤和完整测试口径见 [triton_ablation.md](../../triton_ablation.md)。脚本全部位于 `paddleocr_vl/`，没有提取顶层公用文件。重算结果：

```bash
python paddleocr_vl/compare_triton.py \
  paddleocr_vl/results/triton/a100/runs \
  paddleocr_vl/results/triton/metax-c500/runs \
  --output paddleocr_vl/results/triton/comparison.json
```

## 三轮性能分布与原始数据

以下保留每个进程的稳态中位数，单位 ms。A100 Triton 整模型推理第二轮为 14.18 ms，其他两轮约 11.3 ms；原生三轮约 10.89–11.10 ms。未剔除这一轮，也未将差异归因于未经验证的原因。记录了 CPU governor 和每次运行前后 GPU 状态，没有做连续锁频或 kernel profile，因此这些是当前环境下的调用性能测量。MetaX 的 Dyn 也有轮次波动，应同时看三轮分布，不能把单轮差异视为稳定收益。

| 平台 | 范围/任务 | 路径 | 第 1 轮 | 第 2 轮 | 第 3 轮 |
| --- | --- | --- | ---: | ---: | ---: |
| A100 | 整模型/推理 | Dyn 原生 | 11.0766 | 11.1031 | 10.8902 |
| A100 | 整模型/推理 | Dyn Triton | 11.3676 | 14.1837 | 11.3017 |
| A100 | 整模型/推理 | CINN 原生 | 7.3762 | 7.4677 | 7.5065 |
| A100 | 整模型/训练/反向 | Dyn 原生 | 19.5604 | 19.3810 | 19.4527 |
| A100 | 整模型/训练/反向 | Dyn Triton | 19.8156 | 19.7941 | 19.6530 |
| A100 | 整模型/训练/反向 | CINN 原生 | 13.7840 | 14.1632 | 13.8907 |
| A100 | RoPE/推理 | Dyn 原生 | 0.3320 | 0.4596 | 0.3236 |
| A100 | RoPE/推理 | Dyn Triton | 0.3027 | 0.2780 | 0.2844 |
| A100 | RoPE/推理 | CINN 原生 | 0.2649 | 0.3011 | 0.3314 |
| A100 | RoPE/训练/反向 | Dyn 原生 | 0.9487 | 0.9354 | 0.9274 |
| A100 | RoPE/训练/反向 | Dyn Triton | 0.9124 | 0.8837 | 0.8888 |
| A100 | RoPE/训练/反向 | CINN 原生 | 0.8322 | 0.8621 | 0.8406 |
| MetaX C500 | 整模型/推理 | Dyn 原生 | 12.5406 | 10.6433 | 12.4833 |
| MetaX C500 | 整模型/推理 | Dyn Triton | 10.7749 | 10.7983 | 10.7714 |
| MetaX C500 | 整模型/推理 | CINN 原生 | 8.1241 | 7.9790 | 8.0358 |
| MetaX C500 | 整模型/训练/反向 | Dyn 原生 | 20.1053 | 19.9626 | 23.2319 |
| MetaX C500 | 整模型/训练/反向 | Dyn Triton | 20.0673 | 22.7599 | 19.4067 |
| MetaX C500 | 整模型/训练/反向 | CINN 原生 | 18.0112 | 18.2313 | 18.0035 |
| MetaX C500 | RoPE/推理 | Dyn 原生 | 0.3007 | 0.2270 | 0.2280 |
| MetaX C500 | RoPE/推理 | Dyn Triton | 0.1265 | 0.1141 | 0.1114 |
| MetaX C500 | RoPE/推理 | CINN 原生 | 0.3103 | 0.2921 | 0.2920 |
| MetaX C500 | RoPE/训练/反向 | Dyn 原生 | 0.9861 | 0.9875 | 0.9974 |
| MetaX C500 | RoPE/训练/反向 | Dyn Triton | 0.6530 | 0.6472 | 0.6401 |
| MetaX C500 | RoPE/训练/反向 | CINN 原生 | 1.1415 | 1.1209 | 1.1182 |

每端正式矩阵包含 40 次进程运行：36 次成功（12 个组合各三轮），4 个 Triton+CINN 组合失败一次。共 80 份逐步运行日志。

- [A100 runs](a100/runs/) / [MetaX runs](metax-c500/runs/)：`manifest.json`、`complete.json` 和逐进程 `run.log`、命令/状态、全部逐次耗时、505 步 Loss、输出及梯度 NPZ。Triton 成功运行还保存 `_rotary_kernel` 编译元数据，CINN 成功运行有编译标记。
- [全量比较](comparison.json) / [A100 比较](a100/comparison.json) / [MetaX 比较](metax-c500/comparison.json)：可从原始数组和时间序列重算，包含严格精度检查失败的细节。
- [A100 实测 worker 快照](a100/setup/triton_worker_measured.py)：SHA256 与该端 manifest 一致；当前 worker 只多了 MetaX 专用 stream 绑定分支，A100 路径无行为变更。MetaX manifest 对应当前 worker。
- `metax-c500/attempt-without-torch/` 为中断的依赖诊断；`torch-probe/`、`stream-probe/` 为两步短测。它们不参与正式结果汇总，详见 [诊断说明](metax-c500/diagnostics.md)。

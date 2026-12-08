# 为什么还要关闭 mcDNN TF32

在固定输入、相同预训练权重和 Paddle FP32 开关均关闭的情况下，MetaX 与 A100 的 DINOv3 encoder 推理输出仍相差约 `0.01243`。逐层对照将最早的明显偏差定位到第一个 patch Conv2D；CPU 端最终输出与 A100 的最大差为 `1.39e-5`，因此并非两份模型权重或输入不一致。

将这个卷积单独取出后，仅改变 `MCDNN_TF32_OVERRIDE`，得到以下结果。输入来自第 4 张固定留出图，权重来自同一个官方 checkpoint；卷积为 `[1,3,224,224] × [384,3,16,16]`，stride=16，带 bias。参考值使用 NumPy float64 patch 矩阵乘法。

| mcDNN 设置 | 卷积相对 FP64 最大绝对差 | 3 次重复间最大差 | atol=rtol=1e-4 |
| --- | ---: | ---: | --- |
| 未设置 override；Paddle 两项 TF32 均 false | 0.00490084365945 | 0 | FAIL |
| `MCDNN_TF32_OVERRIDE=0`；Paddle 两项 TF32 均 false | 0.00000918812295 | 0 | PASS |

[未设置时的原始报告](patch-conv-unset/report.json) / [关闭后的原始报告](patch-conv-0/report.json) / [完整日志](run.log)。两组都保存实际卷积输出和 FP64 参考值，不以随机输入代替本次模型触发数据。

[mcDNN 官方 API](https://developer.metax-tech.com/api/client/document/preview/353/mcDNN_API_Reference_CN.html) 说明 FP32 卷积的默认数学模式可采用 TF32，FMA 模式才使用 float 计算；[官方开发者论坛的解释](https://developer.metax-tech.com/forum/t/c500-maca-3813-fp32-juan-ji-quan-zhong-fan-xiang-zhi-qi-dong-2-ge-xian-cheng-kuai/901/) 也给出通过该 override 强制 FP32 的方法。实测证明：在当前 Paddle MetaX + cu-bridge/mcDNN 组合中，仅将 Paddle flags 设为 false 没有达到预期的卷积 FP32 精度，必须额外固定 mcDNN 的行为。

进一步的运行时对照确认了两套开关的区别：在两项 Paddle flags 都为 false、mcDNN override 未设置时，`paddle.base.core.get_cudnn_switch()` 仍返回 true。保持输入不变，只调用 `paddle.base.core.set_cudnn_switch(False)` 后，卷积误差同样降至 `9.18812295e-6`。见 [legacy 默认值的报告](patch-conv-legacy-default/report.json)、[单独关闭 legacy 开关的报告](patch-conv-legacy-false/report.json) 和 [完整对照日志](legacy-run.log)。

[源代码证据及文件哈希](legacy-source-evidence.json) 对应以下调用链：

1. `context_pool.cc` 中独立的 `allow_tf32_cudnn` 全局变量默认 true；`get_cudnn_switch/set_cudnn_switch` 绑定的就是它。
2. legacy `gpudnn/conv_kernel.cu` 将 `phi::AllowTF32Cudnn()` 传给卷积描述符，没有从 `FLAGS_cudnn_allow_tf32` 读取该值。
3. 描述符在该值为 true 时保留 DEFAULT_MATH，false 时为 FP32 选择 FMA_MATH；mcDNN 的 DEFAULT_MATH 允许 TF32。

因此，读回 `FLAGS_cudnn_allow_tf32=false` 不足以证明这条 legacy 卷积路径已关闭 TF32。正式 shell 入口采用已验证的 `MCDNN_TF32_OVERRIDE=0`，同时保留两项 Paddle flags 和 NVIDIA 的 override。此修正没有禁用 CINN 算子，也没有改变模型、输入或卷积表达式。legacy setter 的对照仅用于定位，不混入正式性能数据。

## 完整 encoder 的逐层验证

- [override 未设置](encoder-trace-unset/report.json)：第一个 patch 卷积相对 CPU 最大差 `0.0048987865`，最终归一化输出最大差约 `0.01241566`。
- [override=0](encoder-trace-override-0/report.json)：第一个 patch 卷积最大差 `1.1444092e-5`，最终归一化输出最大差 `1.3783574e-5`。
- 两个目录都包含 `cpu.npz`、`accelerator.npz` 和完整日志，所有层输出均可重算误差。部分中间层因激活值很大且包含接近零的分量，严格逐元素容差仍可能失败；不将“最终输出通过”写成“所有中间层逐元素通过”。
- 这两次原始 trace 的 report.json 未记录 mcDNN 环境字段；启动命令分别是 `env -u MCDNN_TF32_OVERRIDE ...trace_eager.py` 与 `MCDNN_TF32_OVERRIDE=0 ...trace_eager.py`。当前 trace 脚本已补充该元数据；最小卷积报告及正式整网复测的 launch.json 都直接记录了环境值。

## 复现

在 MetaX 加载 `source /data/env.sh`，从本模型目录执行：

```bash
cd dinov3_encoder
inputs=results/metax-c500/patch-conv-diagnostic/inputs.npz
env -u MCDNN_TF32_OVERRIDE python diagnostics/patch_conv.py \
  --input "$inputs" --output results/repro-conv-unset
MCDNN_TF32_OVERRIDE=0 python diagnostics/patch_conv.py \
  --input "$inputs" --output results/repro-conv-fp32
env -u MCDNN_TF32_OVERRIDE python diagnostics/patch_conv.py \
  --input "$inputs" --disable-legacy-tf32 --output results/repro-conv-legacy-false
MCDNN_TF32_OVERRIDE=0 python diagnostics/trace_eager.py \
  --checkpoint .cache/dinov3-vits16.pdparams --output results/repro-encoder-fp32
```

输出目录必须不存在。`inputs.npz` 固定保存输入、权重和 bias；[SHA-256 清单](sha256.json) 可核验本诊断的所有原始记录。整网正式比较见[模型结果首页](../../README.md)。

# 五个视觉模型的训练精度核查

**本次在 MetaX C500 上复现了一个确定性问题。** mcDNN 把卷积权重梯度算法 1 报告为确定性，固定输入后却能算出多种结果。直接调用库即可复现。抽查的五个模型各有一个卷积受影响。相对 CPU FP64 的误差仍小，现有证据不足以认定这些卷积算错了梯度公式，也没有复现旧版 grid sync 导致的 NaN。

**同模式重复性与 Dyn/CINN 对齐是两个问题。** 以 StarNet 为例，开启库级确定性后，Dyn、CINN 各自四次重复都逐位一致，两种模式的梯度相对差仍为 5.98e-3。固定 ReLU6 反向分支后，差异才缩小约 63 倍。

[原双平台报告](vision_models_status_2026-12-09.md) · [环境与库指纹](../starnet_s4/results/metax-c500/implementation-audit-2026-12-14/environment.json) · [无需 Paddle 的 C++ 最小复现](../starnet_s4/diagnostics/mcdnn_filter_repro.cc)

## 排查顺序

1. **先核实比较条件。** 对齐初始权重、实际输入、增强、标签、随机掩码、学习率和 Loss 统计方式。以往 [MobileNetV4 跨平台实验](../mobilenetv4_hybrid_large/results/training-alignment-2026-12-11/README.md)发现 Pillow 版本会改变裁剪后的像素。OCR 识别的原始训练还存在批次顺序差异。
2. **区分计算精度和重复性。** `MCDNN_TF32_OVERRIDE=0` 是库级精度设置。历史 DINOv3 首层卷积和 PP-YOLOE 跨端推理分数受它影响。关闭后 FP32 加法顺序仍可能不同。这里另外测试 `MCDNN_USE_DETERMINISTIC_ALGO=1`。
3. **同一模式先做重复，再跨模式比较。** 前者检测同一输入、同一状态下的变化。后者还包含算子分解、融合、归约顺序和分段函数的影响。细微变化可能改变 ReLU6 的局部导数，再被后续优化器更新放大。
4. **用独立参考判断实现问题。** 同一个算子违反确定性声明、输出出现非有限值、或明显偏离参考计算，分别需要不同证据。训练 Loss 超过业务容差只说明轨迹未对齐，不能直接判定单个算子错误。

## 已复现的 mcDNN 确定性问题

C500 使用 MACA 3.8.4，Paddle `3.5.0.dev20261207+68a13f1cb72`，MetaX 插件、libpaddle、libcinnapi 与上轮核查的二进制一致。下表使用同一组 FP32 合成输入，固定 NCHW、FMA 数学模式和 `MCDNN_CONVOLUTION_BWD_FILTER_ALGO_1`。每次把 dW 和工作区清零，设 alpha 为 1、beta 为 0，执行后同步并读取完整结果。只有库级确定性变量不同。

| 库级确定性设置 | v7 返回 determinism | 工作区 | 纯 C++ 后 31 次与首次不同 | 相对首次最大绝对差 |
| --- | ---: | ---: | ---: | ---: |
| [未设置](../starnet_s4/results/metax-c500/implementation-audit-2026-12-14/standalone/default.log) | 1 | 0 | 31/31 | 1.90735e-5 |
| [设为 1](../starnet_s4/results/metax-c500/implementation-audit-2026-12-14/standalone/deterministic.log) | 1 | 11 MiB | 0/31 | 0 |

mcDNN 安装头文件 `mcdnn_ops_infer.h` 第 72–73 行将 1 定义为 `MCDNN_DETERMINISTIC`。因此至少存在查询标记与实际行为不符的问题。仅凭这些结果还不能区分应修正算法选择、算法实现还是查询标记。没有验证库内部使用了哪一种并行归约指令。

本机源码中，MetaX 的 `kernels/gpudnn/conv_grad_kernel_register.cu` 注册 `phi::ConvCudnnGradKernel`。Paddle 的 `paddle/phi/kernels/gpudnn/conv_grad_kernel.cu` 读取 `FLAGS_cudnn_deterministic`，`conv_cudnn_v7.h` 第 415–419 行在确定性分支选算法 1。cu-bridge 将相应调用映射为 `mcdnnConvolutionBackwardFilter`。Paddle 日志也实际记录了 [filter algo 1](../starnet_s4/results/metax-c500/implementation-audit-2026-12-14/conv/standard.log)。独立 C++ 复现绕开了这些上层代码。

五个模型均捕获实际卷积的 X、W、dY。每层单独运行 16 次，默认 dW 都有 16 种结果，开启库级确定性后均为 1 种，两组 dX 均各自稳定。逐元素核对所有 dX 和 dW，dW 相对 CPU FP64 的最大 L2 差不超过 2.94e-6。下表的变化数按四次完整单批反传中，相对第一次出现过变化的参数梯度张量并集计算。

| 模型与完整记录 | 抽查卷积 | Dyn 变化数 | 再开启库级确定性 | 其他定位结果 |
| --- | --- | ---: | ---: | --- |
| [StarNet-S4](../starnet_s4/results/metax-c500/implementation-audit-2026-12-14/README.md) | stages.3.5.g.conv | 74/346 | 0/346 | CINN 也从 74/346 降至 0/346 |
| [PP-OCRv4_server_det](../ppocrv4_server_det/results/metax-c500/implementation-audit-2026-12-14/README.md) | head.cbn_layer.last_1 | 164/267 | 159/267 | 固定最近邻反向后剩 9，再固定池化反向后为 0 |
| [PP-YOLOE_plus-S](../ppyoloe_plus_s/results/metax-c500/implementation-audit-2026-12-14/README.md) | yolo_head.pred_cls.2 | 195/272 | 170/272 | 固定最近邻反向后剩 137，再固定 SPP 反向后为 0 |
| [MobileNetV4_hybrid_large](../mobilenetv4_hybrid_large/results/metax-c500/implementation-audit-2026-12-14/README.md) | blocks.10.key_proj | 424/424 | 424/424 | 同输入的分类头矩阵乘仍有波动 |
| [PP-OCRv4_server_rec](../ppocrv4_server_rec/results/metax-c500/implementation-audit-2026-12-14/README.md) | backbone.stem.1.conv | 224/262 | 219/262 | GTC 分支 Linear 仍有波动 |

临时替换的梯度只用于诊断。没有更改模型仓库、已安装的框架或正式训练参数。五个模型各抽一层，不能将单层结论推广至所有卷积。

## grid reduce 是否仍然异常

所有单批对照都显式关闭 mcDNN TF32、Paddle 的卷积和矩阵乘 TF32，保留 Paddle 确定性卷积设置。CINN 组不加 BN 黑名单。固定模型状态、输入和随机种子，每次恢复 BN 统计量，禁用随机深度和相关 Dropout，不更新参数。OCR 识别使用初始权重和固定回放第 2 批，其余模型用第 1 批。所有主对照均正常退出且观测值有限。

下表用 FP64 计算全部参数梯度拼接后的相对 L2 范数 `‖右 − 左‖₂ / ‖左‖₂`。比较各进程第一次反向结果。最后一列在 Dyn 内把每个图像元素向正无穷移动到下一个可表示的 FP32 数值。这个方向的微扰用于观察敏感性，不能充当容差或认定误差来源。

| 模型 | 协作式启动次数，开 → 关 | Dyn 与 CINN 的 Loss 绝对差 | Dyn 与 CINN 梯度差 | Dyn 与关 grid 的 CINN 梯度差 | CINN 开与关的梯度差 | Dyn 原输入重复 | Dyn 输入扰动 1 ULP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [StarNet-S4](../starnet_s4/results/metax-c500/implementation-audit-2026-12-14/summary.json) | 108 → 0 | 5.722e-6 | 5.980e-3 | 6.077e-3 | 2.838e-3 | 2.852e-7 | 2.019e-3 |
| [PP-OCRv4_server_det](../ppocrv4_server_det/results/metax-c500/implementation-audit-2026-12-14/summary.json) | 40 → 0 | 1.073e-6 | 1.720e-3 | 1.720e-3 | 1.138e-6 | 1.412e-6 | 1.745e-3 |
| [PP-YOLOE_plus-S](../ppyoloe_plus_s/results/metax-c500/implementation-audit-2026-12-14/summary.json) | 156 → 0 | 0 | 3.453e-3 | 3.454e-3 | 3.354e-5 | 8.206e-7 | 6.169e-4 |
| [MobileNetV4_hybrid_large](../mobilenetv4_hybrid_large/results/metax-c500/implementation-audit-2026-12-14/summary.json) | 24 → 0 | 9.537e-7 | 2.834e-5 | 2.839e-5 | 2.610e-5 | 1.004e-6 | 7.201e-5 |
| [PP-OCRv4_server_rec](../ppocrv4_server_rec/results/metax-c500/implementation-audit-2026-12-14/summary.json) | 16 → 0 | 5.722e-6 | 7.158e-5 | 7.158e-5 | 1.589e-7 | 1.938e-7 | 9.238e-5 |

次数来自四次执行的全部 CINN 启动记录。关闭后五个模型的协作式启动均归零，但 Dyn/CINN 梯度差没有明显下降。该对照支持排除 grid reduce 是这五个批次的主要共同原因，仍可能存在特定形状或其他训练阶段的缺陷。

[OCR 识别旧 BN 输入的回放](../ppocrv4_server_rec/results/metax-c500/implementation-audit-2026-12-14/README.md)也检查了实际调度。原 128 通道形状在当前构建下只走普通启动。另取前 16 个通道，确认开关使协作式启动从 6 次变成 0 次，两组输出及三个反向结果均稳定，对 FP64 的最大相对 L2 小于 2e-7。这个子集补充了协作路径验证，未覆盖旧异常的全部触发条件。

## 每个模型还剩什么问题

**StarNet-S4。** 微扰翻转 492 个 ReLU6 导数位置。对实际 CINN 训练图只把 24 层 ReLU6 的局部导数固定成 Dyn 的掩码，[前向 logits 与原 CINN 逐位一致](../starnet_s4/results/metax-c500/implementation-audit-2026-12-14/pinned/pinned.json)，与 Dyn 的梯度差降至 9.475e-5。说明跨过激活边界能放大很小的前向差异。最初的前向差异和剩余梯度差仍未完全归因。

**两个检测模型。** 最近邻上采样和重叠窗口最大池化反向要把多项贡献加到同一位置。固定原生 dY，观察到同一位置会出现不同 dX。CPU 按行优先首个最大值归集池化贡献。以每个位置实际贡献数 n、`u = 2⁻²⁴` 计算保守界 `(n−1)u / (1−(n−1)u) × Σ|贡献|` 并留出极小数余量，本次原生 dX 没有元素超界。[OCR 检测](../ppocrv4_server_det/results/metax-c500/implementation-audit-2026-12-14/with-pool/branch.json)与 [PP-YOLOE](../ppyoloe_plus_s/results/metax-c500/implementation-audit-2026-12-14/with-spp/spp.json) 的结果符合浮点累加顺序变化。PP-YOLOE 同批 Dyn/CINN 总 Loss 相同，但梯度差约为该方向输入微扰的 5.6 倍，模式之间的剩余差异仍需定位。

**MobileNetV4 和 OCR 识别。** 开启库级确定性后，前者的 418 次叶子层调用中只有最后的分类头在相同输入下输出变化。后者第一次变化在第 200 次调用 `head.gtc_head.decoder.0.mlp.fc2`。独立重复 32 次，[MobileNetV4 去掉偏置的矩阵乘](../mobilenetv4_hybrid_large/results/metax-c500/implementation-audit-2026-12-14/linear/linear.json)与 [OCR 的三种 Linear 写法](../ppocrv4_server_rec/results/metax-c500/implementation-audit-2026-12-14/isolated/linear/result.json)均各有 32 种结果。相对 FP64 的最大 L2 差分别小于 1.70e-7 和 7.32e-8。尚无证据表明这些矩阵乘有错误的数学语义，也没有据此认定库承诺它们逐位稳定。

## 独立的进程退出问题

PP-YOLOE 有两次在打印四次计算完成后以 134 退出。只执行 `import paddle` 即可缩小复现范围。相同环境下 [普通导入](../ppyoloe_plus_s/results/metax-c500/implementation-audit-2026-12-14/exit-check/import-normal.log)正常退出，设置 `GLOG_vmodule=custom_device_util=3` 时[导入成功后异常退出](../ppyoloe_plus_s/results/metax-c500/implementation-audit-2026-12-14/exit-check/import-module.log)，日志含 `free(): invalid pointer`。该问题与模型计算可分离，未确定出错的库或具体释放位置。失败记录已隔离，所有主对照都使用退出码为 0 的运行。

## 使用范围

本轮针对 MetaX 做单批诊断和算子回放，没有重跑 A100 或完整收敛曲线。DINOv3 和 YOLO11-cls-n 已通过此前的逐步检查，未列入本轮。建议将 mcDNN 的算法元数据与重复性作为可单独提交的缺陷，排查训练轨迹时把库级确定性作为额外对照。正式性能需要单独测试，不能从这些带探针的运行推算。每个模型的结果页均有复现命令和日志。

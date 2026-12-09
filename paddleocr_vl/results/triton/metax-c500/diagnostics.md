# MetaX 前置诊断记录

这些目录用于解释依赖与 stream 的处理过程，不参与 `runs/` 中三轮正式性能结果的汇总。

| 路径 | 配置与用途 | 结论 |
| --- | --- | --- |
| `attempt-without-torch/`、`driver-without-torch.log` | 安装厂商 Triton 和 Paddle 兼容包后的第一轮尝试，尚未安装配套 torch；该轮主动中断，目录不完整 | 动态图启动 MacaDriver 时缺少 torch；CINN 更早在符号张量的 `.strides` 处失败。不能据此把 MetaX 标为不支持 Triton |
| `torch-probe/` | 安装 `torch==2.10.0+metax3.8.3.1` 后的独立 RoPE Dyn 反向短测，预热 5 次、测量 2 次，尚未绑定 stream | kernel 能运行，但该短测没有保证 Paddle/Triton 的 stream 一致，不用于正式精度或性能结论 |
| `setup/stream-check.log` | 原始 stream 审计 | Paddle stream 非零，PyTorch stream 为 0，`same_stream=false` |
| `stream-probe/` | 显式绑定到 Paddle stream 后的独立 RoPE Dyn 反向短测，预热 5 次、测量 2 次 | 绑定后可以执行；仅作连通性与输出/梯度诊断 |
| `setup/environment.json`、`setup/environment.log` | 正式矩阵结束后重新核验依赖、驱动、stream | target 为 `maca`，`same_stream=true` |

正式测试的 `triton_worker.py` 对每个 MetaX Triton 子进程执行 `torch.cuda.ExternalStream` 绑定，并读回实际 driver stream 断言一致，结果记录在每个 `data/metrics.json` 的 `metax_stream_interop`。没有修改上游模型、旋转公式或 kernel。全部正式组合都使用该版本的 worker；其 SHA256 保存在 `runs/manifest.json`。

本次依赖隔离安装位置为 `/data/ocr-triton-dec09/deps`（Triton/兼容包）与 `/data/ocr-triton-dec09/torch-deps`（torch）。正式运行时两者均加入 `PYTHONPATH`。现在的 `setup_triton.sh` 可将三个依赖一次装入同一个全新目标目录，版本不变。

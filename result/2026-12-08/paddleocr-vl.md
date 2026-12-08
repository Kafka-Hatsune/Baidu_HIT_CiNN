# PaddleOCR-VL 在 MXC500 上的 CINN 反向融合故障

**直接原因**是该版本的 CINN 在为 MetaX 生成反向融合内核时，把两半梯度的读取放到了判断有效分支之前。位于张量边界的线程可能读到输入范围以外。故障运行中的驱动记录了同一个内核引发的 Xnack / ATU 地址转换错误。[原始故障日志](../../paddleocr_vl/results/metax-c500/cinn-train-unrestricted/run.log)

## 从训练日志到编译产物

1. 原始日志第 148 行记录首步 Loss 为 2.3271756。第 155 行由设备驱动给出故障内核名，包含转置、归约、两次切片和拼接。第 158 行开始是 Paddle 在反向执行期间收到的错误，Python 栈落在 `loss.backward()`。诊断以驱动点名的内核为准。日志每 100 步才打印一次 Loss，单凭日志不能确定具体是第几步失败。
2. 在原进程的 29 个编译对象中，只有 `cinn_metax_322019_22.co` 含该完整符号。用相同模型配置在 MXCC 编译该内核之前截取 CINN 输出，再单独离线编译。离线生成的整个编译对象与故障当次的对象经 `cmp` 比较逐字节相同；其中 LLVM bitcode 和 xcore1000 设备代码的 SHA-256 也分别吻合。[内核、源文件行号与哈希](ocr-compiler-evidence.json)
3. 在截获的 CINN 输出中，第 1195、1201 行分别为两个半区累加梯度，两个读取都在半区判断之外。第 1206 行才根据通道落在哪个半区选择结果。首尾位置多执行的读取可越过输入边界，而最终写出时的选择无法保护之前的读操作。故障对象的 LLVM bitcode 也保留了这一顺序。由此可将错误定位到 **MXCC 收到的 CINN 源码**；现有证据尚未区分 CINN 内部具体哪一次调度或循环变换首先丢失了条件。
4. 此运算形态对应文本注意力旋转位置编码（RoPE）的半区运算。固定版本模型的 `rotate_half` 沿最后一维切出两半，一半取负后再拼接，反向要把梯度放回相应半区。测试配置使用 4 个 query head、2 个 KV head、每头 64 维和 5 个文本位置，与该内核的分半及归约形状吻合。[固定版本模型源码](https://github.com/yicycyc/PaddleFormers/blob/37661f1c716bcb98a7163722430210ddb30576a4/paddleformers/transformers/paddleocr_vl/modeling.py#L61)

原始 LLVM 文本保留在 MetaX 的 `/data/four-model-dec08/analysis/ocr-kernel.ll`。截获的 CINN 源码与离线编译对象位于 `/data/four-model-dec08/analysis/current-source-check/` 的 `compiler-input.cu` 和 `offline-check.co`。诊断进程在截获目标后主动停止构图，日志末尾的编译错误记录了此次停止。[编译截取日志](ocr-source-capture.log)

## 排除 slice 后的变化

在本次 MetaX Paddle 构建 `e104051d09` 中，`paddle/cinn/hlir/framework/pir/utils.cc` 的 `IsDeniedInFLAGS` 和 `IsDeniedForCinn` 在选取 CINN 算子时检查去掉方言前缀的算子名。`FLAGS_deny_cinn_ops=slice` 将切片保留在 Paddle 执行路径，改变后续融合边界。复测日志仍有 CINN 编译标记，复测进程生成的 38 个编译对象中已找不到原故障内核。[MetaX 复测日志](../../paddleocr_vl/results/metax-c500/cinn-train/run.log)

| 平台和 CINN 训练设置 | 结果 | 最终 Loss | 训练样本/秒 |
| --- | --- | ---: | ---: |
| MXC500，未排除算子 | 反向执行期间发生设备地址转换错误 | — | — |
| MXC500，排除 `slice` | 完成 505 步 | 0.86066729 | 54.76 |
| A100，未排除算子 | 完成 505 步 | 0.86048675 | 80.40 |
| A100，排除 `slice` | 完成 505 步 | 0.86048675 | 72.04 |

A100 在两种配置下均能训练，统一排除 `slice` 是为了让两平台的对照采用相同的算子选择。四组运行的初始权重和输入哈希一致。最终入口只在 PaddleOCR-VL 的 CINN 训练子进程设置此参数，两平台 CINN 推理均按原融合配置跑通。[A100 未排除算子的结果](../../paddleocr_vl/results/a100/cinn-train-unrestricted/data/metrics.json) · [A100 同设置的结果](../../paddleocr_vl/results/a100/cinn-train/data/metrics.json) · [训练和推理入口](../../benchmarks/transformers/benchmark.sh)

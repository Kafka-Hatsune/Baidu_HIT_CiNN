# PaddleOCR-VL 在 MXC500 上的 CINN 反向融合故障

**直接原因**是该版本的 CINN 在为 MetaX 生成反向融合内核时，把两半梯度的读取放到了判断有效分支之前。位于张量边界的线程可能读到输入范围以外。故障运行中的驱动记录了同一个内核引发的 Xnack / ATU 地址转换错误。[原始故障日志](run.log)

## 从训练日志到编译产物

1. 原始日志第 148 行记录首步 Loss 为 2.3271756。第 155 行由设备驱动给出故障内核名，包含转置、归约、两次切片和拼接。第 158 行开始是 Paddle 在反向执行期间收到的错误，Python 栈落在 `loss.backward()`。诊断以驱动点名的内核为准。日志每 100 步才打印一次 Loss，单凭日志不能确定具体是第几步失败。
2. 在原进程的 29 个编译对象中，只有 `cinn_metax_322019_22.co` 含该完整符号。用相同模型配置在 MXCC 编译该内核之前截取 CINN 输出，再单独离线编译。离线生成的整个编译对象与故障当次的对象经 `cmp` 比较逐字节相同；其中 LLVM bitcode 和 xcore1000 设备代码的 SHA-256 也分别吻合。[内核、源文件行号与哈希](ocr-compiler-evidence.json)
3. 在截获的 CINN 输出中，第 1195、1201 行分别为两个半区累加梯度，两个读取都在半区判断之外。第 1206 行才根据通道落在哪个半区选择结果。首尾位置多执行的读取可越过输入边界，而最终写出时的选择无法保护之前的读操作。故障对象的 LLVM bitcode 也保留了这一顺序。由此将错误定位到 **MXCC 收到的 CINN 源码**。下节的中间表示对照进一步定位到具体融合变换。
4. 此运算形态对应文本注意力旋转位置编码（RoPE）的半区运算。固定版本模型的 `rotate_half` 沿最后一维切出两半，一半取负后再拼接，反向要把梯度放回相应半区。测试配置使用 4 个 query head、2 个 KV head、每头 64 维和 5 个文本位置，与该内核的分半及归约形状吻合。[固定版本模型源码](https://github.com/yicycyc/PaddleFormers/blob/37661f1c716bcb98a7163722430210ddb30576a4/paddleformers/transformers/paddleocr_vl/modeling.py#L61)

原始 LLVM 文本保留在 MetaX 的 `/data/four-model-dec08/analysis/ocr-kernel.ll`。截获的 CINN 源码与离线编译对象位于 `/data/four-model-dec08/analysis/current-source-check/` 的 `compiler-input.cu` 和 `offline-check.co`。诊断进程在截获目标后主动停止构图，日志末尾的编译错误记录了此次停止。[编译截取日志](ocr-source-capture.log)

## 变换位置与修正建议

对同名目标内核的编译期跟踪定位到 `paddle/cinn/hlir/framework/pir/trivial_op_impl.cc` 的 `TransformReduceLoopRange`。函数入口处，下游表达式的两个半区读取分别位于 `select` 的真、假分支里。函数收集上游张量的读取并按每处下标生成新的归约。输出显示，两个带偏移的归约遍历了完整的下游输出域，归约体中的输入读取失去了原分支条件。下游仍对临时结果做选择。错误的执行范围在这次变换输出时已经形成。[融合变换源码](https://github.com/PaddlePaddle/Paddle/blob/2cd86ea55fb1554f2cf24055e7bb86f95d63b748/paddle/cinn/hlir/framework/pir/trivial_op_impl.cc#L332)

MetaX 上的跟踪日志为 `/data/four-model-dec08/analysis/alignment-trace.C0dilH/trace.log`，SHA-256 为 `7aac8063c63d46e709686f435ff232b0edb8afbe1b712f7a935c9fe04baa89b9`。第 25964 行起是输入，第 26037、26074 行起是两段生成的归约，第 26104 行起是替换后的下游表达式。此次在目标内核交给设备编译器前停止。

### 一次调用具体改了哪些循环

原生产者输出 `R[b,h,0,t,c]`。它沿 `r = 0, 1` 对 `X[b,2*h+r,c,t]` 求和，通道 `c` 从 0 到 63。消费者输出 `Y[b,t,k]`，其中 `k` 从 0 到 127，`h = k // 64`，`c = k % 64`。在消费者的表达式里，一处总是需要 `R[...,c]`，另外两处分别在左右半区需要 `R[...,c+32]` 或 `R[...,c-32]`。[原生产者](reduce-range.log#L15) · [原消费者](reduce-range.log#L57)

1. `GetEachTensorLoadExpr` 从消费者中收集对 `R` 的三处读取。返回值包含各自的下标，调用方没有一并取得包围它们的分支条件。[收集读取的实现](https://github.com/PaddlePaddle/Paddle/blob/2cd86ea55fb1554f2cf24055e7bb86f95d63b748/paddle/cinn/hlir/framework/pir/trivial_op_util.cc#L55)
2. 每一处读取各生成一个临时归约。外层改按消费者的输出坐标 `[b,t,k]` 迭代，内层沿用生产者的归约轴 `r` 和初值。函数把该处读取的下标代回生产者的求和式。这次生成的三个临时量形状均为 `[1,5,128]`。在函数一般实现里，普通逐点消费者会先去掉 `fake_reduce_iter_idx` 指定的轴。[构造归约及下标替换](https://github.com/PaddlePaddle/Paddle/blob/2cd86ea55fb1554f2cf24055e7bb86f95d63b748/paddle/cinn/hlir/framework/pir/trivial_op_impl.cc#L348-L385)
3. `ReplaceTarget` 把消费者里原先对 `R` 的三处读取替换成对应临时量的 `[b,t,k]`。两个 `select` 仍在消费者里。此时它们能决定某个临时量是否用于输出，但两个新归约已经各自覆盖了完整的 `k` 域。[替换后的消费者](reduce-range.log#L195)

| 临时归约 | 代回求和式的通道 | 消费者实际需要的通道 | 归约体计算的通道 |
| --- | --- | --- | --- |
| [loopalign_9](reduce-range.log#L98) | `c` | 0…63 | 0…63 |
| [loopalign_10](reduce-range.log#L135) | `c + 32` | 32…63 | 32…95 |
| [loopalign_11](reduce-range.log#L172) | `c - 32` | 0…31 | −32…31 |

这个对照定位到本次变换扩大了读取范围。设备日志定位到了融合内核，但没有把故障精确到上述两条读取中的某一条。

### 最小检查和消融对照

在仓库根目录用 Python 3.9 或更高版本运行下面的命令。脚本读取原日志第 25923 至 26123 行的连续摘录（仅去掉行末空格），用整数枚举各个 `axis.bind`、下标及 `select` 的分支。一次调用就足够检查，无需模型、权重或 GPU。

```sh
cd paddleocr_vl/results/metax-c500/cinn-train-unrestricted
python3 check_reduce_range.py
```

原记录返回 1。`_9` 的域外通道为空，`_10` 为 64…95，`_11` 为 −32…−1，后两段均不在消费者选用的范围内。可以将同格式的单次调用摘录作为脚本参数来检查。三份归约均处于原通道域内时返回 0。目标变换没有出现、算子改名或出现本检查器未实现的语句守卫时，需直接检查对应 IR。[脚本](check_reduce_range.py) · [归档输出](reduce-range-check.log)

另一个两元素对照能在已构建的 Paddle 环境中直接调用 `TransformReduceLoopRange`。原生产者为 `total[i] = sum_r(i + r)`，消费者按 `j` 选择 `total[0]` 或 `total[1]`。当前 MetaX 端的库为两处读取各生成一份遍历两个 `j` 的归约。两个常量下标始终有效，从变换前后 IR 算出的输出都是 `[1,3]`。这解释了只看数值的消融为什么可能观察不到差异。[C++ 用例](probe_reduce_range.cc) · [实测 IR](reduce-probe.log)

在 MetaX 环境中，从本目录运行下列命令可打印该库的变换结果。对修改过的构建可以加 `--cinn-lib /path/to/libcinnapi.so`，使用与该库匹配的构建目录和 Paddle 环境。脚本会核对实际加载的库。这个例子直接调用变换函数，仅修改上层融合策略时，需要看原子图是否仍经过 `RunTmpTransformInstr`。[运行脚本](run_reduce_probe.py) · [调用处](https://github.com/PaddlePaddle/Paddle/blob/2cd86ea55fb1554f2cf24055e7bb86f95d63b748/paddle/cinn/operator_fusion/fusion_tracker/interpreter.cc#L89-L107)

```sh
source /data/env.sh
python run_reduce_probe.py /data/Paddle-Metax/Paddle/build
```

**建议先修融合合法性判断。** 对位于条件分支中的读取，只有能证明它在扩大的迭代域内始终有效，才允许无条件提取归约。无法证明时，在这条生产者与消费者之间拆开融合，让归约在原始有效域计算。若需要保留跨分支融合，则收集读取时携带分支谓词，在新生成的归约体中用它保护实际输入读取。涉及线程间同步的归约还需保持屏障的参与条件一致。

**验收**先在编译器回归测试中检查每个带偏移的读取都受有效域约束，再逐元素比较 eager 和 CINN 的梯度并覆盖两个半区的边界。候选修复通过后，用原始相同权重和输入在两端关闭 `slice` 排除，复跑 505 步，对照 Loss 轨迹、CINN 编译标记和稳态吞吐。以上为修正方案，本次定位尚未包含框架补丁或修后性能数据。

## 排除 slice 后的变化

在本次 MetaX Paddle 构建 `e104051d09` 中，`paddle/cinn/hlir/framework/pir/utils.cc` 的 `IsDeniedInFLAGS` 和 `IsDeniedForCinn` 在选取 CINN 算子时检查去掉方言前缀的算子名。`FLAGS_deny_cinn_ops=slice` 将切片保留在 Paddle 执行路径，改变后续融合边界。复测日志仍有 CINN 编译标记，复测进程生成的 38 个编译对象中已找不到原故障内核。[MetaX 复测日志](../cinn-train/run.log)

| 平台和 CINN 训练设置 | 结果 | 最终 Loss | 训练样本/秒 |
| --- | --- | ---: | ---: |
| MXC500，未排除算子 | 反向执行期间发生设备地址转换错误 | — | — |
| MXC500，排除 `slice` | 完成 505 步 | 0.86066729 | 54.76 |
| A100，未排除算子 | 完成 505 步 | 0.86048675 | 80.40 |
| A100，排除 `slice` | 完成 505 步 | 0.86048675 | 72.04 |

A100 在两种配置下均能训练，统一排除 `slice` 是为了让两平台的对照采用相同的算子选择。四组运行的初始权重和输入哈希一致。最终入口只在 PaddleOCR-VL 的 CINN 训练子进程设置此参数，两平台 CINN 推理均按原融合配置跑通。[A100 未排除算子的结果](../../a100/cinn-train-unrestricted/data/metrics.json) · [A100 同设置的结果](../../a100/cinn-train/data/metrics.json) · [训练和推理入口](../../../run_model_common.sh)

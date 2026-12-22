# 视觉 RoPE 的 Triton 消融

本目录的 `native-rope.patch` 只移除视觉 RoPE 的 Triton 导入和分派装饰器。消融固定同一份 PaddleFormers `37661f1c716bcb98a7163722430210ddb30576a4`：`native` 在临时源码副本应用补丁，`triton` 保留上游源码，并要求其 Triton 可用性检查返回 true。不会把回退到原生 Paddle 的运行计为 Triton 成功。模型、权重初始化和数据生成复用本目录的 `run_model.py`。

固定版本的 `paddleocr_vl/modeling.py`、`triton_kernels/rope_triton.py`、`utils/tools.py` 和模型测试配置文件，与官方 PaddleFormers `bcbe98573ee2286480ab9b422f10a300d2f76bb0` 中的对应文件逐字节相同；URL 和 SHA256 见 [source-audit.json](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/paddleocr_vl/results/triton/source-audit.json)。这不表示两份仓库的所有文件相同。

## 复现

先加载平台环境：MetaX 为 `source /data/env.sh`，A100 为 `source /work/env.sh`。下面的依赖安装只写入指定的全新目录，不替换现有 Paddle 环境。MetaX 使用厂商 Triton `3.6.0+metax3.8.3.1`，A100 使用 PyPI Triton `3.6.0`，两端 Paddle 兼容包为 `use-triton-in-paddle==0.1.0`。MetaX 额外安装官方 `torch==2.10.0+metax3.8.3.1`，用于厂商 Triton 驱动的设备接口；模型及其张量计算仍使用 Paddle。

```bash
cd paddleocr_vl
# 平台为 a100 或 metax-c500；依赖目标目录必须尚不存在。
./setup_triton.sh a100 /absolute/ocr-triton-deps /absolute/setup-logs
export PYTHONPATH=/absolute/ocr-triton-deps${PYTHONPATH:+:$PYTHONPATH}
export PADDLEFORMERS_DIR=/absolute/pinned-PaddleFormers
export CUDA_VISIBLE_DEVICES=5
./run_triton_ablation.sh --platform a100 --repeats 3
python compare_triton.py results/triton/a100/runs --output results/triton/a100/comparison.json
```

MetaX 对应命令为：

```bash
source /data/env.sh
cd /data/Baidu_HIT_CiNN/paddleocr_vl
./setup_triton.sh metax-c500 /absolute/ocr-triton-deps /absolute/setup-logs
export PYTHONPATH=/absolute/ocr-triton-deps${PYTHONPATH:+:$PYTHONPATH}
export PADDLEFORMERS_DIR=/absolute/pinned-PaddleFormers
export CUDA_VISIBLE_DEVICES=0
./run_triton_ablation.sh --platform metax-c500 --repeats 3
python compare_triton.py results/triton/metax-c500/runs --output results/triton/metax-c500/comparison.json
```

输出目录默认是 `results/triton/<平台>/runs`，必须尚不存在。重跑时用 `--output` 指定新目录。单独检查算子或模型用 `--scope rope` / `--scope model`。短测可用 `--repeats 1 --train-iterations 2 --infer-iterations 2`，短测不能替代正式性能数据。

`use-triton-in-paddle` 会修改安装目录中的 Triton Python 驱动文件。入口先在独立进程执行这一初始化，然后启动测试子进程，避免已导入的旧驱动模块仍留在内存中。所有依赖应安装在消融专用目录。

MetaX 的 `MacaDriver` 通过 PyTorch 查询当前 stream，而本机 Paddle 默认使用另一条 stream。测试端在首次调用前用 `torch.cuda.ExternalStream` 将 Triton 驱动绑定到 Paddle 当前 stream，并读回断言两者一致；每次运行保存原 stream、实际 stream 和 Triton target。这段适配只位于测试脚本中，不修改模型、Triton kernel 或已安装框架。A100 不安装 PyTorch，直接使用官方 Paddle 兼容包提供的 Paddle stream。归档的 A100 实测 worker 在 [results/triton/a100/setup/triton_worker_measured.py](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/paddleocr_vl/results/triton/a100/setup/triton_worker_measured.py)，其哈希与运行 manifest 相符；它与当前 worker 的差别仅为后来加入的 MetaX stream 适配分支。

可用 `python check_triton_environment.py --output /absolute/environment.json` 单独检查驱动和实际 stream；MetaX 加 `--align-metax-stream` 验证绑定后的状态。该检查会初始化设备，应在模型测试空闲时执行。

两平台归档齐全后，在仓库根目录重算：

```bash
python paddleocr_vl/compare_triton.py \
  paddleocr_vl/results/triton/a100/runs \
  paddleocr_vl/results/triton/metax-c500/runs \
  --output paddleocr_vl/results/triton/comparison.json
```

## 测试口径

每个可运行组合重复三次，每次启动全新 Python 进程；第二轮反转组合顺序。原样失败的组合记录完整异常后不反复重试。四个组合是原生 Paddle/Triton × eager/CINN，每个组合均检查推理和反向。

- `rope`：独立视觉 RoPE，FP32，Q/K 为 `[1,4,4,36]`，cos/sin 为 `[4,18]`，对应当前 tiny 模型的视觉注意力形状。反向使用固定随机上游梯度，保存完整 Q/K 输入梯度；没有优化器。这项测量的是包含 Python 调度的同步调用耗时，不是纯 GPU kernel 时间。
- `model`：原有两层视觉 encoder、两层文本 decoder、词表 256、batch 1、28×28 七段数字图样。CINN 编译所有视觉与文本 block，计时覆盖完整模型前向；训练另包括交叉熵、反向、AdamW 更新和清梯度。此 tiny 合成用例不衡量预训练 OCR 任务准确率。
- 固定种子 `20260922`，初始化权重和输入保存哈希。训练预热 5 步、测量 500 步，共 505 步；推理预热 10 次、测量 200 次。每次前后设备同步，首次编译和首次输出/梯度复制属于预热，不进入稳态数据。
- 两平台关闭 TF32，显式读回 `FLAGS_cublas_allow_tf32` 和 `FLAGS_cudnn_allow_tf32`；设置 `MCDNN_TF32_OVERRIDE=0`、`OMP_NUM_THREADS=1`。每个子进程记录 CPU governor、GPU 运行前后状态和实际环境。
- CINN 训练统一 `FLAGS_deny_cinn_ops=slice`，推理为空。这保持此前文本 RoPE 故障的规避配置一致，避免把文本侧融合变化混入视觉 Triton 消融。独立 `rope` 反向也沿用此开关，因此该项不代表允许 `slice` 融合时的最优 CINN 性能。保留原有 block 转图边界，没有新增 eager 回退或更换 Triton kernel。

## 归档与证据

完整报告及数值见 [results/triton/README.md](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/paddleocr_vl/results/triton/README.md)。每个子进程包含：

- `run.log`：完整初始化、编译、逐步耗时/Loss 和异常堆栈。
- `launch.json`、`status.json`：实际命令、退出码、CINN 编译标记、运行前后 GPU 状态。
- `data/run.json`：框架版本、源码哈希、设备、随机种子、初始权重与输入哈希及有效开关。
- 成功时的 `data/metrics.json`：全部稳态耗时和全部训练 Loss；`first_outputs.npz` / `last_outputs.npz` 保存完整输出。训练还保存 `first_gradients.npz`：算子用例为完整 Q/K 输入梯度，模型用例为两层视觉注意力的全部 Q/K 投影权重和偏置梯度。
- Triton 成功时保存 `_rotary_kernel` 编译产物列表及 kernel JSON 元数据。独立缓存中必须出现该 kernel，且同步执行成功，才接受结果。CINN 成功还必须有编译标记。
- 失败时的 `data/failure.json`：失败阶段、异常类型、消息和完整堆栈。失败项没有性能提升数值。

比较脚本验证归档完整性、输入/权重/版本与测量长度，重算每进程中位数和三轮中位数；逐张量报告最大绝对误差、相对 L2 误差、`rtol=1e-5, atol=1e-6` 的检查结果和超差元素数，并比较完整 Loss 轨迹。跨平台逐轮比较相同组合；两平台 Paddle 构建不同，结果包含框架版本差异。脚本遇到缺失或无效数据会报错；数值超差会写入 JSON，不会把报告生成成功等同于精度全部通过。提升比例定义为 `(关闭 Triton 耗时 / 开启 Triton 耗时 - 1) × 100%`。

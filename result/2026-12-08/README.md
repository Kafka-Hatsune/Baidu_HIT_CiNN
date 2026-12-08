# 四个 PaddleFormers 模型的 MetaX / A100 测试

本次比较覆盖 4 个模型 × 2 个平台 × 2 种执行模式 × 训练及推理，共 32 组。两端采用相同 tiny 配置、初始权重和输入。报告记录的吞吐和延迟来自完整计时运行。另行保留的 3 步入口检查只用于验证最终脚本设置。

| 模型 | MXC500 原始数据 | A100 原始数据 |
| --- | --- | --- |
| Llama 4 | [MetaX](../../llama4/results/metax-c500) | [A100](../../llama4/results/a100) |
| MiniCPM3 | [MetaX](../../minicpm3/results/metax-c500) | [A100](../../minicpm3/results/a100) |
| Llama Guard 4 | [MetaX](../../llama_guard4/results/metax-c500) | [A100](../../llama_guard4/results/a100) |
| PaddleOCR-VL | [MetaX](../../paddleocr_vl/results/metax-c500) | [A100](../../paddleocr_vl/results/a100) |

每个平台目录下的 `{dynamic,cinn}-{train,infer}/run.log` 为当次进程日志。`data/run.json` 记录设备、Paddle 版本、权重与输入的 SHA-256。`data/metrics.json` 含每步 Loss 或推理统计以及每次同步计时；推理的 `data/logits.npy` 保存完整 FP32 输出。`complete` 标记成功结束的进程。各模式的推理均从共同初始权重运行。

PaddleOCR-VL 的 `cinn-train` 采用两端一致的 `FLAGS_deny_cinn_ops=slice`。`cinn-train-unrestricted` 保存未排除算子的对照，MetaX 目录保留失败时已有的日志和元数据，A100 目录保留成功运行的全量结果。正式训练使用的早期脚本尚未写入该环境字段，`entry-check` 保留最终脚本在两平台读回的实际训练与推理设置。[故障分析](paddleocr-vl.md)

## 复现和核验

在有对应 GPU 的机器上加载原测试环境。MetaX 使用 `source /data/env.sh`，A100 使用 `source /work/env.sh`。在固定版本的 PaddleFormers 源码环境下，从本仓根目录运行以下命令。A100 原测试使用物理卡 5，复测时可用 `GPU_ID` 选卡。

```bash
git clone https://github.com/yicycyc/PaddleFormers.git /path/to/PaddleFormers
git -C /path/to/PaddleFormers checkout 37661f1c716bcb98a7163722430210ddb30576a4
export PADDLEFORMERS_DIR=/path/to/PaddleFormers
run_root=$(mktemp -d)
for model in llama4 minicpm3 llama_guard4 paddleocr_vl; do
    export RESULTS_DIR="$run_root/$model"
    "./$model/benchmark.sh" dynamic
    "./$model/benchmark.sh" cinn
    python benchmarks/transformers/compare.py "$RESULTS_DIR"
done
```

仅核验已归档的数据需要 Python 3 和 NumPy。在仓库根目录运行 `python result/2026-12-08/verify.py` 即可从原始数组与轨迹重算两端对照，并检查四组跨平台 Loss 相对误差。单个模型也可以直接比较，例如 `python benchmarks/transformers/compare.py paddleocr_vl/results/metax-c500 paddleocr_vl/results/a100`。[完整对齐结果](alignment.json) · [计时、训练和编译范围](../../benchmarks/transformers/README.md)

# EarthFormer CuboidTransformer CINN 复现（PaddleScience case）

> 历史记录见 [results 分支](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/earthformer/results)。文中读取历史 `results/` 的命令请在该分支的模型目录执行。

单卡、FP32、关闭 TF32。模型和合成批次的定义来自 `$PADDLE_PSCI_DIR/test/cinn/cases/earthformer.py`（上游 CINN 测试套件
用例），本目录只负责两种执行方式、固定权重/输入和结果记录：

- dynamic：动态图前向（`no_grad`）；
- cinn：`paddle.jit.to_static(net, input_spec=..., full_graph=True, backend="CINN")`。

用例是 ENSO 预训练配置里的 `CuboidTransformer`（`examples/earthformer/conf/earthformer_enso_pretrain.yaml`
的 `MODEL` 段，保留 `checkpoint_level=2` 重算），批次为合成的
`sst_data [16,12,24,48,1]` 与 `sst_target [16,14,24,48,1]`，输出 2 个张量。

## 环境

- `source /data/env.sh`（metax conda）。
- Paddle `3.5.0.dev20260516`，`is_compiled_with_cinn() == True`。
- `export PADDLE_PSCI_DIR=/path/to/PaddleScience`，checkout `paddlescience.commit`（`34819214`），入口校验 HEAD。
- 设备自动选择：CUDA → `gpu:0`，否则 `metax_gpu:0`；`PADDLE_DEVICE` 可强制。
- 用例在静态图下会清空 `compute_cuboid_*_attention_mask` 的 `lru_cache`（缓存的 Tensor 在 to_static 下会跨
  程序泄漏）；这是用例内的必要处理，不要移除。

## 权重与输入

两端的 Paddle 构建曾在相同 CPU 种子下生成不同的海温序列。Shell 入口默认按需下载[固定输入](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/earthformer/data)，校验字节数和 SHA-256。推理取 `inputs.npz`，训练取 `batch.npz` 和 `batch.json`，二者的 `sst_data` 逐元素一致。该输入按种子 `20261119` 从上游用例重新生成，与历史 C500 输入一致。可用 `python3 prepare_inputs.py` 预取，`python3 prepare_inputs.py --check` 离线复核。

显式设置的 `INPUTS_NPZ` 或 `BATCH_NPZ` 优先，其次是同一结果目录内已有的 dynamic 输入。使用 `EARTHFORMER_INPUT_MODE=generate` 可沿用原始 CPU 合成逻辑，无需下载。重测不同来源时请使用独立的 `RESULTS_DIR`。

模型仍在 CPU 上按种子初始化，未提供权重时 dynamic 将 `init.pdparams` 写入结果目录，CINN 自动复用。跨 Paddle 构建对比请用 `CHECKPOINT_DIR` 共享同一份 `init.pdparams`，并核对 `weights_sha256` 和 `inputs_sha256`。

## 运行

```bash
source /data/env.sh
export PADDLE_PSCI_DIR=/data/PaddleScience
cd /data/Baidu_HIT_CiNN/earthformer
./run_model.sh        # dynamic
./run_model_cinn.sh   # cinn
# 可选：RESULTS_DIR=results/run2 ITERS=20 WARMUP=5 GPU_ID=0 PADDLE_DEVICE=gpu:0
```

默认 `iters=20`（该模型单步约百毫秒）。产物：`results/<mode>-infer/`、`results/comparison.json`；
不覆盖已有结果目录。

## 测量与验证

- warmup 5、计时 20 次，run 前后 `paddle.device.synchronize()`。
- CINN 生效判定：日志必须出现 `Compiling subgraph with CINN backend`，否则退出码 4。
- 数值比对：2 个输出张量逐个比较，最大绝对差 ≤ 2e-3（输出量级约 15，实测相对误差 ~6e-5）。

2026-11-20 单次短测（metax_gpu:0，powersave）：dynamic 114.313 ms，cinn 46.382 ms（**CINN 快 146.5%**，约 2.5×），
`max_abs_diff = 9.03e-4`，比对 PASS；`weights_sha256` / `inputs_sha256` 一致。

2026-12-03 重测（metax_gpu:0，CPU `performance` 调频，Paddle `3.5.0.dev20261127+a5742fbc676`，PR #80025 之前 `develop`，5 warmup + 50 iters）：
dynamic 72.173 ms，cinn 45.416 ms（**CINN 快 1.59×**），`max_abs_diff = 9.03e-4`，比对 **PASS**；
`weights_sha256` / `inputs_sha256` 一致。

训练（`train.sh`，复用上游 case 的 `compute_loss`，默认 `WARMUP=5`、`ITERS=500`，总步数 505）：

```bash
./train.sh              # dynamic
MODE=cinn ./train.sh    # CINN；自动复用 dynamic-train 的 init.pdparams 与 batch.npz
```

产物 `results/{dynamic,cinn}-train/`（`train.json`、`losses.npz`、`init.pdparams`、`batch.npz`、`final.pdparams`），
`results/comparison-train.json` 按 400-500 窗口、tol 1e-2、最多 10 个离群步判定。跨平台用
`CHECKPOINT_DIR` + `BATCH_NPZ` 复用另一端的权重/批次，`train.json` 的 `init_weights_sha256`、`batch_sha256`
用于核对。该 case 单步较慢，跑满 505 步约需数分钟。

2026-11-20 实测（metax_gpu:0，默认 5/500，共 505 步，powersave）：dynamic 399.68 ms/step，CINN 173.15 ms/step（2.31×）；
首步 loss 差 0.0，400-500 窗口最大差 1.28e-1（loss > 1 时按相对差）、均值 1.13e-2、9 个离群步 → **PASS**，
但离 10 个离群步的上限很近；关掉 CINN 或换随机种子时需要重新确认。

2026-12-03 重测（metax_gpu:0，默认 5/500，共 505 步，CPU `performance` 调频）：dynamic 311.32 ms/step（中位数 311.32 ms），
CINN 170.74 ms/step（中位数 171.09 ms，**1.82×**）；首步 loss 差 0.0，末步 loss 差 1.04e-4，
400-500 窗口最大差 2.49e-1、均值 1.26e-2、9 个离群步 → **PASS**。

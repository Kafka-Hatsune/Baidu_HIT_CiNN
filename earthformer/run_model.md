# EarthFormer CuboidTransformer 训推对照

本目录使用 PaddleScience 的 [EarthFormer ENSO 用例](https://github.com/PaddlePaddle/PaddleScience/blob/348192149ae9604e580c8b065cba21139f297453/test/cinn/cases/earthformer.py)。固定合成批次，单卡 FP32，保留 `checkpoint_level=2` 的重算。动态图与 CINN 使用相同模型和损失函数。CINN 通过 `paddle.jit.to_static(..., full_graph=True, backend="CINN")` 编译。

- [跨平台精度与 MetaX C500 性能复测](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/earthformer/results/numpy-20261222.md)
- [全部历史结果](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/earthformer/results) 和 [旧版 Paddle 初始化的测量说明](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/e9cf6abf45e72a6a6da44e36db0571427c9a729d/earthformer/run_model.md)

## 运行

在已安装 PaddleScience 依赖、支持 CINN 的 Paddle 环境中，从本目录运行。入口会检查上游仓库 HEAD 是否与 [paddlescience.commit](paddlescience.commit) 相符。请使用新的 `RESULTS_DIR`，脚本会拒绝覆盖已有运行。

```bash
export PADDLE_PSCI_DIR=/path/to/PaddleScience
export RESULTS_DIR="$PWD/results/numpy-run"
export GPU_ID=0
unset CHECKPOINT_DIR INPUTS_NPZ BATCH_NPZ EARTHFORMER_INPUT_MODE
python check_initialization.py               # CPU 自检
python prepare_inputs.py                     # 可省略，运行入口按需补齐
python prepare_inputs.py --check
WARMUP=5 ITERS=50 ./run_model.sh
WARMUP=5 ITERS=50 ./run_model_cinn.sh
WARMUP=5 ITERS=500 MODE=dynamic ./train.sh
WARMUP=5 ITERS=500 MODE=cinn ./train.sh
```

设备默认优先选 CUDA，再选首个自定义设备。可用 `PADDLE_DEVICE=gpu:0` 或 `PADDLE_DEVICE=metax_gpu:0` 指定逻辑卡。A100 只提供数值参考，性能评估使用 MetaX C500 上的动态图和 CINN。环境变量见上面的复测记录。离线机器可先在联网端预取 `data/`，也可以把 `CINN_INPUT_ROOT` 指向 `results` 工作树的绝对路径。

## 权重如何初始化

[初始化函数](numpy_init.py) 在 CPU 建模后、迁移到设备前运行。每个进程创建独立的 `np.random.RandomState(20261119)`，按完整参数名排序，采样后写入 FP32 参数。它保留上游构造的索引等 buffer 和参数的梯度属性。层类型或卷积路径无法匹配时直接报错。

下表对应固定配置的 166 个参数张量。依据是 [上游初始化逻辑](https://github.com/PaddlePaddle/PaddleScience/blob/348192149ae9604e580c8b065cba21139f297453/ppsci/arch/cuboid_transformer_utils.py#L146-L197) 和 [fan 计算](https://github.com/PaddlePaddle/PaddleScience/blob/348192149ae9604e580c8b065cba21139f297453/ppsci/utils/initializer.py#L239-L269)。表中 `K` 为卷积核面积。

| 参数 | 张量数 | 初始化 |
| --- | ---: | --- |
| Linear 权重 | 50 | 零均值正态，标准差 `1 / sqrt(shape[1])`。沿用上游 `reverse=False` |
| 首尾 `conv_block` 的卷积权重 | 3 | 保留 Paddle 默认零均值正态，标准差 `sqrt(2 / (in_channels * K))` |
| 两处上采样卷积权重 | 2 | Kaiming 正态，`fan_out`，标准差 `sqrt(2 / ((1 + 0.1²) * out_channels * K))` |
| 6 个 Embedding 和 11 个相对位置偏置表 | 17 | 截断正态，均值 0、标准差 0.02，绝对边界 `[-2, 2]`，越界重采 |
| 各层 bias 及 LayerNorm 权重 | 91 | 全 0，包括上游显式清零的 LayerNorm 缩放参数 |
| GroupNorm 权重 | 3 | 全 1 |

`check_initialization.py` 检查各规则的张量数、有限值、偏置和 buffer。更换建模用的随机种子后，同一 NumPy 初始化种子必须产生相同的完整状态摘要。更换 NumPy 种子则摘要必须改变。此次修改保留各层分布，具体抽样值会与旧 Paddle 初始化不同。

默认不读写 `init.pdparams`，可以先单独运行 CINN。只有显式指定 `CHECKPOINT_DIR` 才会加载其中的 `init.pdparams`，用于复放历史权重。推理记录 `weights_sha256`，训练记录 `init_weights_sha256`，两者均按名称排序后计算完整 `state_dict` 的摘要。

## 海温输入和标签

默认使用[固定快照](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/63bf67f7bd28003416269598f219de9883ea56b3/earthformer/data)，入口按 [asset_manifest.json](asset_manifest.json) 校验大小及 SHA-256。这些张量来自种子为 `20261119` 的 PaddleScience CPU 用例。推理和训练读取相同的 `sst_data [16,12,24,48,1]`。训练还读取 `sst_target [16,14,24,48,1]` 及梯度开关。

`INPUTS_NPZ` 或 `BATCH_NPZ` 优先，其次是同一目录中 dynamic 保存的输入。自带训练批次时须同时提供同名的 `.json`。在新目录下设置 `EARTHFORMER_INPUT_MODE=generate` 可调用上游 Paddle `build_batch()` 生成数据。不同 Paddle 构建的 CPU 随机数可能不同，跨平台比较建议保留默认快照。

## 计时和验收

- 推理在 `eval` 和 `no_grad` 下执行。单独记录首次调用，另预热 5 次，再对 50 次前向整体同步计时，报告平均每批毫秒数。两个输出分别按最大绝对误差 ≤ `0.002` 验收。[上游模型](https://github.com/PaddlePaddle/PaddleScience/blob/348192149ae9604e580c8b065cba21139f297453/ppsci/arch/cuboid_transformer.py#L958) 以 `sst_target` 和 `nino_target` 两个名字返回同一个张量。
- 训练采用 Adam，学习率 `1e-4`，关闭 dropout。上游用例对 `sst_target` 计算 MSE。每步包括前向、反向、更新、清梯度和设备同步。共 505 步，前 5 步只排除在稳态计时之外。按从 1 开始的第 400–500 步计算 `abs(A-B) / max(1, abs(A))`，超过 `0.01` 的步数最多允许 10 个。阈值见 [model_spec.json](model_spec.json)。
- 每个 CINN 日志都必须出现 `Compiling subgraph with CINN backend`。两种模式均完成后，入口调用 [compare.py](compare.py) 写入 `comparison.json` 或 `comparison-train.json`。
- 推理目录保存 `inference.json`、输入与输出。训练目录保存 `train.json`、批次和 `losses.npz` 中的逐步 `loss`、`step_ms`。训练结束另存本地 `final.pdparams`，归档时排除权重。

## 跨平台复核

将两台机器的 `RESULTS_DIR` 分别传给 [verify_runs.py](verify_runs.py)。只需要 Python 和 NumPy。以下命令从 `main` 的 `earthformer/` 目录读取同级 `results` 工作树中的本次归档。

```bash
archive=../../Baidu_HIT_CiNN-results/earthformer/results
python verify_runs.py \
  --a100 "$archive/a100/numpy-20261222" \
  --c500 "$archive/metax-c500/numpy-20261222" \
  --report "$PWD/results/cross.json"
```

复核会检查初始化、输入、编译日志和逐步训练记录，并调用原有比较器对四组结果做六种两两比较，覆盖同卡、同模式跨卡及交叉模式。推理输出和训练标签重算的 FP64 MSE 与首步 loss 的绝对差仅用于诊断。精度沿用原有验收阈值，允许阈值内的小幅浮点偏差。

性能部分只校验和汇总 MetaX 的首次调用、稳态耗时及加速比。A100 已有可比的输出和完整 loss 序列时，可直接复用其数值参考，复核不要求 A100 计时字段。历史 Paddle 生成权重的结果仍可用 `compare.py` 单独复查。

# EarthFormer 初始状态

默认在 CPU 上按 `model_spec.json` 的种子初始化模型。不同 Paddle 构建的初始参数可能有差异。跨平台比较时，将同一份 `init.pdparams` 放在由 `CHECKPOINT_DIR` 指定的目录内。未指定时，CINN 优先复用同目录下 dynamic 导出的参数。

推理和训练的合成批次默认从固定快照下载。可通过 `INPUTS_NPZ`、`BATCH_NPZ` 指定自己的输入，或设置 `EARTHFORMER_INPUT_MODE=generate` 使用当前 Paddle 在 CPU 生成。训练批次的同名 `.json` 文件须与 `.npz` 一起提供。详见[运行说明](../run_model.md)。

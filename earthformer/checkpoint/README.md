# EarthFormer 初始状态

默认使用 [NumPy 按层初始化](../numpy_init.py)。每个训练和推理进程按 `model_spec.json` 的种子独立生成参数。无需准备、传输或保存 `init.pdparams`，已有的 dynamic 运行目录中的权重文件也不会被自动读取。

复放历史实验时，可以显式设置 `CHECKPOINT_DIR`，在该目录中提供 `init.pdparams`。该选项会覆盖 NumPy 初始化，文件缺失时退出。训练结果目录内的 `final.pdparams` 只保存训练结束时的状态。

推理和训练的合成批次默认从固定快照下载。可通过 `INPUTS_NPZ`、`BATCH_NPZ` 指定自己的输入，或设置 `EARTHFORMER_INPUT_MODE=generate` 使用当前 Paddle 在 CPU 生成。训练批次的同名 `.json` 文件须与 `.npz` 一起提供。详见[运行说明](../run_model.md)。

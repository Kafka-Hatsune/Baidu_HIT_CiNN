# EarthFormer 合成输入

这些文件由 [PaddleScience 的 EarthFormer 用例](https://github.com/PaddlePaddle/PaddleScience/blob/348192149ae9604e580c8b065cba21139f297453/test/cinn/cases/earthformer.py) 在 CPU 重新生成。使用 Paddle `3.5.0.dev20261207+68a13f1cb72`，先以种子 `20261119` 构建模型，再调用 `build_batch()`。不包含训练后的模型参数。

- `inputs.npz` 含 `sst_data`，形状为 `[16,12,24,48,1]`。
- `batch.npz` 含相同的 `inputs/sst_data` 和 `labels/sst_target`，后者形状为 `[16,14,24,48,1]`。
- `batch.json` 保存训练张量的梯度开关。

推理输入张量的 SHA-256 与[历史 C500 记录](../results/metax-c500/dynamic-infer/inference.json)一致。训练文件的 SHA-256 与[历史 C500 记录](../results/metax-c500/dynamic-train/train.json)一致。两端加载这些文件可避免不同 Paddle 构建的随机数差异。当前 `main` 在各端用固定种子的 NumPy 独立初始化模型，可核对推理的 `weights_sha256` 和训练的 `init_weights_sha256`，无需共享 `init.pdparams`。

归档分支保留的是旧运行脚本，使用新下载入口请看 [main 的运行说明](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/earthformer/run_model.md)。

# 关闭 mcDNN TF32 的 CINN 首次运行：临时盘不足

这次运行完成 450/500 个优化器更新，已记录的 450 条 Loss 全部有限。在第 9 个 epoch 保存优化器 checkpoint 时，`paddle.save(optimizer.state_dict(), ...)` 的 `pickle.dump` 抛出 `OSError: [Errno 28] No space left on device`，入口返回码为 1。

这是保存文件阶段的存储错误，不计作模型数值失败，也不将这段前缀填入四组完整训练结果。此处保留原始 [console.log](console.log)、[train.log](train.log)、[train.json](train.json)、[launch.json](launch.json)、[losses.npz](losses.npz) 及 `audit/` 输入与参数记录。

临时盘约 30 GiB；每组原生 OCR 训练保存所有 epoch、latest、best 及导出模型，单组约占 5.5 GiB。已清理完成运行和本次失败运行的冗余 `iter_epoch_*` 目录，保留日志、观测数据及 latest/best 目录。[清理范围记录](../../storage-cleanup.json)

补跑沿用原模型、数据、seed、学习率、TF32 开关与精度探针，从初始权重开始，不从 450 步续训。运行入口支持只补一项，且拒绝覆盖已有输出：

```bash
source /data/env.sh
python diagnostics/run_tf32_training.py --output /path/with/free/space/ocr-tf32-retry \
    --setting off --mode cinn
```

建议完整四组保留至少 28 GiB 可用空间，单项补跑保留至少 7 GiB；其他同时存在的模型产物另计。

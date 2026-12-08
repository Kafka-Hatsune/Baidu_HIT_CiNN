# YOLO11 分类损失的独立对照

这是定位实验，不是训练性能结果。输入从固定 YOLO11-n 的第一批真实 COCO 图像前向中捕获：logits 和 TaskAlignedAssigner 产生的 soft labels，形状均为 `[4,8400,80]`。捕获时使用 `a90a94c` 的模型入口；原始捕获脚本与日志记录使用的 Paddle 版本和输入哈希。原始 detector 前向尚采用 MetaX 默认数学开关。

`bce-inputs.npz` 保存实际输入；`report.json` 保存逐元素 BCE、BCE 求和及各自梯度对照。重复 10 次的前向结果稳定，梯度全部有限。原生 / CINN 的总和为 299.55303955 / 299.55285645；与 double 参考的逐元素最大差均小于 4e-7，梯度最大差均小于 6e-8。

这排除了在该输入上“独立 BCE 前向或反向自身会产生 NaN”的判断，**没有排除完整训练图的融合、内存或其他反向路径问题**，也不能作为完整 YOLO11 训练精度通过的依据。

从保存的同一输入复现，无需重新生成 detector logits：

```bash
cd yolo11_det
source /data/env.sh
python diagnostics/capture_bce.py --model-dir "$PWD" \
  --inputs results/metax-c500/bce-isolation/bce-inputs.npz \
  --output /tmp/yolo11-bce-replay
```

重新捕获则改用 `--checkpoint`，并设置已通过 `prepare_assets.py` 核验的 `PADDLEYOLO_DIR`。当前入口已修正 TF32 开关，因此新捕获的 logits 不保证与旧默认数学开关一致；独立对照请优先使用已归档的输入。

当前仓库的 `--inputs` 复现入口已实际执行成功：[FP32 重放日志](replay-fp32/run.log) / [重放报告](replay-fp32/report.json)。重放使用归档的同一组输入，返回码为 0，四组 BCE 前向/梯度和 10 次重复均完成。

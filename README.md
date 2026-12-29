# A100 与 MetaX C500 模型测试结果

本次归档覆盖 14 个模型、168 次运行。每个模型有三组记录，每组都包含**动态图训练、CINN 训练、动态图推理、CINN 推理**。下表的 4/4 表示四份结果都已归档，精度是否通过单独标明。

- [全部运行记录](reports/runs.csv)列出每次运行的版本、UTC 时间、退出码、配置、数值、日志和结果文件路径，以及文件的 SHA-256。
- [精度与性能汇总](reports/summary.csv)按模型列出验收指标。训练精度通过 11 个，推理精度通过 14 个。
- [C500 性能明细](reports/performance-20261225.csv)给出两种模式下的训练和推理耗时、性能提升及目录。

C500 的 112 份记录均来自 [20261225 版 wheel](https://github.com/Kafka-Hatsune/Paddle-Metax/releases/tag/metax-c500-cinn-20261225) 的完整回归，测试脚本为 [26bb3b9](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/26bb3b9baacb7d197667f3025198fc3bbd102e62)。A100 的 56 份记录是该轮使用的配套参考，实际运行日期为 2026 年 12 月 9、20、22 和 23 日。同一模型同一任务在三组中的输入与初始权重校验值一致。

## 模型目录

点击 4/4 查看对应的日志和输出。性能提升按 C500 默认配置计算。

| 模型 | A100 参考 | C500 精度 | C500 性能 | 训练误差 | 训练精度 | 推理最大绝对差 | 训练提升 | 推理提升 |
| --- | :---: | :---: | :---: | ---: | :---: | ---: | ---: | ---: |
| DINOv3 (encoder) | [4/4](dinov3_encoder/results/a100/reference/) | [4/4](dinov3_encoder/results/metax-c500/accuracy-20261225/) | [4/4](dinov3_encoder/results/metax-c500/performance-20261225/) | 0.00082222 | 通过 | 6.9737E-06 | 109.93% | 304.84% |
| YOLOv11 | [4/4](yolo11/results/a100/reference/) | [4/4](yolo11/results/metax-c500/accuracy-20261225/) | [4/4](yolo11/results/metax-c500/performance-20261225/) | 7.0449E-09 | 通过 | 1.2398E-05 | 49.67% | 83.42% |
| StarNet-S4 | [4/4](starnet_s4/results/a100/reference/) | [4/4](starnet_s4/results/metax-c500/accuracy-20261225/) | [4/4](starnet_s4/results/metax-c500/performance-20261225/) | 0.00645668 | 通过 | 3.7253E-08 | 23.91% | 86.96% |
| MobileNetV4_hybrid_large | [4/4](mobilenetv4_hybrid_large/results/a100/reference/) | [4/4](mobilenetv4_hybrid_large/results/metax-c500/accuracy-20261225/) | [4/4](mobilenetv4_hybrid_large/results/metax-c500/performance-20261225/) | 0.00374170 | 通过 | 3.2783E-07 | 14.06% | 52.91% |
| PP-YOLOE_plus-S | [4/4](ppyoloe_plus_s/results/a100/reference/) | [4/4](ppyoloe_plus_s/results/metax-c500/accuracy-20261225/) | [4/4](ppyoloe_plus_s/results/metax-c500/performance-20261225/) | 0.03135139 | 未通过 | 6.5565E-07 | 4.76% | 36.29% |
| PP-OCRv4_server_det | [4/4](ppocrv4_server_det/results/a100/reference/) | [4/4](ppocrv4_server_det/results/metax-c500/accuracy-20261225/) | [4/4](ppocrv4_server_det/results/metax-c500/performance-20261225/) | 0.09770477 | 未通过 | 6.1467E-08 | 6.93% | 31.93% |
| PP-OCRv4_server_rec | [4/4](ppocrv4_server_rec/results/a100/reference/) | [4/4](ppocrv4_server_rec/results/metax-c500/accuracy-20261225/) | [4/4](ppocrv4_server_rec/results/metax-c500/performance-20261225/) | 0.01902272 | 未通过 | 5.3644E-07 | 21.54% | 32.51% |
| EarthFormer | [4/4](earthformer/results/a100/reference/) | [4/4](earthformer/results/metax-c500/accuracy-20261225/) | [4/4](earthformer/results/metax-c500/performance-20261225/) | 1.1507E-07 | 通过 | 1.0490E-05 | 74.79% | 55.44% |
| xpinn | [4/4](xpinn/results/a100/reference/) | [4/4](xpinn/results/metax-c500/accuracy-20261225/) | [4/4](xpinn/results/metax-c500/performance-20261225/) | 6.3092E-09 | 通过 | 0 | 134.01% | 46.34% |
| darcy | [4/4](darcy/results/a100/reference/) | [4/4](darcy/results/metax-c500/accuracy-20261225/) | [4/4](darcy/results/metax-c500/performance-20261225/) | 5.7029E-07 | 通过 | 0 | 47.48% | 63.16% |
| Llama 4 | [4/4](llama4/results/a100/reference/) | [4/4](llama4/results/metax-c500/accuracy-20261225/) | [4/4](llama4/results/metax-c500/performance-20261225/) | 1.1199E-06 | 通过 | 1.4901E-07 | 268.60% | 494.82% |
| MiniCPM3 | [4/4](minicpm3/results/a100/reference/) | [4/4](minicpm3/results/metax-c500/accuracy-20261225/) | [4/4](minicpm3/results/metax-c500/performance-20261225/) | 1.4111E-06 | 通过 | 1.7881E-07 | 226.11% | 542.59% |
| Llama guard 4 | [4/4](llama_guard4/results/a100/reference/) | [4/4](llama_guard4/results/metax-c500/accuracy-20261225/) | [4/4](llama_guard4/results/metax-c500/performance-20261225/) | 4.8044E-06 | 通过 | 3.2783E-07 | 88.00% | 74.56% |
| PaddleOCR-VL | [4/4](paddleocr_vl/results/a100/reference/) | [4/4](paddleocr_vl/results/metax-c500/accuracy-20261225/) | [4/4](paddleocr_vl/results/metax-c500/performance-20261225/) | 3.4352E-05 | 通过 | 3.1292E-07 | 29.56% | 38.14% |

## 如何查看结果

每个目录包含 `dynamic-train.log`、`cinn-train.log`、`dynamic-infer.log` 和 `cinn-infer.log` 四份原始日志。

- 训练的逐步 loss 在 `loss.csv` 中，`dynamic_loss` 和 `cinn_loss` 分别对应动态图和 CINN。索引中的 `loss_mean_400_500` 是该模式第 400 至 500 步的平均值。
- 推理的原始输出保存在 `dynamic-infer` 和 `cinn-infer` 同名的 `.npy` 或 `.npz` 文件中。`inference.json` 记录输出形状、最大幅值和两种模式的差异。只有 C500 确定性组用于推理精度验收。
- C500 性能目录另有 `timings.csv`，列出原记录提供的各步耗时。索引中的 `steady_ms` 为稳态耗时，`statistic` 为实际采用的均值或中位数，`timed_count` 为计时次数。8 个模型的推理日志只记录首次耗时和后续 50 次的均值，相应的 `raw_timed_count` 为 0。

## 计算口径

精度测试开启确定性并关闭 TF32。性能测试采用 C500 默认设置，关闭确定性。

- **训练精度**只比较 C500 CINN 和 A100 CINN。取第 400 至 500 步（含首尾，共 101 步）的平均 loss。A100 均值大于 1 时，误差为两端均值之差的绝对值除以 A100 均值，其余情况取绝对差。误差小于 0.01 为通过。
- **推理精度**只比较 C500 动态图和 CINN，逐元素最大绝对差小于 0.01 为通过。PP-YOLOE_plus-S 比较检测数量和按置信度降序排列的前 50 个分数。YOLOv11 采用 YOLO11-cls-n 分类配置。
- **性能提升**按 `(动态图耗时 / CINN 耗时 − 1) × 100%` 计算。训练按步、推理按批统计毫秒数，按原配置排除首次编译及预热。

[PP-YOLOE_plus-S 的确定性训练](ppyoloe_plus_s/results/metax-c500/accuracy-20261225/)采用权重下载恢复后完成的 525 步记录。[EarthFormer 默认配置的 CINN 推理](earthformer/results/metax-c500/performance-20261225/cinn-infer.log)完成 50 次计时后触发脚本的数值校验错误，保留了原始退出码 1。性能统计使用已完成的计时，其[确定性推理](earthformer/results/metax-c500/accuracy-20261225/inference.json)最大绝对差为 1.0490E-05，精度通过。

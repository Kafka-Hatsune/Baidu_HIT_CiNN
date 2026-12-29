# MetaX C500 模型测试结果

14 个模型中，训练精度通过 11 个，推理精度通过 14 个。测试使用 [模型脚本 26bb3b9](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/26bb3b9baacb7d197667f3025198fc3bbd102e62)。A100 提供训练精度参考，所有性能数据均取自 C500。

- [模型汇总](reports/summary.csv)记录验收表的精度、耗时和性能提升，并标明每组性能对应的 wheel 版本。
- [20261225 版完整性能](reports/performance-20261225.csv)统一使用 [20261225 版 wheel](https://github.com/Kafka-Hatsune/Paddle-Metax/releases/tag/metax-c500-cinn-20261225)。
- [日志索引](reports/runs.csv)列出了每次运行的版本、时间、参数、退出码、日志路径与 SHA-256。

## 模型与日志

点击模型名查看原始日志、逐步 loss、推理误差明细和计时记录。下表的性能提升均取自 20261225 版。

| 模型 | 训练误差 | 训练精度 | 推理最大绝对差 | 训练提升 | 推理提升 |
| --- | ---: | :---: | ---: | ---: | ---: |
| [DINOv3 (encoder)](dinov3_encoder/results/) | 0.00082222 | 通过 | 6.9737E-06 | 109.93% | 304.84% |
| [YOLOv11](yolo11/results/) | 7.0449E-09 | 通过 | 1.2398E-05 | 49.67% | 83.42% |
| [StarNet-S4](starnet_s4/results/) | 0.00645668 | 通过 | 3.7253E-08 | 23.91% | 86.96% |
| [MobileNetV4_hybrid_large](mobilenetv4_hybrid_large/results/) | 0.00374170 | 通过 | 3.2783E-07 | 14.06% | 52.91% |
| [PP-YOLOE_plus-S](ppyoloe_plus_s/results/) | 0.03135139 | 未通过 | 6.5565E-07 | 4.76% | 36.29% |
| [PP-OCRv4_server_det](ppocrv4_server_det/results/) | 0.09770477 | 未通过 | 6.1467E-08 | 6.93% | 31.93% |
| [PP-OCRv4_server_rec](ppocrv4_server_rec/results/) | 0.01902272 | 未通过 | 5.3644E-07 | 21.54% | 32.51% |
| [EarthFormer](earthformer/results/) | 1.1507E-07 | 通过 | 1.0490E-05 | 74.79% | 55.44% |
| [xpinn](xpinn/results/) | 6.3092E-09 | 通过 | 0 | 134.01% | 46.34% |
| [darcy](darcy/results/) | 5.7029E-07 | 通过 | 0 | 47.48% | 63.16% |
| [Llama 4](llama4/results/) | 1.1199E-06 | 通过 | 1.4901E-07 | 268.60% | 494.82% |
| [MiniCPM3](minicpm3/results/) | 1.4111E-06 | 通过 | 1.7881E-07 | 226.11% | 542.59% |
| [Llama guard 4](llama_guard4/results/) | 4.8044E-06 | 通过 | 3.2783E-07 | 88.00% | 74.56% |
| [PaddleOCR-VL](paddleocr_vl/results/) | 3.4352E-05 | 通过 | 3.1292E-07 | 29.56% | 38.14% |

## 精度口径

训练和推理开启确定性并关闭 TF32。C500 使用 20261225 版 wheel。A100 参考来自相同测试配置的历史运行，目录日期为记录的 UTC 日期。

- 训练只比较 C500 与 A100 的 CINN 结果。分别取第 400 至 500 步（含首尾，共 101 步）的平均 loss。A100 平均 loss 大于 1 时，用两端平均值的绝对差除以 A100 平均值。其余情况取绝对差。误差小于 0.01 为通过。
- 推理只比较 C500 的动态图与 CINN，按对应输出计算逐元素最大绝对差。14 个模型的误差均小于 0.01。PP-YOLOE_plus-S 比较检测数量和排序后的前 50 个置信度。YOLOv11 使用 YOLO11-cls-n 分类配置。
- 每个模型的 `results/a100/reference-日期/` 和 `results/metax-c500/accuracy-20261225/` 都有 `cinn-train.log` 和 `loss.csv`。C500 精度目录还保存两份推理日志、输出文件校验值和 `inference.json`，不包含大型输出张量。PP-YOLOE_plus-S 的训练采用权重下载超时后恢复完成的 525 步记录。

## 性能口径

性能测试使用 C500 默认计算设置，关闭确定性。训练按步、推理按批记录毫秒数。性能提升为 `(动态图耗时 / CINN 耗时 − 1) × 100%`，统计时按原测试配置排除首次编译和预热。

- `performance-20261225/` 收录 14 个模型的四路记录。验收表有 8 组训练和 7 组推理沿用 [20261219 版 wheel](https://github.com/Kafka-Hatsune/Paddle-Metax/releases/tag/metax-c500-cinn-20261219) 的实测值，这些记录单独保存在 `performance-20261219/`。同一组的动态图与 CINN 始终来自同一版本。
- 在日志索引中，`in_summary=true` 的 112 份日志对应模型汇总，其余 30 份补齐 20261225 版的性能数据。`statistic` 标出均值或中位数，`timed_count` 为有效计时次数。`timings.csv` 保留原始记录中可取得的各步耗时。部分推理记录只保存首次耗时和后续 50 次的均值，此时 `raw_timed_count` 为 0。
- EarthFormer 的两版默认 CINN 推理均在完成 50 次计时后触发数值校验错误，原日志和退出码 1 均已保留。性能统计采用完成的计时，精度结论取自独立的确定性运行。

## 历史记录与固定输入

[精简前的结果和输入](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/80165a04e6f7e63e0e68824de980df10073fb250)保留在 Git 历史中。`main` 的在线输入下载使用[固定快照](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/63bf67f7bd28003416269598f219de9883ea56b3)。如需从本地工作树提供固定样本，可在有该提交的仓库根目录执行以下命令。

```bash
git worktree add --detach ../Baidu_HIT_CiNN-inputs 63bf67f7bd28003416269598f219de9883ea56b3
export CINN_INPUT_ROOT="$(cd ../Baidu_HIT_CiNN-inputs && pwd)"
```

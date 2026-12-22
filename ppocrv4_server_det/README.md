# PP-OCRv4_server_det（PaddleX 官方文本检测模型）

> 历史记录见 [results 分支](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/ppocrv4_server_det/results)。文中读取历史 `results/` 的命令请在该分支的模型目录执行。

最新 MetaX mcDNN TF32 对照已完成四次 500 步训练，全部 Loss 有限。默认 / 关闭开关仍分别有 410 / 389 个日志点超限；关闭组 CINN 同模式重复的 450 步前缀也有 352 条超限，重复性仍需定位。[开关对照、四条曲线与详细日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_det/results/metax-c500/tf32-alignment-2026-12-11/README.md) · [标准双平台汇总](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/reports/vision_models_status_2026-12-09.md)

以下为旧版归档说明，保留其模型损失断言和原始证据。

下述 MetaX 训练数据来自 **2026-12-09 重跑**：Dyn 完成 500 步；CINN 记录 403 步后触发 `det_basic_loss.py:136` 的 `assert loss <= 1`，返回码 1。旧的 2026-11-24 结果已保存在 [history/2026-11-24](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_det/results/metax-c500/history/2026-11-24/README.md)。A100 训练和两端推理仍引用 2026-12-04 归档。

## 测试说明

- 模型为 PaddleX 官方 PP-OCRv4 DB 文本检测模型，训练调用 PaddleOCR。训练用 `ocr_det_dataset_examples`，200 张训练图，640×640，batch=4，10 epoch，计划 500 步；推理使用官方 960×960 模型。
- 本次沿用 `train.sh` 的计算配置，`SEED=1024`、确定性相关 flags 开启，Dyn 显式关闭 `FLAGS_use_cinn`/prim，CINN 使用 `FLAGS_use_cinn=1 + FLAGS_prim_all=true + Train.dy2st=True`。没有改动模型、优化器或损失表达式，也没有增加 CINN 算子屏蔽。
- 本次 MetaX 运行未额外设置 `MCDNN_TF32_OVERRIDE`、`NVIDIA_TF32_OVERRIDE` 或两项 Paddle TF32 flags；不能仅凭模型为 FP32 就认定底层卷积已强制禁用 TF32。实际环境值逐项保存在 `launch.json`。
- CPU governor 快照为 `performance`，单张 MetaX C500，GPU 0。Paddle 版本串为 `3.5.0.dev20261127+a5742fbc676`，实际 `paddle.version.commit` 为 `e104051d09bb378120fd2416a02bb4b03b0d10b7`；核对源码时应同时查看这两项，不能由版本串反推提交。
- PaddleX 源码提交为 `d4505dd6ae878c7ce73d0d35e5dddd57095e625d`，PaddleOCR 为 `dab3fe35379033fdcb2d0e9572fac0b36c9a9ebf`。Dyn/CINN 的数据集文件清单哈希、源码提交和补丁差异哈希一致；这仍不等于已经逐批核验增强后的输入张量。

## 本次训练结果

Loss 使用最后 50 条**日志 Loss**的算术均值；FPS 使用训练日志 `ips` 去掉前 5 条后的中位数。FPS 不包含整个进程的编译、评估及模型导出开销。中断运行只保存前缀统计，不计算有效训练 FPS 或加速比。

| 平台 / 模式 | 测试日期 | 已记录 / 计划步数 | 状态 | 尾部 50 条 Loss 均值 | FPS |
| --- | --- | ---: | --- | ---: | ---: |
| MetaX Dyn | 2026-12-09 | 500 / 500 | 完成 | 1.453409 | 35.28094 |
| MetaX CINN | 2026-12-09 | 403 / 500 | loss 断言中断 | N/A | N/A |
| A100 Dyn | 2026-12-04 | 500 / 500 | 完成，轨迹未对齐 | 1.736522 | 24.45519 |
| A100 CINN | 2026-12-04 | 500 / 500 | 完成，轨迹未对齐 | 1.563521 | 26.62594 |

MetaX Dyn 末步 Loss 为 1.409328。CINN 最后一个已记录 Loss 为 1.758121，中断前最后 50 条的均值为 1.734863；这两个值只描述失败前缀，不能作为完成 500 步的训练结果。失败前缀的观察吞吐 39.148795 图/秒也不用于宣称有效训练加速。

按显式诊断阈值 `atol=1e-3, rtol=1%`，MetaX 已完成的共同前缀中有 327/403 个日志 Loss 点超出容差；A100 旧记录有 419/500 个点超出容差。MetaX 因训练未完成，整条训练轨迹判定不通过。该诊断不保证两端 minibatch 张量一致，也不能单独定位 CINN 算子错误。

完整训练曲线保留全部 Dyn 记录，并让 CINN 曲线止于真实中断位置：

![MetaX 训练 Loss](https://raw.githubusercontent.com/Kafka-Hatsune/Baidu_HIT_CiNN/results/ppocrv4_server_det/results/metax-c500/training-loss.png)

UTC 起止时间（北京时间加 8 小时）：

- Dyn：`2026-12-09 06:50:36.239181` → `06:59:13.912811`，返回码 0。
- CINN：`2026-12-09 06:59:27.505632` → `07:07:41.209029`，返回码 1。

上述区间覆盖启动、编译、训练、评估、导出和归档，不能用来替代稳态步耗时。

## 问题与补丁

此次再次复现了旧记录中的 loss 断言，但中断位置由 254 条记录变为 403 条。调用栈经过 `det_db_loss.py` → `det_basic_loss.py` → `assert loss <= 1`。日志没有保存触发时该分量的值，尚不能确定是轻微越界、NaN，还是其他数值异常；不能认定为“断言过严”，也不能认定问题已经修复。

`train.sh` 每次执行 `patch.sh apply`，检查并应用以下已有补丁；`patch.sh check` 检查，`patch.sh revert` 还原：

- `ocr_metax_device`：修正 PaddleOCR 中 `metax` / `metax_gpu` 设备串。
- `ocr_dataset_seed`：避免 `random.seed(None)` 重新从系统熵播种。
- `ocr_iaa_seed`：固定 albumentations 独立随机源，并按 DataLoader worker 偏移。

设备白名单通过已有 `PADDLE_PDX_DISABLE_DEV_MODEL_WL=true` 设置处理。训练仍可能包含非确定性运算；固定 seed 和上述补丁不构成全训练数值一致性的证明。

## 复现

在现有 MetaX 环境中，从模型目录执行；重跑入口拒绝覆盖已存在的结果目录，并串行运行两个模式：

```bash
source /data/env.sh
cd /data/Baidu_HIT_CiNN/ppocrv4_server_det
export RESULTS_DIR="$PWD/results/retest-$(date -u +%Y%m%dT%H%M%SZ)"
bash retest_train.sh
python compare_train.py --metax-dir "$RESULTS_DIR/metax-c500" \
  --a100-dir results/a100 --plot
```

`retest_train.sh` 调用已有 `train.sh`，由 `train_metadata.py` 保存 UTC 起止时间、返回码、代码哈希、数据集清单、环境变量及版本。完整产物在新目录的 `dynamic-train/`、`cinn-train/`；小型归档在新目录的 `metax-c500/`。任一模式返回非零时，重跑入口最终也返回非零，但仍会尝试两个模式。

单独运行仍可用 `MODE=dynamic ./train.sh` 或 `MODE=cinn ./train.sh`，并指定新的 `RESULTS_DIR`。已有归档的对照数据可通过 `python compare_train.py --plot` 重建；比较脚本先校验原始日志及 Loss 数组哈希。

## 推理归档（未在本次重跑）

推理入口为 `./run_model.sh`、`./run_model_cinn.sh`。官方导出图由 `paddle.jit.load()` 加载为 `TranslatedLayer`，Dyn 在 eager / no_grad 下直接调用，CINN 对同一模型使用 `to_static(full_graph=True, backend="CINN")`。输入 `[1,3,960,960]`，预热 5 次、计时 50 次。

| 平台 | Dyn ms | CINN ms | 提升 | 输出最大绝对差 | 同平台判据 |
| --- | ---: | ---: | ---: | ---: | --- |
| MetaX | 43.4190 | 31.8069 | 36.51% | 4.31659e-5 | PASS，atol=2e-3 |
| A100 | 84.8652 | 80.6796 | 5.19% | 6.70552e-8 | PASS，atol=2e-3 |

推理使用初始官方权重，不是此次失败训练的输出权重。概率图超过旧归档的 2 MiB 限额，完整输出未入库；MetaX 原始输出已核验并补存摘要，A100 最大值与跨平台整图误差仍缺少可重算归档。

## 结果文件

- [训练比较 JSON](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_det/results/metax-c500/training-comparison.json)、[训练曲线 CSV](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_det/results/metax-c500/training-loss.csv)、[曲线 PNG](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_det/results/metax-c500/training-loss.png)。
- MetaX Dyn：[train.log](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_det/results/metax-c500/dynamic-train/train.log)、[train.json](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_det/results/metax-c500/dynamic-train/train.json)、[launch.json](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_det/results/metax-c500/dynamic-train/launch.json)。
- MetaX CINN：[train.log](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_det/results/metax-c500/cinn-train/train.log)、[train.json](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_det/results/metax-c500/cinn-train/train.json)、[launch.json](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_det/results/metax-c500/cinn-train/launch.json)。
- 本次入库时另存 `losses.npz`、`driver.log`、`exit_code`、`dataset-files.json`、设备快照及实际配置；`artifacts.json` 记录归档文件和初始 checkpoint 的 SHA-256。
- [A100 训练数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/ppocrv4_server_det/results/a100)、[MetaX 推理比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_det/results/metax-c500/comparison.json)、[A100 推理比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_det/results/a100/comparison.json)、[MetaX 推理输出摘要](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_det/results/metax-c500/inference-output-summary.json)。
- [七个视觉模型汇总](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/reports/vision_models_status_2026-12-09.md)、[旧训练归档](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_det/results/metax-c500/history/2026-11-24/README.md)。

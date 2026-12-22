# PP-YOLOE_plus-S（PaddleX 官方检测模型）

> 运行入口会按需下载并校验固定输入。可在本目录先执行 `python3 prepare_inputs.py`，再用 `python3 prepare_inputs.py --check` 离线复核。
>
> 历史记录见 [results 分支](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/ppyoloe_plus_s/results)。文中读取历史 `results/` 的命令请在该分支的模型目录执行。

最新 MetaX mcDNN TF32 对照已完成四次 525 步训练，全部 Loss 有限。默认 / 关闭开关仍分别有 450 / 439 个日志点超限，实际训练输入、初始优化器参数和学习率已核验一致。固定图像推理则在关闭开关后，对历史 A100 的 top-50 分数差降至 1.06e-6 / 1.34e-6，均通过现有判据。[开关对照、四条曲线与详细日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppyoloe_plus_s/results/metax-c500/tf32-alignment-2026-12-11/README.md) · [标准双平台汇总](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/reports/vision_models_status_2026-12-09.md)

以下为旧版归档说明，保留其 NaN 故障和原始证据。

下述 MetaX 训练数据来自 **2026-12-09 重跑**：Dyn 完成 525 步；CINN 虽记录 525 步且返回码为 0，但从**第 3 条记录（零基 step=2）起出现 NaN**，共 523 条非有限 Loss，判定为训练发散。旧的 2026-11-24 归档保存在 [history/2026-11-24](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppyoloe_plus_s/results/metax-c500/history/2026-11-24/README.md)。A100 训练和两端推理仍引用 2026-12-04 归档。

## 测试说明

- 模型来自 PaddleX 官方 PP-YOLOE_plus-S，训练调用 PaddleDetection。使用 `det_coco_examples`，示例集训练配置为 **4 类**、batch=4、3 epoch、175 步/epoch，共 525 步。推理使用官方导出模型和仓库固定真实图片，输入 image 为 `[1,3,640,640]`，另有 scale_factor。
- 本次沿用 `train.sh` 的计算配置，seed=1024，确定性相关 flags 开启；Dyn 显式关闭 `FLAGS_use_cinn`/prim，CINN 使用 `FLAGS_use_cinn=1 + FLAGS_prim_all=true + Train.dy2st=True`。没有改动网络、优化器、损失或断言，没有增加 CINN 算子屏蔽。
- 本次未额外设置 `MCDNN_TF32_OVERRIDE`、`NVIDIA_TF32_OVERRIDE` 或 Paddle TF32 flags；不能仅凭 FP32 dtype 就认为底层库已强制关闭 TF32。实际设置见每次运行的 `launch.json`。
- CPU governor 快照为 performance，单张 MetaX C500，GPU 0。Paddle 版本串为 `3.5.0.dev20261127+a5742fbc676`，`paddle.version.commit` 为 `e104051d09bb378120fd2416a02bb4b03b0d10b7`。PaddleX 提交为 `d4505dd6ae878c7ce73d0d35e5dddd57095e625d`，PaddleDetection 为 `65e643573a35e068c796527648f7c2166de09cce`。
- 两种模式的数据集文件清单、源码提交和补丁差异哈希一致。已有 `ppdet_seed` 补丁在正常训练入口按 `CINN_TRAIN_SEED` 播种，修复 PaddleX 普通训练未传 `--enable_ce` 时不固定随机种子的问题。随机种子一致不等于已经逐批核验实际输入张量或保证 GPU 运算完全确定。

## 本次训练结果

Loss 为最后 50 条日志 Loss 的算术均值，FPS 为日志 `ips` 去掉前 5 条后的中位数。CINN 的 NaN 阶段吞吐不作为有效训练性能，也不计算训练提升。

| 平台 / 模式 | 测试日期 | 已记录 / 计划步数 | 状态 | 尾部 50 条 Loss 均值 | 有效 FPS |
| --- | --- | ---: | --- | ---: | ---: |
| MetaX Dyn | 2026-12-09 | 525 / 525 | 完成 | 1.5936115 | 49.31850 |
| MetaX CINN | 2026-12-09 | 525 / 525 | 第 3 条起 NaN，训练发散 | NaN | N/A |
| A100 Dyn | 2026-12-04 | 525 / 525 | 完成，轨迹未对齐 | 1.6997028 | 50.25655 |
| A100 CINN | 2026-12-04 | 525 / 525 | 完成，轨迹未对齐 | 1.6170031 | 50.91870 |

MetaX Dyn 末步 Loss 为 1.441272。CINN 前两条 Loss 为 4.761501、4.709795；第 3 条开始直到最后共 523 条均为 NaN。本次没有出现旧日志中的 BCE device-side assert，但继续训练、评估和导出不代表数值有效，**返回码 0 不能替代 finiteness/精度检查**。记录中的观察吞吐 58.60750 图/秒包含 NaN 阶段，仅保存在原始诊断数据中，不用于宣称加速。

按显式诊断阈值 `atol=1e-3, rtol=1%`，MetaX 有 523/525 个 Loss 点未通过，整条轨迹失败；A100 旧记录有 441/525 个点超出容差。该阈值用于本仓数值诊断，不是上游官方精度保证，也不能仅凭跨平台 Loss 差异定位某个 CINN 算子。

曲线保留全部记录；NaN 不替换为零，虚线标明首次非有限 Loss：

![MetaX 训练 Loss](https://raw.githubusercontent.com/Kafka-Hatsune/Baidu_HIT_CiNN/results/ppyoloe_plus_s/results/metax-c500/training-loss.png)

UTC 起止时间（北京时间加 8 小时）：

- Dyn：`2026-12-09 07:07:55.285915` → `07:10:19.304646`，返回码 0。
- CINN：`2026-12-09 07:10:33.003222` → `07:17:42.111829`，返回码 0，但训练发散。

该区间含启动、编译、评估、导出和归档；日志 FPS 是另一种统计口径，不能用其反推全程耗时。

## 与旧记录的区别

旧 MetaX CINN 运行仅记录 260 步，归档退出码为 137，日志明确显示 BCE 收到 NaN 后触发设备断言。本次记录到 525 步，但首次 NaN 提前至 step=2，且没有相同断言。故不能继续将当前结果描述为“260 步后中断”，也不能因进程正常退出就称问题修复。NaN 最初产生在哪个前向或反向算子，当前证据仍未定位。

`train.sh` 每次调用 `patch.sh apply`；`patch.sh check` 检查，`patch.sh revert` 还原。此次 PaddleDetection 的已跟踪源码改动仅为已有的 `tools/train.py` seed 补丁，源码差异哈希保存在运行记录中。两个训练模式串行执行，避免争用 PaddleX 目录下的 `bbox.json`。

## 复现

在现有 MetaX 环境中，从模型目录执行。重跑入口拒绝覆盖已有目录，并串行运行两个模式：

```bash
source /data/env.sh
cd /data/Baidu_HIT_CiNN/ppyoloe_plus_s
export RESULTS_DIR="$PWD/results/retest-$(date -u +%Y%m%dT%H%M%SZ)"
bash retest_train.sh
python compare_train.py --metax-dir "$RESULTS_DIR/metax-c500" \
  --a100-dir results/a100 --plot
```

`retest_train.sh` 调用已有 `train.sh`，`train_metadata.py` 保存 UTC 起止时间、返回码、代码哈希、数据集清单及环境版本。完整产物在新目录的 `dynamic-train/`、`cinn-train/`，小型归档在新目录的 `metax-c500/`。入口返回码反映子命令退出情况；还必须查看 `train.json.status`、Loss 是否有限和比较 JSON。本次 CINN 就是退出码为 0、`status=diverged(nan)` 的实例。

单项任务仍可用 `MODE=dynamic ./train.sh`、`MODE=cinn ./train.sh`，指定新的 `RESULTS_DIR`。已入库数据的数值对照可用 `python compare_train.py --plot` 重建，脚本先校验日志及 Loss 数组 SHA-256，再生成结果和曲线。

## 推理归档（未在本次重跑）

入口为 `./run_model.sh`、`./run_model_cinn.sh`。官方导出图通过 `paddle.jit.load()` 加载为 `TranslatedLayer`；Dyn 在 eager / no_grad 下直接调用，CINN 对同一模型执行 `to_static(full_graph=True, backend="CINN")`。输入使用真实图片 `data/image_640.npz`，预热 5 次、计时 50 次。

| 平台 | Dyn ms | CINN ms | 提升 | top-50 分数最大差 | 同平台判据 |
| --- | ---: | ---: | ---: | ---: | --- |
| MetaX | 13.3820 | 8.7664 | 52.65% | 0.0003186166 | PASS，atol=1e-3 |
| A100 | 9.6612 | 6.4743 | 49.22% | 5.66244e-7 | PASS，atol=1e-3 |

两端各模式均输出 300 个框。既有比较只核验检测数和排序后的 top-50 分数，没有完成类别、坐标的一对一匹配，也不是 COCO mAP 测试。跨平台 Dyn/CINN 分数最大差分别为 0.002119668 / 0.002009518，均超过 1e-3；因此跨平台推理仍未对齐。推理使用初始官方权重，不是本次训练产物。

## 结果文件

- [训练比较 JSON](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppyoloe_plus_s/results/metax-c500/training-comparison.json)、[曲线 CSV](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppyoloe_plus_s/results/metax-c500/training-loss.csv)、[曲线 PNG](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppyoloe_plus_s/results/metax-c500/training-loss.png)。
- MetaX Dyn：[完整日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppyoloe_plus_s/results/metax-c500/dynamic-train/train.log)、[训练摘要](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppyoloe_plus_s/results/metax-c500/dynamic-train/train.json)、[运行记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppyoloe_plus_s/results/metax-c500/dynamic-train/launch.json)。
- MetaX CINN：[完整日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppyoloe_plus_s/results/metax-c500/cinn-train/train.log)、[训练摘要](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppyoloe_plus_s/results/metax-c500/cinn-train/train.json)、[运行记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppyoloe_plus_s/results/metax-c500/cinn-train/launch.json)。
- 本次入库时另存 `losses.npz`、`driver.log`、`exit_code`、`dataset-files.json`、设备快照、实际配置；`artifacts.json` 记录文件和初始 checkpoint 的 SHA-256。
- [A100 训练数据](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/ppyoloe_plus_s/results/a100)、[MetaX 推理比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppyoloe_plus_s/results/metax-c500/comparison.json)、[A100 推理比较](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppyoloe_plus_s/results/a100/comparison.json)。
- [七个视觉模型汇总](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/reports/vision_models_status_2026-12-09.md)、[旧训练归档](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppyoloe_plus_s/results/metax-c500/history/2026-11-24/README.md)。

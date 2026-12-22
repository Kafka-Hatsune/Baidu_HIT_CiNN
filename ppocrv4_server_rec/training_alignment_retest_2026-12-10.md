# PP-OCRv4_server_rec 修复后训练精度复测

2026-12-10 在 C500 和 A100 上重新运行了同一轮多尺度 FP32 训练。启用 CINN BatchNorm 后，C500 三次都通过了旧版出现 NaN 的第 4 步，并产出完整训练和验证结果。以 A100 CINN 为参考，两次使用原版回放入口的 C500 CINN 运行分别从第 106、107 步开始出现总 loss 超限，逐步精度仍未对齐。

## 一轮验证结果

| 平台与运行方式 | 正确识别数 / 2077 | 准确率 | 归一化编辑得分 | 最后 50 步总 loss 均值 | 进程退出码 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A100 动态图 | 1241 | 59.7496% | 0.82698 | 10.62227 | 0 |
| A100 CINN | 1312 | 63.1680% | 0.84141 | 10.28787 | 0 |
| C500 动态图 | 1262 | 60.7607% | 0.82462 | 10.53896 | 0 |
| C500 CINN，采集首步张量与详细启动日志 | 1312 | 63.1680% | 0.83969 | 9.67770 | 134 |
| C500 CINN，原版回放入口，第 1 次 | 1240 | 59.7015% | 0.82641 | 10.39558 | 0 |
| C500 CINN，原版回放入口，第 2 次 | 1264 | 60.8570% | 0.82869 | 10.37528 | 0 |

C500 两次原版入口运行与 A100 CINN 的准确率差分别为 −3.47、−2.31 个百分点。两次 C500 运行使用相同入口、输入、权重和种子，正确识别数仍相差 24 张。A100 的新结果则分别复现了 12 月 9 日同模式的全部 789 步原始总 loss、CTC loss、NRTR loss 和最终模型状态哈希。

采集首步张量与详细日志的 C500 CINN 运行和 A100 CINN 都认对了 1312 张，但两者的编辑得分和训练轨迹均有差异。该 C500 进程在写完验证结果、打印 `ALIGN_COMPLETE` 后报告 `free(): invalid pointer` 并收到 SIGABRT。两次原版入口均正常退出，现有记录未定位非法释放的来源。[退出日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/alignment-6fc1074-2026-12-10/cinn/exit.log)

## 原始逐步训练轨迹

沿用仓库的诊断容差 `abs(candidate − reference) <= 0.001 + 0.01 × abs(reference)`。每个单元格给出超限步数和首次超限步号，共 789 步。表中的 CTC 和 NRTR 是分别检查的两个分项。

| 参考 → 对照 | 总 loss 超限步数（首次） | CTC 超限步数（首次） | NRTR 超限步数（首次） |
| --- | ---: | ---: | ---: |
| A100 CINN → C500 CINN 原版第 1 次 | 579（106） | 594（106） | 420（147） |
| A100 CINN → C500 CINN 原版第 2 次 | 561（107） | 579（94） | 418（141） |
| A100 CINN → C500 CINN 采集运行 | 577（107） | 581（107） | 407（132） |
| A100 动态图 → C500 动态图 | 561（107） | 580（107） | 410（132） |
| A100 动态图 → A100 CINN | 565（106） | 580（106） | 414（132） |
| C500 动态图 → C500 CINN 采集运行 | 574（107） | 596（106） | 402（132） |
| C500 CINN 原版第 1 次 → 第 2 次 | 565（108） | 583（96） | 436（183） |

![四条训练轨迹的 50 步总 loss 均值，以及按原始单步 loss 统计的累计超限步数](https://raw.githubusercontent.com/Kafka-Hatsune/Baidu_HIT_CiNN/results/ppocrv4_server_rec/results/metax-c500/alignment-6fc1074-2026-12-10/loss-alignment.png)

图中的四条轨迹来自两端均采集首步张量的运行。右图用原始单步值做判定。所有比较均校验了实耗训练和验证张量、初始权重、学习率序列及 PaddleOCR 源码。[逐项比较结果](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/alignment-audit-retest-6fc1074-2026-12-10.json)

## 修复路径与首步数值

- 在 C500 上重新编译了 MetaX 插件提交 `6fc1074` 的 `compiler.cc`，与含 cooperative launch 修复的构建对象重新链接。进程映射与二进制哈希验证了实际加载的插件和 CINN 库。保持 `FLAGS_cinn_enable_grid_reduce=1`，各 CINN 运行均保留 BatchNorm 的 primitive 分解。C500 采集运行的训练日志记录了 1052 次协同启动和 259844 次普通启动。[构建、加载与启动记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/alignment-6fc1074-2026-12-10/execution.json)
- 旧版同输入的第 2 步总 loss 为 30.836115，第 4 步三个 loss 都是 NaN。修复后的 C500 CINN 采集运行为 27.683777 和 13.170808，A100 CINN 为 27.683788 和 13.170793。三次 C500 CINN 运行的三项 loss 在全部 789 步均为有限值。[旧版第 4 步日志](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/alignment-2026-12-09/cinn.log)
- 同卡 CINN 相对动态图，C500 / A100 首步完整 CTC 输出的相对 L2 误差为 `7.98e-7 / 8.07e-7`，262 个参数梯度的整体相对 L2 误差为 `1.91e-5 / 1.23e-5`。两端第一步学习率均为 0，参数更新量均为 0。第二步参数更新量的整体相对 L2 误差为 `0.00367 / 0.00377`，最大绝对差分别为 `4.81e-7 / 4.60e-7`。[C500 全量张量统计](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/alignment-6fc1074-2026-12-10/first-steps.json) · [A100 全量张量统计](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/a100/alignment-6fc1074-2026-12-10/first-steps.json)
- 跨卡另从每个参数梯度均匀抽取了 32 个元素，共 8384 个。以 A100 为参考，CINN 首步梯度样本的相对 L2 误差为 `5.23e-5`，动态图为 `5.03e-5`。[跨卡抽样统计与采样方法](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/alignment-6fc1074-2026-12-10/cross-device-samples.json)

## 复测条件

使用同一份初始权重和离线张量回放。4468 张训练图像对应 789 个 batch，含补齐共处理 4471 个样本。输入高度为 32、48、64，batch 大小为 8、5、4，各 263 步。验证使用 2077 张图像、260 个 batch。保留原始 Dropout，固定全局种子 1024，关闭 AMP 和 TF32，使用原始 Adam 配置。训练长度为 5 个 warmup epoch 中的第 1 个，最终收敛精度尚待验证。C500 Paddle 基线为 `68a13f1`，A100 为 `10a9990`。这些比较同时包含设备与 Paddle 构建差异。

两端带采集的回放入口仅在枚举环境变量元数据时有一行不同，执行前向、反向和优化器更新的代码相同。C500 的两次原版入口复跑使用仓库中的 `align_training.py`，未添加张量观测。采集补丁和首步比较脚本随结果保存。[回放入口](align_training.py) · [张量采集补丁](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/alignment-6fc1074-2026-12-10/snapshot-observer.patch) · [全量张量比较脚本](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/alignment-6fc1074-2026-12-10/compare_first_steps.py)

从模型目录复算一次跨卡比较时，可执行下列命令。比较脚本在存在单步超限时返回 1，并写出全部统计量。

```bash
python compare_training.py --root results \
    --pair a100/alignment-6fc1074-2026-12-10/cinn metax-c500/alignment-6fc1074-2026-12-10/cinn-repeat \
    --output /tmp/ppocrv4-cross-cinn.json
```

## 标准训练入口与单卡吞吐

在 C500 上从仓库的 `train.sh` 启动 PaddleX，使用真实数据加载器和官方预训练权重，各跑两次动态图和 CINN。每次完成 789 个训练步和 260 个验证批次，处理 2077 张验证图，退出码均为 0。四次都生成了最佳权重、优化器状态和推理模型。重新在 C500 加载首次 CINN 导出的模型，通过一个真实验证 batch 得到形状为 `[8,40,6625]` 的 FP32 输出，全部 212 万个值有限。[导出模型重载记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/training-performance-6fc1074-2026-12-10/standard/first/cinn/reload.json)

| C500 标准入口 | 第一次验证准确率 | 第二次验证准确率 | 第一次整轮耗时 | 第二次整轮耗时 | 第 31 至 789 步训练吞吐（两次，张/秒） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 动态图 | 46.32% | 62.98% | 144.0 秒 | 146.3 秒 | 61.93、59.36 |
| CINN | 61.82% | 62.45% | 262.8 秒 | 260.2 秒 | 65.67、65.65 |

整轮耗时从启动 `bash train.sh` 计到进程退出，包含首次编译、数据加载、验证、保存和导出。表中训练吞吐按对应步骤的总图数除以日志记录的总 batch 时间计算。四次运行的 batch 大小序列一致。标准入口在线生成增强后的输入，跨卡逐步精度采用前文逐张量校验的回放结果。两次标准动态图验证准确率相差 16.66 个百分点，单轮验证的波动需要与模型最终收敛精度分别解读。[第一次运行记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/training-performance-6fc1074-2026-12-10/standard/first/summary.json) · [第二次运行记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/training-performance-6fc1074-2026-12-10/standard/repeat/summary.json)

### 相同输入的稳态训练吞吐

用 `align_training.py run --benchmark` 从已校验的回放流中按原顺序取三种尺寸各 24 个真实 batch。单窗 72 步、408 张图，在设备上预加载。首次完整执行一窗，随后计时三个窗口，吞吐取 1224 张图除以三个窗口总时间。每个窗口前后都同步设备，计时区包含模型前向、CTC 与 NRTR 损失、反向、Adam 更新及学习率调度。数据读取、主机到设备的拷贝和验证在计时区外。两端均保留 Dropout，关闭 AMP 和 TF32，所选张量流、初始权重和基准代码的哈希均一致。[计时代码](benchmark_training.py)

| 平台 | 动态图（张/秒） | CINN 模式（张/秒） | CINN 吞吐提升 | 首次 72 步耗时，动态图 / CINN |
| --- | ---: | ---: | ---: | ---: |
| MetaX C500 | 64.23 | 71.57 | 11.4% | 11.9 秒 / 120.5 秒 |
| NVIDIA A100-SXM4-40GB | 84.56 | 91.22 | 7.9% | 5.9 秒 / 1116.2 秒 |

在这组 FP32 小 batch 上，C500 CINN 的稳态吞吐为 A100 CINN 模式的 78.5%。首次窗口计入后端初始化、按需编译和 72 次实际训练。C500 的三个计时窗口分别为 71.63、71.62、71.45 张/秒。[C500 动态图](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/training-performance-6fc1074-2026-12-10/dynamic/benchmark.json) · [C500 CINN](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/training-performance-6fc1074-2026-12-10/cinn/benchmark.json) · [A100 动态图](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/a100/training-performance-6fc1074-2026-12-10/dynamic/benchmark.json) · [A100 CINN](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/a100/training-performance-6fc1074-2026-12-10/cinn/benchmark.json)

A100 的 CINN 模式确实编译了子图。吞吐测试和前文的精度回放中，Paddle 的 SOT 都记录了超过 900 秒累计编译预算的事件，随后新函数回退到动态图。C500 两项实验均未记录这条回退。跨卡结果对应各自版本的 Paddle 以及这些实际执行路径。[A100 日志摘录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/a100/training-performance-6fc1074-2026-12-10/runtime.json) · [C500 运行记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/ppocrv4_server_rec/results/metax-c500/training-performance-6fc1074-2026-12-10/runtime.json)

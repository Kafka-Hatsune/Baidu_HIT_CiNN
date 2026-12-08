# YOLO11-n detection: A100 / MetaX 对照

**训练：FAIL；推理：PASS。** 判定覆盖模式内及跨平台的全部比较。

FP32；两端 Paddle BLAS/DNN TF32 均显式关闭并读回核验，MetaX 另外设置 `MCDNN_TF32_OVERRIDE=0`。训练 batch=4，5 步预热 + 500 步计时；推理 batch=1，10 次预热 + 200 次计时。耗时为同步计时中位数，提升比例为 `(Dyn/CINN−1)×100%`。

| 模型 | MetaX Dyn Loss | MetaX CINN Loss | NV Dyn Loss | NV CINN Loss |
| --- | ---: | ---: | ---: | ---: |
| YOLO11-n detection | 4.04633188 | NaN（step 185 中止） | 4.03361225 | 4.01230526 |

| 平台 | 推理 Dyn ms | 推理 CINN ms | 推理提升 | 训练 Dyn FPS | 训练 CINN FPS | 训练提升 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MetaX | 19.9936 | 17.3164 | 15.46% | 60.349 | — | — |
| A100 | 26.3720 | 9.5887 | 175.03% | 37.330 | 46.681 | 25.05% |

训练精度未通过的已完成任务，其 FPS 仅用于排障参考，不视为精度通过后的加速收益。

Loss 相对误差以比较右侧的值为分母。训练核验全部 505 步，阈值 `atol=1e-3, rtol=1%`；推理核验 4 张留出图的完整输出，阈值 `atol=rtol=1e-4`。中止的训练只比较已完成的共同前缀，并明确判为失败，不计算其训练吞吐。

推理逐元素比较 scores/distances，并对 NMS 全部检测框按类别、分数和坐标容差做一对一匹配，允许行序不同。主输出误差列为 scores 的最大绝对差；distances 误差另见 JSON。

| 比较 | 末步 Loss 相对误差 | 最大单步相对误差 | 超阈值 / 已比较步数 | 训练轨迹 | 推理主输出最大绝对差 | 密集输出 | NMS 匹配 |
| --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| MetaX Dyn / CINN | — | 25.08359% | 123 / 185 | FAIL | 4.43458557e-05 | PASS | PASS |
| A100 Dyn / CINN | 0.53104% | 4.60027% | 168 / 505 | FAIL | 9.7155571e-06 | PASS | PASS |
| MetaX / A100 Dyn | 0.31534% | 4.17071% | 148 / 505 | FAIL | 2.78055668e-05 | PASS | PASS |
| MetaX / A100 CINN | — | 20.05298% | 129 / 185 | FAIL | 4.11868095e-05 | PASS | PASS |

## 复核与原始记录

- [完整比较数据](comparison.json)：逐步误差、超阈值步号、每个输出的误差和匹配结果。
- [MetaX 原始记录](metax-c500/) / [A100 原始记录](a100/)：完整 run.log、exit_code、run.json、steps.jsonl、metrics.json 和推理 outputs.npz。失败任务保留 failure.json 与中止前的记录。
- `default-math/` 保留最初仅设置 NVIDIA_TF32_OVERRIDE 的数据；MetaX 的 `paddle-flags-only/` 保留已关 Paddle TF32、尚未关 mcDNN TF32 的第二轮数据。历史轮次不混入上表。
- [运行入口和模型范围](../run_model.md)。执行 `python render_report.py` 重新核验并生成本报告。
- [独立 BCE 诊断](metax-c500/bce-isolation/README.md)：此诊断不能代替整网训练成功。

训练使用原始 TaskAlignedAssigner 与 BCE/CIoU/DFL，真实 COCO128 子集的 20 张图循环训练，另 4 张图用于推理。本次是数值回归测试，不代表全量 COCO mAP。

A100 使用 Paddle `3.5.0.dev20261116+10a99906f58`，MetaX 使用 `3.5.0.dev20261127+a5742fbc676`，完整版本标识见每次运行的 run.json。跨平台误差同时包含框架版本和硬件实现差异。性能为一次进程内 500/200 个稳态样本的中位数；未锁 GPU 时钟，也未做多进程重复采样。

正式 MetaX 使用提交 `ced2e3f` 的 shell 入口，`launch.json` 记录了 mcDNN 开关。正式 A100 已在 `732b8a2` 完成，使用与 MetaX 字节一致的 run_model.py；后来新增的 mcDNN 开关不作用于 CUDA。A100 不伪造补写 launch.json，原始启动环境见 run.json。

![All training steps and relative errors](loss-curves.svg)

# DINOv3 ViT-S/16 encoder: A100 / MetaX 对照

**训练：PASS；推理：PASS。** 判定覆盖模式内及跨平台的全部比较。

FP32；两端 Paddle BLAS/DNN TF32 均显式关闭并读回核验，MetaX 另外设置 `MCDNN_TF32_OVERRIDE=0`。训练 batch=4，5 步预热 + 500 步计时；推理 batch=1，10 次预热 + 200 次计时。耗时为同步计时中位数，提升比例为 `(Dyn/CINN−1)×100%`。

| 模型 | MetaX Dyn Loss | MetaX CINN Loss | NV Dyn Loss | NV CINN Loss |
| --- | ---: | ---: | ---: | ---: |
| DINOv3 ViT-S/16 encoder | 5.38161135 | 5.37054491 | 5.36597919 | 5.37417364 |

| 平台 | 推理 Dyn ms | 推理 CINN ms | 推理提升 | 训练 Dyn FPS | 训练 CINN FPS | 训练提升 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MetaX | 9.4459 | 3.3628 | 180.90% | 112.121 | 213.738 | 90.63% |
| A100 | 13.5764 | 3.1017 | 337.71% | 72.783 | 199.765 | 174.47% |

Loss 相对误差以比较右侧的值为分母。训练核验全部 505 步，阈值 `atol=1e-3, rtol=1%`；推理核验 4 张留出图的完整输出，阈值 `atol=rtol=1e-4`。中止的训练只比较已完成的共同前缀，并明确判为失败，不计算其训练吞吐。

推理比较完整 201 个 encoder token，不包含分类头。

| 比较 | 末步 Loss 相对误差 | 最大单步相对误差 | 超阈值 / 已比较步数 | 训练轨迹 | 推理主输出最大绝对差 | 密集输出 | NMS 匹配 |
| --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| MetaX Dyn / CINN | 0.20606% | 0.20606% | 0 / 505 | PASS | 4.55975533e-06 | PASS | — |
| A100 Dyn / CINN | 0.15248% | 0.17721% | 0 / 505 | PASS | 4.20212746e-06 | PASS | — |
| MetaX / A100 Dyn | 0.29132% | 0.31015% | 0 / 505 | PASS | 6.55651093e-06 | PASS | — |
| MetaX / A100 CINN | 0.06752% | 0.08364% | 0 / 505 | PASS | 6.2584877e-06 | PASS | — |

## 复核与原始记录

- [完整比较数据](comparison.json)：逐步误差、超阈值步号、每个输出的误差和匹配结果。
- [MetaX 原始记录](metax-c500/) / [A100 原始记录](a100/)：完整 run.log、exit_code、run.json、steps.jsonl、metrics.json 和推理 outputs.npz。失败任务保留 failure.json 与中止前的记录。
- `default-math/` 保留最初仅设置 NVIDIA_TF32_OVERRIDE 的数据；MetaX 的 `paddle-flags-only/` 保留已关 Paddle TF32、尚未关 mcDNN TF32 的第二轮数据。历史轮次不混入上表。
- [运行入口和模型范围](../run_model.md)。执行 `python render_report.py` 重新核验并生成本报告。
- [mcDNN 卷积精度定位与最小复现](metax-c500/patch-conv-diagnostic/README.md)。

训练 Loss 来自固定小数据集上的完整 encoder 加种子固定分类头的监督 CE 微调，不是 DINO 自监督预训练损失，也不代表全量 ImageNet 精度。

A100 使用 Paddle `3.5.0.dev20261116+10a99906f58`，MetaX 使用 `3.5.0.dev20261127+a5742fbc676`，完整版本标识见每次运行的 run.json。跨平台误差同时包含框架版本和硬件实现差异。性能为一次进程内 500/200 个稳态样本的中位数；未锁 GPU 时钟，也未做多进程重复采样。

正式 MetaX 使用提交 `ced2e3f` 的 shell 入口，`launch.json` 记录了 mcDNN 开关。正式 A100 已在 `732b8a2` 完成，使用与 MetaX 字节一致的 run_model.py；后来新增的 mcDNN 开关不作用于 CUDA。A100 不伪造补写 launch.json，原始启动环境见 run.json。

![All training steps and relative errors](loss-curves.svg)

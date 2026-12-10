# YOLO11-cls-n：A100 / MetaX Dyn 与 CINN

本目录是 **YOLO11-cls-n 分类版**，保留完整 1000 类分类头。`../yolo11_det/` 是 YOLO11-n 目标检测版，权重、数据、损失和性能不可混用。本次正式双平台回归取代此前仅有短测说明、未归档双平台详细日志的分类记录。

## 说明

- 上游：[PaddlePaddle/PaddleClas](https://github.com/PaddlePaddle/PaddleClas/blob/0d029b6b57b169a7c5c4896ed94be057c5be6f67/ppcls/arch/backbone/model_zoo/yolo11.py)，固定提交 `0d029b6b57b169a7c5c4896ed94be057c5be6f67`。原始文件及 Apache-2.0 许可证保存在 `upstream/`，来源、权重 URL 和 SHA-256 见 `source.json`。旧入口的 `7ba94cf...` 无法通过官方仓库固定链接获取，因此改为可公开核验的官方提交。
- `patches/standalone-import.patch` 仅去掉 PaddleClas 权重下载器的相对导入，供独立加载原始模型文件使用；实际以 `pretrained=False` 建模，再严格核验并载入官方 checkpoint。forward、层结构、算子、BatchNorm 和分类头均未修改。补丁应用在临时目录中；运行时还会检查应用后的整个文件内容。
- 两端使用相同官方权重（11,306,446 字节，SHA-256 `13f11293e750702294e369a7eab16ff6eb8cf53cc723732b9d3c015e2c107710`）。训练从官方权重开始；独立推理也从同一官方权重开始，不使用各端微调后的权重。
- 输入为随仓库提供的 `data/data.npz`：320 张训练图、16 张留出验证图，RGB 224×224，像素 `/255`，无随机增强；保留原 ImageNet 1000 类标签。**训练图实际只覆盖 10 类，每类 32 张**；这是历史 ImageNet100 子集截取出来的数值回归输入，不是完整的 100 类数据，更不是全量 ImageNet 评测。`data/manifest.json` 保留原始文件名及预处理；`full_dataset_reference.json` 仅是历史 3200/800 张长跑数据的索引，本次没有使用该大数据包。
- FP32，无 AMP；batch=16，seed=20260915；训练为完整模型全参数微调，AdamW，lr=1e-5、weight_decay=0.01，cross entropy。每 20 步按 `seed+epoch` 对 320 张图进行确定性洗牌，保存全部批次索引及哈希。原生 BatchNorm 保留，CINN 不额外屏蔽任何算子。
- Dyn 为原生 eager 调用；CINN 对完整分类网络执行 `paddle.jit.to_static(full_graph=True, backend="CINN")`。训练 CE、优化器逻辑在网络调用之外，两种模式一致。
- 同时关闭 `NVIDIA_TF32_OVERRIDE`、`MCDNN_TF32_OVERRIDE` 和 Paddle TF32 flags；打开确定性卷积，`OMP_NUM_THREADS=1`、CINN 编译线程 1。保存运行前后 GPU 状态和 CPU governor，便于识别 powersave、GPU 占用等性能因素；不自动改全机频率设置。

## 运行

先在对应远端 shell 激活已安装的 Paddle 环境：MetaX `source /data/env.sh`，A100 `source /work/env.sh`。然后在仓库根目录执行：

```bash
# 两端使用同一个新实验名。在相应设备上运行对应的两条命令。
run_root="$PWD/yolo11/results/replay-01"

# MetaX C500
RESULTS_DIR="$run_root/metax-c500" bash yolo11/run_model.sh
RESULTS_DIR="$run_root/metax-c500" bash yolo11/run_model_cinn.sh

# A100，GPU_ID 按机器上的空闲卡选择
GPU_ID=0 RESULTS_DIR="$run_root/a100" bash yolo11/run_model.sh
GPU_ID=0 RESULTS_DIR="$run_root/a100" bash yolo11/run_model_cinn.sh

# 两端结果收集到同一 run_root 后执行
python yolo11/compare.py "$run_root/metax-c500" "$run_root/a100" --report "$run_root/comparison.json"

# 直接复核仓库中 2026-12-10 的原始记录
python yolo11/compare.py
```

入口自动下载官方 checkpoint 到 `.cache/`，也可设置 `CHECKPOINT_PATH` 使用已下载文件；启动时核验权重、原始源码、数据包及 manifest 的 SHA-256。`CHECKPOINT_DIR/initial.pdparams` 旧设置仍可用。无需安装完整 PaddleClas，也无需修改已有 PaddleClas 工作树。可用 `PYTHON_BIN`、`PADDLE_DEVICE`、`GPU_ID` 指定解释器及设备。

默认 `TASK=all` 包含训练和推理，也可设 `TASK=train` / `TASK=infer`。正式训练为 5 步预热 + 500 步计时，推理为 10 次预热 + 200 次计时；`TRAIN_WARMUP` / `TRAIN_ITERS` / `INFER_WARMUP` / `INFER_ITERS` 可用于短测，**短测结果不混入正式表格**。重复运行必须指定新的 `RESULTS_DIR`，入口拒绝覆盖已有任务目录。原 `train_impl.py` / `infer_impl.py` 是历史 epoch 长跑程序，保留供追溯；当前入口统一运行本目录 `run_model.py`，不再调用这两个旧程序。原 `EPOCHS` / `RESUME` 不适用于当前固定步数基准。

## 结果与判断口径

每端在 `results/{metax-c500,a100}/{dynamic,cinn}-{train,infer}/` 保存：

- `launch.json`：UTC 起止时间、实际退出码、墙钟用时、Git 提交、脚本哈希、环境变量。
- `run.log`、`exit_code`、成功任务的 `complete`：完整标准输出/错误及 CINN 编译证据；失败保存 `data/failure.json`。
- `data/run.json`、`data/metrics.json`、`data/steps.jsonl`：框架版本、初始参数哈希、输入哈希、逐步 loss / 耗时、计时汇总。
- `data/runtime.json` 记录该进程实际加载的 Paddle、CINN 和设备插件库的路径与 SHA-256，以及 grid reduce 环境变量的显式取值。
- `data/batch_indices.npy`：每步原始图片索引。推理还保存 `data/outputs.npz` 中所有 16×1000 logits、softmax 概率和标签。
- `data/hardware-{before,after}.json`：GPU 状态、CPU governor 和进程 CPU affinity。

训练比较**全部 505 个 loss 点**，判据 `atol=1e-3, rtol=1%`；推理逐元素比较 logits 和概率，判据 `atol=rtol=1e-4`，另核对预测类别。以上是框架数值回归阈值，不能替代收敛测试或 ImageNet top-1 精度。`compare.py` 同时核验完整步数、每步顺序、输入/参数/脚本哈希和编译证据，不把退出码 0 当成精度通过。

表中训练值为末步 Loss，推理值为 logits 最大绝对值，推理误差为全部 logits 最大绝对差。耗时取同步计时中位数，训练计时包含前向、CE、反向和优化器更新，推理计时仅含网络前向；预处理、H2D、输入索引选择、日志以及预热/编译不计入稳态耗时。训练 FPS=`16×1000/训练步中位耗时`；推理提升=`Dyn_ms/CINN_ms−1`，训练提升=`CINN_FPS/Dyn_FPS−1`。数据来自单次进程内采样，不等同多次独立重复实验。

2026-12-10 的八次运行均从官方权重开始。逐步 Loss、原始输出和计时可在两端归档中复核。[MetaX C500 原始记录](results/metax-c500/) · [A100 原始记录](results/a100/) · [双平台比较 JSON](results/comparison.json) · [视觉模型报告](../reports/vision_models_status_2026-12-09.md#yolo11-cls-n)

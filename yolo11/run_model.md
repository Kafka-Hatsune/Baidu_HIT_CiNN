# YOLO11-cls-n：A100 / MetaX Dyn 与 CINN

> 运行入口会按需下载并校验固定输入。可在本目录先执行 `python3 prepare_inputs.py`，再用 `python3 prepare_inputs.py --check` 离线复核。
>
> 历史记录见 [results 分支](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/yolo11/results)。文中读取历史 `results/` 的命令请在该分支的模型目录执行。

本目录是 **YOLO11-cls-n 分类版**，保留完整 1000 类分类头。`../yolo11_det/` 是 YOLO11-n 目标检测版，权重、数据、损失和性能不可混用。本次正式双平台回归取代此前仅有短测说明、未归档双平台详细日志的分类记录。

## 说明

- 上游：[PaddlePaddle/PaddleClas](https://github.com/PaddlePaddle/PaddleClas/blob/0d029b6b57b169a7c5c4896ed94be057c5be6f67/ppcls/arch/backbone/model_zoo/yolo11.py)，固定提交 `0d029b6b57b169a7c5c4896ed94be057c5be6f67`。原始文件及 Apache-2.0 许可证保存在 `upstream/`，来源、权重 URL 和 SHA-256 见 `source.json`。旧入口的 `7ba94cf...` 无法通过官方仓库固定链接获取，因此改为可公开核验的官方提交。
- `patches/standalone-import.patch` 仅去掉 PaddleClas 权重下载器的相对导入，供独立加载原始模型文件使用；实际以 `pretrained=False` 建模，再严格核验并载入官方 checkpoint。forward、层结构、算子、BatchNorm 和分类头均未修改。补丁应用在临时目录中；运行时还会检查应用后的整个文件内容。
- 两端使用相同官方权重（11,306,446 字节，SHA-256 `13f11293e750702294e369a7eab16ff6eb8cf53cc723732b9d3c015e2c107710`）。训练从官方权重开始；独立推理也从同一官方权重开始，不使用各端微调后的权重。
- 输入为按需下载的 `data/data.npz`：320 张训练图、16 张留出验证图，RGB 224×224，像素 `/255`，无随机增强；保留原 ImageNet 1000 类标签。**训练图实际只覆盖 10 类，每类 32 张**；这是历史 ImageNet100 子集截取出来的数值回归输入，不是完整的 100 类数据，更不是全量 ImageNet 评测。`data/manifest.json` 保留原始文件名及预处理；[full_dataset_reference.json](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/yolo11/full_dataset_reference.json) 仅是历史 3200/800 张长跑数据的索引，本次没有使用该大数据包。
- FP32，无 AMP；batch=16，seed=20260915；训练为完整模型全参数微调，AdamW，lr=1e-5、weight_decay=0.01，cross entropy。每 20 步按 `seed+epoch` 对 320 张图进行确定性洗牌，保存全部批次索引及哈希。默认允许 Paddle 分解 BN 前向。设 `YOLO11_BN_FORWARD_BLACKLIST=on` 可复现保留原生 BN 前向的对照。两种设置均使用空的 `FLAGS_deny_cinn_ops`。
- Dyn 为原生 eager 调用；CINN 对完整分类网络执行 `paddle.jit.to_static(full_graph=True, backend="CINN")`。训练 CE、优化器逻辑在网络调用之外，两种模式一致。
- 同时关闭 `NVIDIA_TF32_OVERRIDE`、`MCDNN_TF32_OVERRIDE` 和 Paddle TF32 flags；打开确定性卷积，`OMP_NUM_THREADS=1`、CINN 编译线程 1。保存运行前后 GPU 状态和 CPU governor，便于识别 powersave、GPU 占用等性能因素；不自动改全机频率设置。

## 运行

先在对应远端 shell 激活已安装的 Paddle 环境：MetaX `source /data/env.sh`，A100 `source /work/env.sh`。然后在仓库根目录执行：

```bash
# 选择新目录，在对应平台执行。每台卡依次运行 off、on 的训练和推理。
run_root="$PWD/yolo11/results/replay-01"
GPU_ID=0 bash yolo11/run_bn_comparison.sh "$run_root" metax-c500
GPU_ID=4 bash yolo11/run_bn_comparison.sh "$run_root" a100

# 合并两端目录后，分别比较同策略的两端、同设备的两种策略。
for policy in off on; do
    python yolo11/compare.py "$run_root/$policy/metax-c500" "$run_root/$policy/a100" \
        --report "$run_root/$policy/comparison.json"
done
for device in metax-c500 a100; do
    python yolo11/compare.py --bn-ablation "$run_root/on/$device" "$run_root/off/$device" \
        --report "$run_root/on-to-off-$device.json"
done

# 单独复查 12 月 10 日归档的原生 BN 基线。
python yolo11/compare.py
```

入口自动下载官方 checkpoint 到 `.cache/`，也可设置 `CHECKPOINT_PATH` 使用已下载文件；启动时核验权重、原始源码、数据包及 manifest 的 SHA-256。`CHECKPOINT_DIR/initial.pdparams` 旧设置仍可用。无需安装完整 PaddleClas，也无需修改已有 PaddleClas 工作树。可用 `PYTHON_BIN`、`PADDLE_DEVICE`、`GPU_ID` 指定解释器及设备。

单独执行 `run_model.sh` 或 `run_model_cinn.sh` 时，`YOLO11_BN_FORWARD_BLACKLIST` 默认为 `off`。默认 `TASK=all` 包含训练和推理，也可设 `TASK=train` / `TASK=infer`。正式训练为 5 步预热 + 500 步计时，推理为 10 次预热 + 200 次计时；`TRAIN_WARMUP` / `TRAIN_ITERS` / `INFER_WARMUP` / `INFER_ITERS` 可用于短测，**短测结果不混入正式表格**。重复运行必须指定新的 `RESULTS_DIR`，入口拒绝覆盖已有任务目录。原 `train_impl.py` / `infer_impl.py` 是历史 epoch 长跑程序，保留供追溯；当前入口统一运行本目录 `run_model.py`，不再调用这两个旧程序。原 `EPOCHS` / `RESUME` 不适用于当前固定步数基准。

## 结果与判断口径

12 月 11 日的正式结果位于 `results/bn-forward-blacklist-2026-12-11/{off,on}/{metax-c500,a100}/{dynamic,cinn}-{train,infer}/`。12 月 10 日的原生 BN 基线位于 `results/{metax-c500,a100}/`。每次运行均保存以下文件。

- `launch.json`：UTC 起止时间、实际退出码、墙钟用时、Git 提交、脚本哈希、环境变量。
- `run.log`、`exit_code`、成功任务的 `complete`：完整标准输出/错误及 CINN 编译证据；失败保存 `data/failure.json`。
- `data/run.json`、`data/metrics.json`、`data/steps.jsonl`：框架版本、初始参数哈希、输入哈希、逐步 loss / 耗时、计时汇总。
- `data/runtime.json` 记录该进程实际加载的 Paddle、CINN 和设备插件库的路径与 SHA-256，以及 grid reduce 环境变量的显式取值。
- `data/batch_indices.npy`：每步原始图片索引。推理还保存 `data/outputs.npz` 中所有 16×1000 logits、softmax 概率和标签。
- `data/hardware-{before,after}.json`：GPU 状态、CPU governor 和进程 CPU affinity。

训练比较**全部 505 个 loss 点**，判据 `atol=1e-3, rtol=1%`；推理逐元素比较 logits 和概率，判据 `atol=rtol=1e-4`，另核对预测类别。以上是框架数值回归阈值，不能替代收敛测试或 ImageNet top-1 精度。`compare.py` 同时核验完整步数、每步顺序、输入/参数/脚本哈希和编译证据，不把退出码 0 当成精度通过。

表中训练值为末步 Loss，推理值为 logits 最大绝对值，推理误差为全部 logits 最大绝对差。耗时取同步计时中位数，训练计时包含前向、CE、反向和优化器更新，推理计时仅含网络前向；预处理、H2D、输入索引选择、日志以及预热/编译不计入稳态耗时。训练 FPS=`16×1000/训练步中位耗时`；推理提升=`Dyn_ms/CINN_ms−1`，训练提升=`CINN_FPS/Dyn_FPS−1`。数据来自单次进程内采样，不等同多次独立重复实验。

2026-12-10 的八次运行均从官方权重开始。逐步 Loss、原始输出和计时可在两端归档中复核。[MetaX C500 原始记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/yolo11/results/metax-c500) · [A100 原始记录](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/yolo11/results/a100) · [双平台比较 JSON](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/yolo11/results/comparison.json) · [视觉模型报告](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/reports/vision_models_status_2026-12-09.md#yolo11-cls-n)

12 月 11 日的实验在同一张卡上重新运行两种配置。`off` 省略向前向分解黑名单添加 BN 的调用，`on` 将 `pd_op.batch_norm` 和 `pd_op.batch_norm_` 加入其中。`data/run.json` 保存进程中的实际 `prim_forward_blacklist`。两端沿用 grid reduce 的框架默认配置。[BN 黑名单对照与执行路径](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/yolo11/results/bn-forward-blacklist-2026-12-11/README.md)

在 MetaX 上复核实际执行的 kernel 时，先完成正式计时，再用相同权重和设备运行以下命令。每个训练诊断执行一个完整训练步。推理诊断执行一次计时前向，再执行一次用于保存输出的前向。

```bash
mkdir -p "$run_root/diagnostics"
for policy in off on; do
    for phase in train infer; do
        diag="$run_root/diagnostics/$policy-$phase"
        GPU_ID=0 bash yolo11/trace_bn_metax.sh "$diag" "$policy" "$phase"
        python yolo11/analyze_bn_trace.py "$diag"
    done
done
```

`launch-summary.json` 按 JIT 函数名关联分解后的 PIR、生成的设备代码及同一线程上成功返回的启动记录。`kernel-evidence.log` 摘出可直接阅读的原始行。完整诊断日志和生成的代码均采用无损压缩，摘录行号对应解压后的文件。

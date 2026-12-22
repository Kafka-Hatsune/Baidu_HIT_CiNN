# PaddleFormers CINN Model Test Suite

按模型组织的动态图 / CINN 对照测试仓，覆盖 PaddleFormers、PaddleClas、PaddleYOLO、PaddleX、PaddleScience。
每个模型目录提供统一的运行入口（推理，部分含训练）与模型说明（`README.md` 或 `run_model.md`）；特别针对
Metax 平台（C500）与 Ampere 平台（A100）提供统一的资源记录和运行入口。

## 只克隆脚本

```bash
git clone --single-branch --branch main https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN.git
cd Baidu_HIT_CiNN
```

`main` 保留脚本、补丁、配置、校验清单和说明。普通 `git clone` 会获取包括 [results](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results) 在内的分支历史。请保留 `--single-branch`，只写 `-b main` 仍会下载大文件。只要最新版本也可[下载 main ZIP](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/archive/refs/heads/main.zip)。本仓库无需 Git LFS。

## 准备输入

使用各模型的 Shell 入口时，动态图与 CINN 共用以下输入来源。下载和校验发生在模型计时之前。

- **固定样本和分词器**。有 `prepare_inputs.py` 的模型在首次运行时只补齐本模型缺少的 `data/` 和 `assets/`。脚本从 [results 保留的固定快照](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/63bf67f7bd28003416269598f219de9883ea56b3) 读取文件，按 `asset_manifest.json` 校验字节数和 SHA-256。已有文件不一致时停止，请先检查、备份或移走对应文件。训练和推理显式指定的外部输入仍按模型说明使用。
- **[EarthFormer](earthformer/run_model.md)** 在每个进程中按层使用固定种子的 NumPy 初始化参数，无需传输初始权重。默认下载同一套海温输入和标签。设置 `EARTHFORMER_INPUT_MODE=generate` 可改用上游 Paddle 合成批次，跨构建时可能产生不同样本。
- **本地生成**。Darcy 和 XPINN 按固定种子生成并复用批次。StarNet、MobileNetV4 和 PP-OCRv4 检测、识别的默认推理输入按 `model_spec.json` 的种子合成。PaddleOCR-VL 用固定规则生成数字图像。真实样本下载失败时不会改用随机张量。
- **外部依赖**。输入准备脚本只处理 `kind=asset`。框架、权重及仓库原本未包含的训练集仍按模型文档准备。已有的官方权重下载和 `CHECKPOINT_DIR` 校验保持有效。

只需 Python 3 标准库就能预取或离线核验输入。以下命令在仓库根目录执行。

```bash
python3 yolo11/prepare_inputs.py                   # 首次下载，之后复用
python3 yolo11/prepare_inputs.py --check           # 只校验，不联网
```

可将已校验的模型目录直接复制到测试机。离线使用 `results` 工作树的方法见下文。直接调用底层 Python 脚本时，请先准备相应模型的输入。

## 查看和保存结果

新运行仍写入 `<模型>/results/`、`logs/` 或指定的 `RESULTS_DIR`。这些目录和下载的输入在 `main` 中被忽略。历史日志、对照结果、曲线和[汇总报告](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/results/reports) 位于 `results` 分支，按原路径保留。

### 日常用 git worktree 协作

在 `main` 根目录执行一次。已有工作树时用 `git worktree list` 确认路径，跳过创建步骤。

```bash
# 仅在按上面的 --single-branch 命令克隆后需要添加跟踪分支
git remote set-branches --add origin results
git fetch origin
git worktree add --track -b results ../Baidu_HIT_CiNN-results origin/results
git worktree list
```

如果本地已有未检出的 `results` 分支，把创建命令改为 `git worktree add ../Baidu_HIT_CiNN-results results`。两个目录共享 Git 对象，首次获取 `results` 会下载完整归档。不要把 `results` 合并回 `main`。

在 `main` 修改脚本和运行测试，在同级的 `results` 工作树查阅和提交归档。以下示例使用本地输入，避免重复下载。

```bash
git pull --ff-only
git -C ../Baidu_HIT_CiNN-results pull --ff-only
export CINN_INPUT_ROOT="$(cd ../Baidu_HIT_CiNN-results && pwd)"
python3 yolo11/prepare_inputs.py
python3 "$CINN_INPUT_ROOT/yolo11/compare.py"    # 核验已归档结果，需要 NumPy
```

运行后，把需要保留的文件复制到归档工作树的 `<模型>/results/<平台>/<实验>/` 新目录，记录 `git rev-parse HEAD` 输出的脚本版本和运行配置。只暂存选中的文件，检查 `git diff --cached --stat` 后在该工作树内提交并推送。不要提交外部权重或本机配置。详见[归档说明](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/results/README.md)。

### 只查一个模型的历史结果

无需设置工作树。以下命令将 YOLO11 分类的历史结果和比较脚本放入另一个临时目录。

```bash
git clone --filter=blob:none --no-checkout --depth=1 --single-branch --branch results \
  https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN.git ../Baidu_HIT_CiNN-yolo11
git -C ../Baidu_HIT_CiNN-yolo11 sparse-checkout set yolo11/results
git -C ../Baidu_HIT_CiNN-yolo11 checkout
python3 ../Baidu_HIT_CiNN-yolo11/yolo11/compare.py
```

只取一个模型的完整归档时，将上面的 `yolo11/results` 改为 `yolo11`，即可用作本地输入源。

**已有旧克隆的协作者**请先保存未提交的改动，再按上面的命令克隆到新目录。脚本历史已改写，旧版提交在 `results` 的历史中保留。迁移自己的修改时，只带上需要的脚本差异，避免从旧分支直接合并。

## 模型目录

以**模型**为单位，标注「来源 / 推理依赖 / 训练依赖框架」。入口文档见各链接。

- [Gemma3](gemma3/run_model.md) — 来源：PaddleFormers Gemma3；推理依赖：PaddleFormers（`nn.Layer`+`to_static(backend="CINN")`）；训练依赖：PaddleFormers。
- [Llama4 text tiny](llama4/run_model.md) — 来源：PaddleFormers Llama4（FP32）；推理依赖：PaddleFormers；训练依赖：PaddleFormers。
- [Llama Guard4 图文 tiny](llama_guard4/run_model.md) — 来源：PaddleFormers LlamaGuard4；推理依赖：PaddleFormers；训练依赖：PaddleFormers。
- [MiniCPM3 tiny](minicpm3/run_model.md) — 基于 PaddleFormers 的文本模型，支持动态图和 CINN 训推。
- [PaddleOCR-VL tiny](paddleocr_vl/run_model.md) — 基于 PaddleFormers 的图文模型，支持动态图和 CINN 训推。
- [DeepSeek-OCR2](deepseek_ocr2/run_model.md) — 来源：PaddleFormers DeepSeek-OCR2；推理依赖：PaddleFormers；训练依赖：PaddleFormers。
- [FastVLM](fastvlm/run_model.md) — 来源：PaddleFormers FastVLM；推理依赖：PaddleFormers；训练依赖：PaddleFormers。
- [LFM2-VL](lfm2_vl/run_model.md) — 来源：PaddleFormers LFM2-VL；推理依赖：PaddleFormers；训练依赖：PaddleFormers。
- [MiniMax](minimax/run_model.md) — 来源：PaddleFormers MiniMax；推理依赖：PaddleFormers；训练依赖：PaddleFormers。
- [Mistral3-Pixtral](mistral3_pixtral/run_model.md) — 来源：PaddleFormers Mistral3-Pixtral；推理依赖：PaddleFormers；训练依赖：PaddleFormers。
- [Molmo](molmo/run_model.md) — 来源：PaddleFormers Molmo；推理依赖：PaddleFormers；训练依赖：PaddleFormers。
- [OLMo2](olmo2/run_model.md) — 来源：PaddleFormers OLMo2；推理依赖：PaddleFormers；训练依赖：PaddleFormers。
- [Phi4-Multimodal](phi4_multimodal/run_model.md) — 来源：PaddleFormers Phi4-Multimodal；推理依赖：PaddleFormers；训练依赖：PaddleFormers。
- [GhostNetV3-x1.0](ghostnetv3/run_model.md) — 来源：PaddleClas backbone；推理依赖：PaddleClas（`to_static(backend="CINN")`）；训练依赖：PaddleClas。
- [MobileNetV5](mobilenetv5/run_model.md) — 来源：PaddleClas backbone；推理依赖：PaddleClas；训练依赖：PaddleClas。
- [NaFlexViT](naflexvit/run_model.md) — 来源：PaddleClas backbone；推理依赖：PaddleClas；训练依赖：PaddleClas。
- [YOLO11-cls-n 分类](yolo11/run_model.md) — 来源：PaddleClas 主仓固定提交；完整 1000 类分类网络，A100/MetaX 共用原始模型、官方权重及输入，脚本在模型目录中自包含。
- [DINOv3 ViT-S/16 encoder](dinov3_encoder/run_model.md) — 来源：PaddleClas PR #3401 的固定提交（未合并）；完整 encoder，官方预训练权重；训练使用分类 CE 探针。
- [YOLO11-n 目标检测](yolo11_det/run_model.md) — 来源：PaddleYOLO 固定提交；完整 80 类检测模型，原始检测损失，推理计入解码与 NMS。
- [StarNet-S4](starnet_s4/README.md) — 来源：PaddleX 3.7 官方分类（224×224）；推理依赖：`paddle.inference`（PIR/CINN）；训练依赖：PaddleClas。
- [MobileNetV4_hybrid_large](mobilenetv4_hybrid_large/README.md) — 来源：PaddleX 3.7 官方分类（448×448）；推理依赖：`paddle.inference`（PIR/CINN）；训练依赖：PaddleClas（训练用 224 裁剪）。
- [PP-YOLOE_plus-S](ppyoloe_plus_s/README.md) — 来源：PaddleX 3.7 官方检测（640×640 + `scale_factor`）；推理依赖：`paddle.inference`（PIR/CINN）；训练依赖：PaddleDetection（CINN 训练发散，仅 dynamic）。
- [PP-OCRv4_server_det](ppocrv4_server_det/README.md) — 来源：PaddleX 3.7 官方文本检测（960×960）；推理依赖：`paddle.inference`（PIR/CINN）；训练依赖：PaddleOCR（CINN 训练中段被 loss 断言中断）。
- [PP-OCRv4_server_rec](ppocrv4_server_rec/README.md) — 来源：PaddleX 3.7 官方文本识别（48×320）；推理依赖：`paddle.inference`（PIR/CINN）；训练依赖：PaddleOCR。
- [darcy](darcy/run_model.md) — 来源：PaddleScience `test/cinn/cases`（2D Darcy, MLP PINN）；推理依赖：PaddleScience（`to_static(backend="CINN")`）；训练依赖：PaddleScience。
- [xpinn](xpinn/run_model.md) — 来源：PaddleScience `test/cinn/cases`（2D Poisson, 3 子域 XPINN）；推理依赖：PaddleScience；训练依赖：PaddleScience。
- [earthformer](earthformer/run_model.md) — 来源：PaddleScience `test/cinn/cases`（ENSO CuboidTransformer）；推理依赖：PaddleScience；训练依赖：PaddleScience。

## 框架依赖安装注意点

通用：本机先 `source /data/env.sh`（metax conda，Paddle `3.5.0.dev20260516`，`is_compiled_with_cinn()==True`）。
核心红线是**绝不让 pip 把 `paddlepaddle-metax` 覆盖成 CPU 版**，恢复 wheel 在
`/data/paddlepaddle_metax-3.5.0.dev20260516+maca3.8.4.9-cp312-cp312-linux_x86_64.whl`。

### PaddleX 训练后端（PaddleClas / PaddleDetection / PaddleOCR）

- 一律用 `paddlex --install <Repo> --no_deps -y` 安装：`--no_deps` 避免其 requirements 里的 `paddlepaddle` 覆盖 metax 版。
- 漏装的轻量依赖再单独补，且 opencv 必须 headless，否则 `import cv2` 报 `libGL.so.1`：
  - PaddleClas：`pip install --no-deps opencv-python-headless==4.6.0.66 easydict faiss-cpu gast==0.3.3`
  - PaddleDetection：`pip install pycocotools==2.0.8 typeguard shapely terminaltables Cython pyclipper "setuptools<81" scikit-image imageio six`（约束 `numpy==1.26.4`）+ `pip install --no-deps imgaug`。缺 `setuptools` 会报 `No module named pkg_resources`。
  - PaddleOCR：`pip install shapely pyclipper scikit-image lmdb rapidfuzz albumentations albucore`（约束 `numpy==1.26.4`；albumentations 会把 opencv-headless 升到 4.11，不影响）。
- **设备白名单**：这 5 个模型不全在 `paddlex/utils/custom_device_list.py:METAX_GPU_WHITELIST`，训练需
  `export PADDLE_PDX_DISABLE_DEV_MODEL_WL=true`（各 `train.sh` 已内置）。
- **PaddleOCR 设备名 bug**：`PaddleOCR/tools/program.py` 对 metax 拼成 `"metax:{id}"`（应 `"metax_gpu:{id}"`），由 OCR 目录的 `patch.sh` 修正。
- **训练可复现补丁**：det/rec/PP-YOLOE 的 `train.sh` 每次训练前跑 `patch.sh apply`，检查并补上 PaddleOCR / PaddleDetection 的种子补丁（原因见各目录 README「源码补丁」）。
- **CINN 训练能力差异**：PaddleClas 走 `Global.use_cinn=True → to_static(backend="CINN")` 干净路径；
  PaddleDetection/PaddleOCR 的 `apply_to_static` 无 CINN backend 参数，需 `FLAGS_use_cinn=1 + FLAGS_prim_all=true + Train.dy2st=True`。
  检测类 loss（BCE/dice）在 CINN+prim 下数值不稳：PP-YOLOE 训练 NaN、PP-OCR det 触发 `assert loss<=1`；OCR rec（CTC）与分类模型正常。

### PaddleFormers / PaddleClas（独立仓）/ PaddleScience

- 这三类沿用各自仓库源码 + 环境变量（`PADDLEFORMERS_DIR` / `PADDLECLAS_DIR` / `PADDLE_PSCI_DIR`），见下「运行条件」。
## 运行条件

所有入口支持 `GPU_ID`（默认 0）与 `RESULTS_DIR`（默认 `<模型目录>/results`），拒绝覆盖已存在的结果目录；
`ITERS` / `WARMUP` 在 PaddleX、PaddleScience 及部分 PaddleFormers 目录生效（以各目录文档为准）。CINN 模式日志
必须出现 `Compiling subgraph with CINN backend`，否则退出码 4。A100 侧换成带 CINN 的 CUDA Paddle，设备默认
`auto` 选 `gpu:0`。

### PaddleFormers

```bash
export PADDLEFORMERS_DIR=/path/to/PaddleFormers   # HEAD 必须等于目录下 paddleformers.commit
# export CHECKPOINT_DIR=/path/to/local-weights   # 使用外部权重时设置，详见模型目录说明
./run_model.sh        # dynamic
./run_model_cinn.sh   # CINN
```

入口校验 `PADDLEFORMERS_DIR` 的 commit；`train.sh`/`infer.sh` 为单独训/推入口。Gemma3 未设时默认取 `../PaddleFormers`。

### PaddleClas（独立仓）

```bash
export PADDLECLAS_DIR=/path/to/PaddleClas         # HEAD 必须等于 paddleclas.commit
export CHECKPOINT_DIR=/path/to/local-weights
./run_model.sh ; ./run_model_cinn.sh
```

GhostNetV3 需先应用 `ghostnetv3/patches/import-syntax.patch`。这些目录的 `infer_impl.py` 固定 `gpu:0`（面向 A100），
MetaX 上需按「跨平台」改成自定义设备。

### PaddleX（含训练）

```bash
# 推理：默认 ~/.paddlex/official_models/<模型名>，CHECKPOINT_DIR 可覆盖并校验 SHA256
./run_model.sh ; ./run_model_cinn.sh        # dynamic / cinn（AnalysisConfig.enable_cinn）
# 训练：见各目录 README.md（框架依赖见上「安装注意点」）
MODE=dynamic ./train.sh ; MODE=cinn ./train.sh
python plot_loss.py --dynamic results/dynamic-train/*.log --cinn results/cinn-train/*.log --out results/train --title <模型>
```

PaddleX `PaddleStaticRunner` 只在 `gpu`/`dcu` 分支开 CINN，`metax_gpu` 没接，故推理直接配 `paddle.inference`。

PaddleX 5 目录的 `train.sh`/`run_model*.sh` 跑完会用 `archive.py` 把小型对齐结果归档到 `results/<platform>/`
（自动识别 `a100`/`metax-c500`，`CINN_PLATFORM` 覆盖）。这些本地产物在 `main` 中统一忽略，按需复制到独立的 `results` 分支。

### PaddleScience

```bash
export PADDLE_PSCI_DIR=/data/PaddleScience          # HEAD=348192149ae9604e580c8b065cba21139f297453
./run_model.sh ; ./run_model_cinn.sh               # 推理
./train.sh ; MODE=cinn ./train.sh                  # 训练，默认 WARMUP=5 ITERS=500
```

模型在 CPU 上初始化。EarthFormer 的动态图与 CINN 各自用 NumPy 初始化，默认载入固定批次。Darcy 和 XPINN 在本地生成批次，CINN 复用 dynamic 的初始状态和输入。

## 跨平台（A100 / Metax C500）

设备选择现状（以各目录代码为准）：

- **设备无关**：PaddleX 5 个目录、PaddleScience 3 个目录（CUDA→`gpu:0`，否则首个自定义设备 `metax_gpu:0`，
  `PADDLE_DEVICE` 可强制）；`llama4`、`llama_guard4`、`minicpm3`、`paddleocr_vl` 的双平台基准同样自动选择；`gemma3` 用 `--device`。
- **当前固定 `gpu:0`（A100/CUDA）**：`deepseek_ocr2`、`fastvlm`、`lfm2_vl`、`minimax`、`mistral3_pixtral`、
  `molmo`、`olmo2`、`phi4_multimodal` 及 PaddleClas 的 `ghostnetv3`、`mobilenetv5`、`naflexvit`、`yolo11`，
  MetaX 上需改成自定义设备。

[EarthFormer 的跨平台复核](earthformer/run_model.md#跨平台复核)使用 `verify_runs.py` 比较两台机器的完整结果。Darcy 和 XPINN 跨平台复用初始权重时指定 `CHECKPOINT_DIR`，推理和训练输入分别用 `INPUTS_NPZ` 和 `BATCH_NPZ` 指定。PaddleX 用 `INPUTS_NPZ` 复用推理输入。单项比较可在对应的 PaddleScience 目录执行以下命令。

```bash
python compare.py --dynamic A/dynamic-infer --cinn B/dynamic-infer --report cross-infer.json
```

## 主要交付物说明

- `run_model.sh` / `run_model_cinn.sh`：dynamic / CINN 推理入口。
- `train.sh`：训练入口（PaddleFormers / PaddleClas / PaddleScience / **PaddleX 5 目录**；PaddleX 用 `MODE=dynamic|cinn`）。
- `plot_loss.py`：把 dynamic 与 CINN 两条训练 loss 叠加成一张图（PaddleX 目录，无 lr 轴）。
- `infer.sh` / `run_model.py` / `infer_impl.py` / `train_impl.py`：构建模型/批次、执行推理或训练、记录结果。
- `compare.py` / `model_spec.json`：输出比对与输入规格/阈值（PaddleX / PaddleScience）。
- `README.md`（PaddleX 5 目录）/ `run_model.md`（其余）：模型专属环境、训推流程与结果。
- `checkpoint/`：权重说明/外部位置；`results/`、`logs/`：运行产物，`main` 忽略这些目录，历史记录由 `results` 分支管理。

## 验收记录

- PaddleX 推理：5 个模型 2026-11-20 在 `metax_gpu:0` 上 dynamic/CINN 均 PASS（差异见各目录 `README.md`）。
- PaddleX 训练（2026-11-20，`metax_gpu:0`，dynamic vs CINN loss 叠加，详见各目录 `README.md`）：
  - StarNet-S4：dynamic/CINN 均跑满 512 步，loss 5.04→2.22 / 5.04→1.93，曲线贴合。
  - MobileNetV4_hybrid_large：512 步（**训练用 224 裁剪**，384/448 触发 MCDNN 不支持），loss 4.90→4.62 / 4.90→4.61。
  - PP-OCRv4_server_rec：已修复 A100 采样 seed 差异。2026-12-10 实测确认 C500 支持 cooperative launch；BN 故障来自 MetaX 软件路径缺少协同启动和 grid sync，且动态调度生成 512 个 block，超过实际驻留上限 208。真实 BN 前向 kernel 配齐合法 grid、协同启动和屏障后，5 次结果一致，相对 L2 为 `7.28e-8`。此前能力返回 false 仅为临时保护；协同修复尚未集成框架、验证反向或复验整轮训练。完整 Loss 轨迹仍未通过对齐；Linear 的微小重复差异尚不能认定为实现错误，见 [排查记录](ppocrv4_server_rec/training_alignment_2026-12-09.md)。
  - PP-OCRv4_server_det：dynamic 跑满（2.18→1.43），CINN 到 ~step400 被 `assert loss<=1` 中断（非 NaN）。
  - PP-YOLOE_plus-S：dynamic 跑满（4.79→1.44），**CINN 训练 NaN 发散**（检测 BCE loss 在 CINN+prim 下不稳）。
- PaddleX A100（2026-11-23，`gpu:0`，新版脚本 + 训练可复现补丁，产物 `results/a100/`）：
  - 推理：5 个模型同进程重复运行输出逐位一致，输入 sha256 与 MetaX 一致；dynamic/CINN 均 PASS（max_abs_diff ≤ 3.6e-7），耗时基本持平。
  - 训练（dynamic / CINN，最后 50 点均值；step 中位耗时）：StarNet-S4 3.209 / 1.798，162 / 138 ms；
    MobileNetV4 4.616 / 4.638，178 / 156 ms；OCR rec 10.72 / 10.52，100 / 65 ms；OCR det 1.478 / 1.443，186 / 149 ms；
    PP-YOLOE 1.606 / 1.621，102 / 78 ms。5 个模型的 CINN 训练均跑满、无 NaN/断言；首步 CINN 编译 4.9–9.5 min。
  - StarNet-S4 的训练对微小数值扰动很敏感：关闭 cudnn 确定性时，同配置 dynamic 跑 5 次，最后 50 点均值在 1.79–2.99 之间，
    所以 dynamic/CINN 的末段差异不能作为精度结论，应看前若干步（相对差在第 16 步才超过 1e-3）。
- PaddleScience 3 用例、PaddleFormers / PaddleClas 各目录：结果见各自文档。

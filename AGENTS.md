# 仓库协作

日常测试在 `main` 上进行。开始前与 `origin/main` 对齐，脚本、必要配置、补丁、校验清单与使用说明在 `main` 提交。日志、测量结果、输入和分词器只在 `results` 分支管理。不要把 `results` 合并回 `main`，也不要在 `main` 强制添加被忽略的产物。

模型目录保持自包含。保留 `run_model.sh`、`run_model_cinn.sh`、`run_model_common.sh` 和 `run_model.py` 等入口，不把模型测试代码提取到顶层公共目录。需要固定输入时，在模型目录维护 `asset_manifest.json` 和独立的 `prepare_inputs.py`，只下载清单中标为 `asset` 的文件，校验大小及 SHA-256。各模型下载脚本保持一致。已有合成输入沿用固定种子，动态模式与 CINN 复用同样的输入。

用 `git worktree list` 定位同级的 `results` 工作树（默认 `../Baidu_HIT_CiNN-results`），尚未创建时按 README 设置。归档前先在该工作树执行 `git pull --ff-only`。离线准备输入时，将 `CINN_INPUT_ROOT` 指向归档工作树的绝对路径。只复制并提交选定模型本次产生的文件，注明脚本提交、平台和运行配置，避免覆盖已有记录。更新输入时先在 `results` 提交，再更新 `main` 对应的固定提交与校验清单。不要提交外部权重、本机配置或凭据。

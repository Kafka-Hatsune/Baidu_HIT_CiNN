# 仓库协作

本仓的日常测试直接在 `main` 上进行。开始工作前与 `github.com/Kafka-Hatsune/Baidu_HIT_CiNN` 的 `origin/main` 对齐，完成后将本次脚本和测试结果提交、推送到同一分支。

模型测试按既有模型目录组织。各模型目录自行包含运行脚本、比较脚本、数据、补丁、说明和 `results/`，运行入口采用 `run_model.sh`、`run_model_cinn.sh`、`run_model_common.sh` 和 `run_model.py`。新增测试代码保持模型目录内自包含，不提取到顶层公共目录。

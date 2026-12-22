# CINN 模型测试归档

本分支保存历史运行记录、固定输入和分词器。日常测试和脚本开发在 [main](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/main) 进行。只需测试脚本时运行以下命令。

```bash
git clone --single-branch --branch main https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN.git
```

## 查阅归档

- 各模型原有的 `results/`、`logs/`、`reference_results/` 和 `full_dataset_reference.json` 仍保留原路径。跨模型结论见[视觉模型报告](reports/vision_models_status_2026-12-09.md)和[实现核查](reports/vision_implementation_audit_2026-12-14.md)。
- 各模型的 `data/`、`assets/` 保存原有样本、清单、配置和分词器。新测试会按固定提交及 SHA-256 取用。原先未上传的权重和外部训练集需要另外准备。
- [EarthFormer 合成输入](earthformer/data/README.md)由固定种子在 CPU 上重新生成，与归档中的 C500 输入哈希一致。
- 此处的脚本与说明保留了[迁移前的实验版本](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/tree/d9b18c1a55343aac5a87443492ceff00753b62d5)，便于复核历史结果。完整旧历史仍能通过本分支访问。

在脚本仓库根目录执行以下命令，在同级目录检出最新的完整归档。

```bash
git clone --single-branch --branch results --depth=1 \
  https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN.git ../Baidu_HIT_CiNN-results
# 核验历史数据需要 NumPy
python3 ../Baidu_HIT_CiNN-results/llama4/compare.py
# 从本地归档准备输入，无需再次下载
CINN_INPUT_ROOT=../Baidu_HIT_CiNN-results python3 llama4/prepare_inputs.py
```

只取单个模型时，可按 [main 的稀疏检出示例](https://github.com/Kafka-Hatsune/Baidu_HIT_CiNN/blob/main/README.md#查看和保存结果) 操作。

## 增加一组结果

1. 在 `main` 运行测试。记录脚本提交、平台、运行配置、输入和权重校验值。
2. 在独立的归档目录执行 `git pull --ff-only`，将筛选过的结果复制到 `<模型>/results/<平台>/<实验>/` 新目录。不要覆盖历史记录，排除本地配置、凭据及权重。
3. 在归档目录内只暂存本次目录，运行 `git diff --cached --stat` 后再提交并推送到 `results`。不要合并两个分支。

更新固定输入时，先在此分支提交，再在 `main` 更新下载脚本引用的提交及对应清单。保留旧提交，确保过去的基准仍能取得相同的文件。

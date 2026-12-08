# 正式 FP32 CINN 训练失败记录

使用与其他正式测试相同的初始权重、数据、训练参数，以及 `MCDNN_TF32_OVERRIDE=0`。在 step 185（从 0 计数，即第 186 次更新）出现 NaN，程序以 exit code 1 中止。`steps.jsonl` 保存 step 0–184，`failure.json` 保存异常；没有 505 步完整训练的 metrics.json、complete 标记或有效 CINN 训练吞吐。

[完整日志](run.log) / [启动精度设置](launch.json) / [异常](data/failure.json) / [逐步 Loss 和分量](data/steps.jsonl)。

日志保存每个 CINN 内核的编译命令和编号。尝试归档运行时生成的 `.cu` 文件时，文件已被运行时清理；本目录不包含这些源码，也不提供空归档作为替代。模型、数据、源码版本和完整启动条件均保留，可重新触发编译。尚未将 NaN 缩减为某一个内核的独立复现，也未宣称已修复整网训练问题。

历史默认数学模式在 step 5 中止；只关闭 Paddle TF32 flags 的第二轮在 step 172 中止。这些不同触发步号保存在各自历史目录，不覆盖原始记录。独立 BCE 算子对照未出现 NaN，不能据此排除完整图的融合、其他反向路径或后续输入问题。

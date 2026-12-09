# MiniCPM3 文档装饰器与 dy2static：隔离复现

2026-12-09 在 MetaX 容器的 Paddle 环境中，以 CPU 执行五组独立进程对照。使用默认静态执行器，没有启用 CINN，也没有进行 GPU 性能采样。保留 `trace-forward.patch` 中两处 RoPE `astype` 改写，仅改变补丁涉及的三处文档装饰器是否保留。

Paddle：`3.5.0.dev20261127+a5742fbc676`，`paddle.version.commit=e104051d09bb378120fd2416a02bb4b03b0d10b7`。

PaddleFormers：`37661f1c716bcb98a7163722430210ddb30576a4`；输入源码 `minicpm3/modeling.py` 的 SHA-256 为 `b37858aa6488c0cfea54af4810b305e27bf618ddf38dc2c0b8b46734550fe4fc`。使用两层 tiny MiniCPM3、词表 2048、FP32、seed 20260922、固定输入 `[1, 64]`、`use_cache=False`、`return_dict=False`、eager attention。此诊断使用固定整数 token 序列和相同 CPU 初始化，独立于原 GSM8K 性能基准。

## 结果

| 保留的装饰器 | eager | `to_static(full_graph=True)` |
| --- | --- | --- |
| 全部三处 | 通过 | `docstring_decorator() takes 1 positional argument but 11 were given` |
| 仅 `MiniCPM3Model.forward` 的 `add_start_docstrings_to_model_forward` | 通过 | 同类错误，传入 10 个参数 |
| 仅 `MiniCPM3ForCausalLM.forward` 的 `add_start_docstrings_to_model_forward` | 通过 | 同类错误，传入 11 个参数 |
| 仅 `MiniCPM3ForCausalLM.forward` 的 `replace_return_docstrings` | 通过 | 同类错误，传入 11 个参数 |
| 全部删除 | 通过 | 通过，与 eager 的最大绝对误差为 0 |

五组 eager 输出逐位一致。结果见 [summary.json](summary.json)；每组目录保存 `run.log`、`result.json`、`eager.npy` 及实际生成的 `transformed/*.py`。通过组另有 `static.npy`。各变体 `result.json` 记录修改后的模型文件哈希。

## 最小复现：只依赖 Paddle

[minimal_doc_decorator.py](../../diagnostics/minimal_doc_decorator.py) 仅有一个空操作装饰器工厂和一个执行 `x + 1` 的 Layer。无需 PaddleFormers、模型权重、GPU 或 CINN。需要保存为 `.py` 文件供 dy2static 读取源码。

从本仓根目录执行：

```bash
source /data/env.sh
python minicpm3/diagnostics/minimal_doc_decorator.py
```

在上述 Paddle 构建中，eager 输出 `[2.0]`，首次调用静态模型时出现 `decorate() takes 1 positional argument but 2 were given`，进程以退出码 1 结束。这是复现目标。

三个独立进程的实测对照：

| 变体 | eager | 静态调用 | 退出码 |
| --- | --- | --- | --- |
| `def doc_only(*docs)`，保留装饰器 | `[2.0]` | `TypeError`：只接受 1 个参数，却收到 2 个 | 1 |
| 只删除 `@doc_only("just documentation")` | `[2.0]` | `[2.0]` | 0 |
| 保留装饰器，只将工厂改成 `def doc_only(doc)` | `[2.0]` | `[2.0]` | 0 |

固定签名的对照尤其说明问题：当转换器额外塞入 `original_forward` 时，固定签名立即拒绝多余参数，触发转换器的正确回退分支；可变参数签名吞下这个额外参数，返回了尚未应用到前向函数的 `decorate(fn)`。三组完整源码、stdout、stderr 和汇总见 [minimal/](minimal/)；标准最小脚本与 `minimal/variadic.py` 逐字节一致。

这是对本次构建的验证，不代表所有 Paddle 版本均存在相同问题。

## 具体原因

这两个装饰器工厂在 eager 下确实只处理文档或返回原函数；它们的返回值都是接受单个 `fn` 参数的 `docstring_decorator`。但 dy2static 会重新处理源码中的装饰器表达式。

该版本 `DecoratorTransformer` 对带参数装饰器先尝试 `factory(original_function, *decorator_args, **decorator_kwargs)`，抛异常才回退到 `factory(*decorator_args, **decorator_kwargs)(original_function)`。这两个工厂分别接受 `*docstr` 和 `*args, **kwargs`，因此第一次调用不会抛异常，返回的是尚未应用到原函数的 `docstring_decorator`。转换后代码随后把 `self`、`input_ids` 等前向参数传给这个只接收一个参数的函数，导致 `TypeError`。

以 `add_start_docstrings_to_model_forward` 为例，省略 dy2static 的变量读取辅助函数后，错误路径是：

```python
# 应有的装饰语义
forward = add_start_docstrings_to_model_forward(DOC)(original_forward)

# 此版本转换器首先尝试的路径；工厂接受可变参数，故这里不抛异常
forward = add_start_docstrings_to_model_forward(original_forward, DOC)

# forward 实际仍是 docstring_decorator(fn)，接收不了全部前向参数
return forward(self, input_ids, ...)
```

本次捕获的生成代码直接保留了该 `try/except` 和错误调用。A100 原基准所用 Paddle 提交中也有相同的转换逻辑，见 [decorator_transformer.py 第 94–137 行](https://github.com/PaddlePaddle/Paddle/blob/10a99906f58b72c55c0948b0309c9d430a390780/python/paddle/jit/dy2static/transformers/decorator_transformer.py#L94-L137)；本次五组运行仅在 MetaX 环境的 CPU 上完成，没有声称已重新执行 A100。

这是指定版本及该转换路径的兼容性问题，不能推广成“所有文档装饰器都必须删除”。现有补丁针对这三处做规避；本次没有修改生产补丁或正式基准结果。

## 复现

在 `minicpm3/` 下执行，`PADDLEFORMERS_DIR` 指向固定提交的原始源码：

```bash
source /data/env.sh
python diagnostics/check_forward_decorators.py \
  --source "$PADDLEFORMERS_DIR" \
  --output /tmp/minicpm3-decorator-audit-new
```

输出目录必须不存在。脚本仅修改临时源码副本，每组使用新进程，并保存 eager 输出、静态输出或完整异常栈。

## 历史失败记录

[historical/metax-cinn-infer-unpatched.log](historical/metax-cinn-infer-unpatched.log) 是 2026-12-08 首次 MiniCPM3 CINN 推理尝试的原始失败日志，来自 `/data/four-model-dec08/attempts/minicpm3-first/cinn-infer/run.log`。其中同样出现 `docstring_decorator() takes 1 positional argument but 11 were given`。对应原始元数据保存在 [historical/run.json](historical/run.json)。此前正式结果目录只保留了修复后的成功运行，本次补充归档该失败证据。

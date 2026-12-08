"""FP32 eager and CINN training and inference for llama_guard4."""
import argparse
import hashlib
import json
import os
import subprocess
import time
import types
from pathlib import Path

import numpy as np
import paddle
from PIL import Image
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
SEED = 20260922


@paddle.jit.not_to_static
def config_get(self, key, default=None):
    return getattr(self, key, default)


class GuardForward(paddle.nn.Layer):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, ids, pixels):
        return self.model(input_ids=ids, pixel_values=pixels, use_cache=False, return_dict=False)[0]


def build_model():
    from paddleformers import transformers as pf
    from tests.transformers.llama4.test_multimodal import get_tiny_config

    config = get_tiny_config()
    config.text_config.vocab_size = 202048
    config.image_token_index = 200092
    config.text_config._attn_implementation = "eager"
    config.text_config.get = types.MethodType(config_get, config.text_config)
    return GuardForward(pf.Llama4ForConditionalGeneration(config))


def compile_model(net):
    # Image packing stays in eager mode. Compile all vision and text blocks.
    for block in [*net.model.vision_model.model.layers, *net.model.language_model.model.layers]:
        block.forward = paddle.jit.to_static(block.forward, full_graph=True, backend="CINN")
    return net


def causal_sample(tokens, *extra):
    tokens = tokens[:65]
    pad = 65 - len(tokens)
    ids = np.array([(tokens + [0] * pad)[:-1]], dtype="int64")
    labels = np.array([tokens[1:] + [-100] * pad], dtype="int64")
    return (ids, *extra), labels


def samples():
    tokenizer = Tokenizer.from_file(str(HERE / "assets/tokenizer.json"))
    rows = []
    with np.load(HERE / "data/images24.npz") as data:
        for image, label in zip(data["images"], data["labels"]):
            desc = tokenizer.encode(f"Image class ID: {int(label)}.", add_special_tokens=False).ids
            pixels = np.asarray(Image.fromarray(image).resize((28, 28)), dtype="float32") / 127.5 - 1
            rows.append(causal_sample([200092, *desc], pixels.transpose(2, 0, 1)[None]))
    return rows


def digest_arrays(arrays):
    digest = hashlib.sha256()
    for name, value in arrays:
        digest.update(str((name, value.shape, str(value.dtype))).encode())
        digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def initialize(net):
    # Paddle CPU RNG differs between some builds. Use NumPy in canonical
    # parameter-name order, retaining norm scales, zero biases and fixed buffers.
    rng = np.random.RandomState(SEED)
    with paddle.no_grad():
        for name, param in sorted(net.named_parameters()):
            if param.stop_gradient:
                continue
            value = param.numpy()
            if value.ndim == 1 and np.all(value == value.flat[0]):
                continue
            param.set_value(rng.normal(0, 0.02, value.shape).astype(value.dtype))
    return digest_arrays((name, v.numpy()) for name, v in sorted(net.state_dict().items()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("dynamic", "cinn"), required=True)
    parser.add_argument("--task", choices=("train", "infer"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, required=True)
    parser.add_argument("--iterations", type=int, required=True)
    args = parser.parse_args()
    if args.warmup < 1 or args.iterations < 1:
        parser.error("warmup and iterations must both be positive")
    src = Path(os.environ["PADDLEFORMERS_DIR"]).resolve()
    marker = src / "SOURCE_COMMIT"
    commit = (marker.read_text().strip() if marker.exists() else
              subprocess.check_output(["git", "-C", str(src), "rev-parse", "HEAD"], text=True).strip())
    expected = (HERE / "paddleformers.commit").read_text().strip()
    if commit != expected:
        raise ValueError(f"Expected PaddleFormers {expected}, got {commit}")
    args.output.mkdir(parents=True, exist_ok=False)
    device = paddle.device.get_device()
    if device.split(":")[0] not in ("gpu", "metax_gpu"):
        raise RuntimeError(f"Expected CUDA or MetaX accelerator, got {device}")

    paddle.set_device("cpu")
    paddle.seed(SEED)
    net = build_model()
    initial_hash = initialize(net)
    paddle.set_device(device)
    paddle.seed(SEED)
    net.to(device=device)
    rows = samples()
    samples_hash = digest_arrays((f"{i}.{j}", x) for i, (xs, y) in enumerate(rows)
                                 for j, x in enumerate((*xs, y)))
    batches = [([paddle.to_tensor(x) for x in xs], paddle.to_tensor(y)) for xs, y in rows]
    training = args.task == "train"
    net.train() if training else net.eval()
    opt = paddle.optimizer.AdamW(learning_rate=2e-5, parameters=net.parameters()) if training else None
    if args.mode == "cinn":
        net = compile_model(net)
    elif not paddle.in_dynamic_mode():
        raise RuntimeError("eager baseline requires dynamic mode")
    meta = dict(model="llama_guard4", mode=args.mode, task=args.task, device=device, seed=SEED,
                warmup=args.warmup, iterations=args.iterations, parameters=sum(int(x.numel()) for x in net.parameters()),
                initial_hash=initial_hash, samples_hash=samples_hash, paddle=paddle.__version__,
                paddle_commit=paddle.version.commit, paddleformers_commit=commit,
                deny_cinn_ops=paddle.get_flags(["FLAGS_deny_cinn_ops"])["FLAGS_deny_cinn_ops"])
    (args.output / "run.json").write_text(json.dumps(meta, indent=2))
    durations, losses = [], []
    with paddle.set_grad_enabled(training):
        for step in range(args.warmup + args.iterations):
            inputs, labels = batches[step % 20 if training else 20]
            paddle.device.synchronize()
            start = time.perf_counter()
            logits = net(*inputs)
            if training:
                loss = paddle.nn.functional.cross_entropy(logits, labels)
                loss.backward()
                opt.step()
                opt.clear_grad()
            paddle.device.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            if step >= args.warmup:
                durations.append(elapsed)
            if training:
                losses.append(float(loss))
                if not np.isfinite(losses[-1]):
                    raise FloatingPointError(f"non-finite loss at step {step+1}")
                if step % 100 == 0:
                    print(f"step={step+1} loss={losses[-1]:.7f}", flush=True)
    result = dict(meta, median_ms=float(np.median(durations)), times_ms=durations)
    if training:
        result.update(loss_last=losses[-1], losses=losses, samples_per_s=1000 / result["median_ms"])
    else:
        logits = logits.numpy()
        if not np.isfinite(logits).all():
            raise FloatingPointError("non-finite inference logits")
        np.save(args.output / "logits.npy", logits)
        result["max_abs_logits"] = float(np.abs(logits).max())
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(f"completed {args.task} {args.mode}, median_ms={result['median_ms']:.4f}", flush=True)


if __name__ == "__main__":
    main()

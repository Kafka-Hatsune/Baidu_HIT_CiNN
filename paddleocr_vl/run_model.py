"""FP32 eager and CINN training and inference for paddleocr_vl."""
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

HERE = Path(__file__).resolve().parent
SEED = 20260922


@paddle.jit.not_to_static
def config_get(self, key, default=None):
    return getattr(self, key, default)


class OCRForward(paddle.nn.Layer):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, ids, pixels, grid, positions):
        return self.model(input_ids=ids, pixel_values=pixels, image_grid_thw=grid,
                          position_ids=positions, use_cache=False, return_dict=False)[0]


def build_model():
    from paddleformers import transformers as pf
    from tests.transformers.paddleocr_vl.test_modeling import PaddleOCRVLModelTester

    config = PaddleOCRVLModelTester(None, vocab_size=256, image_token_id=250,
                                    vision_start_token_id=251, video_token_id=252).get_config()
    config.get = types.MethodType(config_get, config)
    config.vision_config.get = types.MethodType(config_get, config.vision_config)
    return OCRForward(pf.PaddleOCRVLForConditionalGeneration(config))


def compile_model(net):
    # Image packing stays in eager mode. Compile all vision and text blocks.
    for block in [*net.model.visual.vision_model.encoder.layers, *net.model.model.layers]:
        block.forward = paddle.jit.to_static(block.forward, full_graph=True, backend="CINN")
    return net


def samples():
    # Four 14x14 RGB patches make one 28x28 seven-segment digit.
    segments = [(3, 5, 6, 22), (4, 14, 21, 24), (14, 24, 21, 24),
                (23, 26, 6, 22), (14, 24, 4, 7), (4, 14, 4, 7), (12, 15, 6, 22)]
    digits = ["abcdef", "bc", "abdeg", "abcdg", "bcfg", "acdfg",
              "acdefg", "abc", "abcdefg", "abcdfg"]
    for i in range(24):
        digit = i % 10
        image = np.ones((28, 28, 3), dtype="float32")
        for segment in digits[digit]:
            y0, y1, x0, x1 = segments[ord(segment) - ord("a")]
            image[y0:y1, x0+i//10:x1+i//10] = -1
        patches = image.reshape(2, 14, 2, 14, 3).transpose(0, 2, 4, 1, 3).reshape(4, 3, 14, 14)
        ids = np.array([[1, 251, 250, 253, 16 + digit]], dtype="int64")
        positions = np.tile(np.arange(5, dtype="int64"), (3, 1, 1))
        yield (ids, patches, np.array([[1, 2, 2]], dtype="int64"), positions), np.array(
            [[-100, -100, -100, 16 + digit, 2]], dtype="int64")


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
    rows = list(samples())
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
    meta = dict(model="paddleocr_vl", mode=args.mode, task=args.task, device=device, seed=SEED,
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

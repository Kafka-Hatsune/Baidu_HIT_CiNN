"""Reproduce the model's fixed-weight eager/CINN comparison on one accelerator."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time
import traceback

ROOT = Path(__file__).resolve().parent
SOURCE = json.loads((ROOT / "source.json").read_text())
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--mode", choices=("dynamic", "cinn"), required=True)
parser.add_argument("--task", choices=("train", "infer"), required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--warmup", type=int, required=True)
parser.add_argument("--iterations", type=int, required=True)
parser.add_argument("--batch-size", type=int, default=None)
args = parser.parse_args()
assert args.warmup >= 0 and args.iterations > 0
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
os.environ["FLAGS_cublas_allow_tf32"] = "false"
os.environ["FLAGS_cudnn_allow_tf32"] = "false"
os.environ["FLAGS_cudnn_deterministic"] = "true"
os.environ["FLAGS_cudnn_exhaustive_search"] = "false"
os.environ["FLAGS_use_cinn"] = str(args.mode == "cinn").lower()
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import paddle
from paddle import nn
from paddle.base import core

SEED = 20260922


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def state_hash(model):
    value = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        array = tensor.numpy()
        value.update(name.encode())
        value.update(str(array.dtype).encode())
        value.update(str(array.shape).encode())
        value.update(array.tobytes())
    return value.hexdigest()


def strict_load(model, path):
    state = paddle.load(str(path))
    expected = model.state_dict()
    missing, extra = sorted(set(expected) - set(state)), sorted(set(state) - set(expected))
    if missing or extra:
        raise ValueError(f"Checkpoint keys differ: missing={missing}, extra={extra}")
    for key, tensor in expected.items():
        if tuple(tensor.shape) != tuple(state[key].shape):
            raise ValueError(f"Checkpoint shape differs: {key}")
    model.set_state_dict(state)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


MODEL = "dinov3_encoder"
LEARNING_RATE = 2e-6
OUTPUT_NAMES = ("features",)


class Encoder(nn.Layer):
    def __init__(self, backbone, training):
        super().__init__()
        self.backbone = backbone
        self.training_task = training
        if training:
            self.classifier = nn.Linear(384, 1000)
            rng = np.random.RandomState(SEED)
            self.classifier.weight.set_value(rng.normal(0, 0.02, [384, 1000]).astype("float32"))
            self.classifier.bias.set_value(np.zeros(1000, dtype="float32"))

    def forward(self, images, labels=None):
        features = self.backbone(images)[-1]
        if self.training_task:
            logits = self.classifier(features[:, 0, :])
            return nn.functional.cross_entropy(logits, labels)
        return features


def build_model(checkpoint, training):
    import importlib.util
    import sys
    source = Path(os.environ["DINOV3_SOURCE"])
    spec = importlib.util.spec_from_file_location("pinned_dinov3", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    backbone = module.DINOv3_vits16(pretrained=False, class_num=0, out_indices=[-1])
    strict_load(backbone, checkpoint)
    return Encoder(backbone, training), ("full ViT-S/16 encoder + fixed-seed 1000-class linear head, supervised CE" if training
                                        else "full ViT-S/16 encoder, all 201 normalized tokens; no classifier")


def make_batches(batch_size, task):
    with np.load(ROOT / "data/data.npz", allow_pickle=False) as data:
        split = "train" if task == "train" else "val"
        images = data[split + "_x"].astype("float32").transpose(0, 3, 1, 2) / 255
        images = (images - np.array([.485, .456, .406], dtype="float32")[None, :, None, None]) / np.array([.229, .224, .225], dtype="float32")[None, :, None, None]
        labels = data[split + "_y"]
    assert len(images) % batch_size == 0
    batches = []
    for offset in range(0, len(images), batch_size):
        batch = (paddle.to_tensor(images[offset:offset + batch_size]),)
        if task == "train":
            batch += (paddle.to_tensor(labels[offset:offset + batch_size]),)
        batches.append(batch)
    return batches



def main():
    args.output.mkdir(parents=True, exist_ok=False)
    if sha256(args.checkpoint) != SOURCE["weights_sha256"]:
        raise ValueError("Checkpoint SHA-256 does not match source.json")
    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    if sha256(ROOT / "data/data.npz") != manifest["data_sha256"]:
        raise ValueError("Input SHA-256 does not match data/manifest.json")
    device = os.environ.get("PADDLE_DEVICE")
    if not device:
        device = "metax_gpu:0" if "metax_gpu" in paddle.device.get_all_custom_device_type() else "gpu:0"
    paddle.set_device(device)
    math_flags = paddle.get_flags(["FLAGS_cublas_allow_tf32", "FLAGS_cudnn_allow_tf32"])
    assert not any(math_flags.values()), math_flags
    paddle.seed(SEED)
    np.random.seed(SEED)
    batch_size = args.batch_size or (4 if args.task == "train" else 1)
    model, scope = build_model(args.checkpoint, args.task == "train")
    model.train() if args.task == "train" else model.eval()
    batches = make_batches(batch_size, args.task)
    meta = dict(model=MODEL, mode=args.mode, task=args.task, device=device,
                seed=SEED, batch_size=batch_size, warmup=args.warmup, iterations=args.iterations,
                parameters=sum(int(np.prod(p.shape)) for p in model.parameters()), initial_hash=state_hash(model),
                samples_hash=manifest["data_sha256"], checkpoint_sha256=SOURCE["weights_sha256"],
                source_commit=SOURCE["commit"], runner_sha256=sha256(__file__), scope=scope, paddle=paddle.__version__,
                paddle_commit=paddle.version.commit, python=platform.python_version(), numpy=np.__version__,
                flags={key: os.environ.get(key) for key in ("NVIDIA_TF32_OVERRIDE", "FLAGS_use_cinn", "FLAGS_cudnn_deterministic", "FLAGS_cinn_compile_thread_num")},
                math_flags=math_flags,
                deny_cinn_ops=paddle.get_flags(["FLAGS_deny_cinn_ops"])["FLAGS_deny_cinn_ops"])
    if args.task == "train":
        meta.update(optimizer="AdamW", learning_rate=LEARNING_RATE, weight_decay=0.01)
        optimizer = paddle.optimizer.AdamW(learning_rate=LEARNING_RATE, weight_decay=0.01, parameters=model.parameters())
    write_json(args.output / "run.json", meta)
    print("RUN_CONFIG " + json.dumps(meta), flush=True)
    if args.mode == "cinn":
        model = paddle.jit.to_static(model, full_graph=True, backend="CINN",
                                    input_spec=[paddle.static.InputSpec(list(x.shape), x.dtype) for x in batches[0]])
    times, losses = [], []
    def synchronize():
        paddle.device.synchronize(device)
    with (args.output / "steps.jsonl").open("w", buffering=1) as stream:
        for step in range(args.warmup + args.iterations):
            inputs = batches[step % len(batches)] if args.task == "train" else batches[0]
            synchronize()
            start = time.perf_counter()
            if args.task == "train":
                output = model(*inputs)
                loss = output[0] if isinstance(output, (tuple, list)) else output
                loss.backward()
                optimizer.step()
                optimizer.clear_grad()
            else:
                with paddle.no_grad():
                    output = model(*inputs)
            synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            row = dict(step=step, warmup=step < args.warmup, elapsed_ms=elapsed)
            if args.task == "train":
                scalar = float(loss.item())
                if not np.isfinite(scalar):
                    raise FloatingPointError(f"Non-finite loss at step {step}: {scalar}")
                losses.append(scalar)
                row["loss"] = scalar
                if isinstance(output, (tuple, list)):
                    row["loss_components"] = [float(x.item()) for x in output[1:]]
                print(f"step={step} loss={scalar:.9g} ms={elapsed:.6f}", flush=True)
            if step >= args.warmup:
                times.append(elapsed)
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    metrics = dict(meta, median_ms=float(np.median(times)), times_ms=times)
    metrics["samples_per_s"] = batch_size * 1000 / metrics["median_ms"]
    if args.task == "train":
        metrics.update(loss_last=losses[-1], losses=losses, final_state_hash=state_hash(model))
    else:
        outputs = {}
        with paddle.no_grad():
            for sample, inputs in enumerate(batches):
                output = model(*inputs)
                tensors = output if isinstance(output, (tuple, list)) else [output]
                assert len(tensors) == len(OUTPUT_NAMES)
                for name, tensor in zip(OUTPUT_NAMES, tensors):
                    array = tensor.numpy()
                    if not np.isfinite(array).all():
                        raise FloatingPointError(f"Non-finite {name} for sample {sample}")
                    outputs[f"sample{sample}_{name}"] = array
        np.savez_compressed(args.output / "outputs.npz", **outputs)
        primary = [v for k, v in outputs.items() if k.endswith("_" + OUTPUT_NAMES[0])]
        metrics.update(max_abs_output=float(max(np.abs(x).max() for x in primary)),
                       output_shapes={key: list(x.shape) for key, x in outputs.items()})
    write_json(args.output / "metrics.json", metrics)
    print(f"completed {args.task} {args.mode}, median_ms={metrics['median_ms']:.6f}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        if args.output.is_dir():
            write_json(args.output / "failure.json", {"type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc()})
        raise

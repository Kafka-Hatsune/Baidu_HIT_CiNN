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
    # The official converted checkpoint retains the fixed Torch DFL projection.
    # PaddleYOLO implements the same projection as paddle.arange(16), not a parameter.
    projection = state.pop("model.model.23.dfl.conv.weight")
    if tuple(projection.shape) != (1, 16, 1, 1) or not np.array_equal(projection.numpy().reshape(-1), np.arange(16)):
        raise ValueError("Unexpected fixed DFL projection in official checkpoint")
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


MODEL = "yolo11_det"
LEARNING_RATE = 1e-5
OUTPUT_NAMES = ("scores", "distances", "detections", "bbox_num")


class Detector(nn.Layer):
    def __init__(self, detector, training):
        super().__init__()
        self.detector = detector
        self.training_task = training

    def forward(self, images, gt_bbox=None, gt_class=None, pad_gt_mask=None):
        batch = images.shape[0]
        inputs = {"image": images, "im_shape": paddle.full([batch, 2], 640., dtype="float32"),
                  "scale_factor": paddle.ones([batch, 2], dtype="float32"), "num_gpus": 1}
        if self.training_task:
            inputs.update(gt_bbox=gt_bbox, gt_class=gt_class, pad_gt_mask=pad_gt_mask)
            loss = self.detector(inputs)
            return loss["loss"], loss["loss_cls"], loss["loss_iou"], loss["loss_dfl"]
        # Same modules and post_process as YOLO11._forward; retain dense outputs for numerical comparison.
        features = self.detector.backbone(inputs)
        features = self.detector.neck(features, self.detector.for_mot)
        raw = self.detector.yolo_head(features)
        detections, count = self.detector.yolo_head.post_process(raw, im_shape=inputs["im_shape"],
                            scale_factor=inputs["scale_factor"], infer_shape=images.shape[2:])
        return raw[0], raw[1], detections, count


def build_model(checkpoint, training):
    import sys
    source = Path(os.environ["PADDLEYOLO_DIR"])
    if (source / "SOURCE_COMMIT").read_text().strip() != SOURCE["commit"]:
        raise ValueError("PaddleYOLO source commit mismatch")
    sys.path.insert(0, str(source))
    from ppdet.core.workspace import load_config, create
    config = load_config(str(source / "configs/yolo11/yolo11_n_600e_coco.yml"))
    config["norm_type"] = "bn"
    detector = create(config.architecture)
    strict_load(detector, checkpoint)
    assert np.array_equal(detector.yolo_head.proj.numpy(), np.arange(16))
    core._set_prim_forward_blacklist("pd_op.batch_norm", "pd_op.batch_norm_")
    return Detector(detector, training), ("full YOLO11-n detection model and original task-aligned assignment + BCE/CIoU/DFL; single-device BN" if training
                                          else "full YOLO11-n dense prediction, decode and NMS; single-device BN")


def make_batches(batch_size, task):
    with np.load(ROOT / "data/data.npz", allow_pickle=False) as data:
        selection = slice(0, 20) if task == "train" else slice(20, 24)
        images = data["images"][selection].astype("float32").transpose(0, 3, 1, 2) / 255
        targets = [data[key][selection] for key in ("gt_bbox", "gt_class", "pad_gt_mask")]
    assert len(images) % batch_size == 0
    batches = []
    for offset in range(0, len(images), batch_size):
        batch = (paddle.to_tensor(images[offset:offset + batch_size]),)
        if task == "train":
            batch += tuple(paddle.to_tensor(x[offset:offset + batch_size]) for x in targets)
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

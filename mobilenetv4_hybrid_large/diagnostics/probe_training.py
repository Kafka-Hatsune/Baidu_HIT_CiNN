"""Observe the original PaddleClas training loop, outside the compiled network."""
import argparse
import hashlib
import importlib
import json
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np


class StepsCollected(Exception):
    pass


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def fingerprint_model(model, config):
    import paddle
    from ppcls.utils.download import get_weights_path_from_url

    weights = Path(get_weights_path_from_url(config.Global.pretrained_model))
    pretrained = paddle.load(str(weights), return_numpy=True)
    state = hashlib.sha256()
    equal = 0
    different = {}
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.numpy()
        state.update(f"{name}:{value.shape}:{value.dtype}:{digest(value)}\n".encode())
        other = pretrained.get(name)
        if other is not None and np.array_equal(value, other):
            equal += 1
        else:
            different[name] = {
                "model_shape": list(value.shape),
                "checkpoint_shape": list(other.shape) if other is not None else None,
            }
    return {
        "initial_state_sha256": state.hexdigest(),
        "pretrained_file_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "tensors_equal_to_pretrained": equal,
        "tensors_different_from_pretrained": different,
    }


def observe_eager_layers(model, stream, samples):
    import paddle

    def describe(t):
        x = t.numpy()
        return {"shape": list(x.shape), "sha256": digest(x)}

    def attach(name, layer):
        def after_forward(_, inputs, output):
            if isinstance(output, paddle.Tensor):
                x = output.numpy()
                index = len(samples)
                flat = x.ravel()
                samples[f"layer_{index}"] = flat[np.linspace(0, flat.size - 1, 512, dtype=int)]
                event = {"name": name, "type": type(layer).__name__,
                         "inputs": [describe(t) for t in inputs if isinstance(t, paddle.Tensor)],
                         "shape": list(x.shape), "sha256": digest(x)}
                stream.write(json.dumps(event) + "\n")
        layer.register_forward_post_hook(after_forward)

    for name, layer in model.named_sublayers():
        if not list(layer.children()):
            attach(name, layer)


def run(args):
    sys.path.insert(0, str(args.paddleclas.resolve()))
    import paddle
    from ppcls.engine.engine import Engine
    from ppcls.utils import config as config_utils, save_load

    cfg = config_utils.get_config(str(args.config), show=False)
    cfg.Global.update(
        use_cinn=args.mode == "cinn", epochs=32, seed=42, device=args.device,
        eval_during_train=False, print_batch_step=1, save_interval=100000,
        output_dir=str(args.output), uniform_output_enabled=False, use_visualdl=False,
    )
    for split, filename in (("Train", "train.txt"), ("Eval", "val.txt")):
        cfg.DataLoader[split].dataset.update(
            image_root=str(args.dataset), cls_label_path=str(args.dataset / filename)
        )
    cfg.Infer.PostProcess.class_id_map_file = str(args.dataset / "label.txt")
    if args.peak_lr is not None:
        cfg.Optimizer.lr.learning_rate = args.peak_lr
        if args.peak_lr == 0:
            # Paddle LinearWarmup requires end_lr > start_lr. A constant zero
            # cosine keeps optimizer.step and BatchNorm training behavior intact.
            cfg.Optimizer.lr.warmup_epoch = 0
            cfg.Optimizer.lr.eta_min = 0.0
    if args.drop_path is not None:
        cfg.Arch.drop_path_rate = args.drop_path
    args.output.mkdir(parents=True, exist_ok=False)
    trainer = Engine(cfg, mode="train")
    if not 1 <= args.steps <= trainer.iter_per_epoch * cfg.Global.epochs:
        raise ValueError("steps must fit in the original training schedule")
    meta = {
        "mode": args.mode, "paddle": paddle.__version__, "device": str(trainer.device),
        "paddleclas": subprocess.check_output(
            ["git", "-C", str(args.paddleclas), "rev-parse", "HEAD"], text=True
        ).strip(),
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "train_list_sha256": hashlib.sha256((args.dataset / "train.txt").read_bytes()).hexdigest(),
        "seed": cfg.Global.seed, "batch_size": cfg.DataLoader.Train.sampler.batch_size,
        "workers": cfg.DataLoader.Train.loader.num_workers, "peak_lr": cfg.Optimizer.lr.learning_rate,
        "warmup_epochs": cfg.Optimizer.lr.warmup_epoch, "eta_min": cfg.Optimizer.lr.eta_min,
        "drop_path_rate": cfg.Arch.drop_path_rate, "steps_requested": args.steps,
        "iterations_per_epoch": trainer.iter_per_epoch, "schedule_epochs": cfg.Global.epochs,
        "environment": {k: os.environ.get(k) for k in (
            "CUDA_VISIBLE_DEVICES", "FLAGS_cudnn_deterministic", "MCDNN_TF32_OVERRIDE",
            "NVIDIA_TF32_OVERRIDE", "FLAGS_deny_cinn_ops", "FLAGS_cinn_op_blacklist",
        )}, **fingerprint_model(trainer.model, cfg),
    }
    (args.output / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    if args.capture_projections:
        if args.mode != "dynamic" or args.steps != 1:
            raise ValueError("--capture-projections requires --mode dynamic --steps 1")
        def capture(layer, inputs):
            name = "key" if layer is trainer.model.blocks[10].key_proj else "value"
            np.savez_compressed(args.output / f"{name}.npz", x=inputs[0].numpy(), w=layer.weight.numpy())
        for layer in (trainer.model.blocks[10].key_proj, trainer.model.blocks[10].value_proj):
            layer.register_forward_pre_hook(capture)

    # These hooks surround Engine.model(...), optimizer.step() and the logger.
    # They neither replace network operators nor consume random numbers.
    loop = importlib.import_module("ppcls.engine.train.train")
    forward = loop.forward
    log_info = loop.log_info
    optimizer = trainer.optimizer[0]
    opt_step = optimizer.step
    save_load.save_model = lambda *a, **kw: None  # Skip writing "latest" each epoch.
    first_conv = next(p for _, p in trainer.model.named_parameters() if p.ndim == 4)
    head = trainer.model.classifier.weight
    probes = {}
    row = {}
    probe_steps = {0, 1, 2, 3, 4, 5}

    def observe_forward(engine, batch):
        step = engine.global_step - 1
        row.clear()
        row.update(
            step=step, samples=int(batch[0].shape[0]), lr_used=float(optimizer.get_lr()),
            image_sha256=digest(batch[0].numpy()), label_sha256=digest(batch[1].numpy()),
        )
        out = forward(engine, batch)
        if step in probe_steps:
            probes[f"logits_{step}"] = out.numpy()
        return out

    def observe_optimizer_step(*a, **kw):
        step = trainer.global_step - 1
        if step in probe_steps:
            for name, param, stride in (("stem", first_conv, 1), ("head_sample", head, 127)):
                probes[f"{name}_grad_{step}"] = param.grad.numpy().ravel()[::stride].copy()
                probes[f"{name}_weight_{step}"] = param.numpy().ravel()[::stride].copy()
        return opt_step(*a, **kw)

    def observe_log(engine, batch_size, epoch_id, iter_id):
        log_info(engine, batch_size, epoch_id, iter_id)
        meter = engine.output_info["loss"]
        row.update(epoch=epoch_id, batch_in_epoch=iter_id,
                   raw_loss=float(meter.val), logged_loss=float(meter.avg))
        trace.write(json.dumps(row) + "\n")
        if engine.global_step == args.steps:
            raise StepsCollected

    loop.forward = observe_forward
    loop.log_info = observe_log
    optimizer.step = observe_optimizer_step
    with ExitStack() as stack:
        trace = stack.enter_context((args.output / "steps.jsonl").open("x", buffering=1))
        layer_samples = {}
        if args.layer_trace:
            if args.mode != "dynamic" or args.steps != 1:
                raise ValueError("--layer-trace requires --mode dynamic --steps 1")
            layers = stack.enter_context((args.output / "layers.jsonl").open("x"))
            observe_eager_layers(trainer.model, layers, layer_samples)
        try:
            trainer.train()
        except StepsCollected:
            np.savez_compressed(args.output / "early-probes.npz", **probes)
            if layer_samples:
                np.savez_compressed(args.output / "layer-samples.npz", **layer_samples)
        else:
            raise RuntimeError("training ended before the requested step")


if __name__ == "__main__":
    model_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paddleclas", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=model_dir / "train_config.yaml")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--device", choices=("metax_gpu", "gpu"), required=True)
    parser.add_argument("--mode", choices=("dynamic", "cinn"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--peak-lr", type=float)
    parser.add_argument("--drop-path", type=float)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--layer-trace", action="store_true")
    parser.add_argument("--capture-projections", action="store_true")
    run(parser.parse_args())

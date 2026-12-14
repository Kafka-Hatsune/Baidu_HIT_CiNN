"""Repeat real train-mode forward/backward at a fixed state, without optimizer updates."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np


def digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def flatten(value, prefix=""):
    if isinstance(value, dict):
        for k in sorted(value):
            yield from flatten(value[k], f"{prefix}/{k}")
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            yield from flatten(item, f"{prefix}/{i}")
    elif isinstance(value, (paddle.Tensor, np.ndarray)):
        yield prefix, value.numpy() if isinstance(value, paddle.Tensor) else value


def fingerprint(tensors):
    result = hashlib.sha256()
    for name, value in sorted(tensors.items()):
        result.update(f"{name}:{value.shape}:{value.dtype}:{digest(value)}\n".encode())
    return result.hexdigest()


def tensor_info(tensors):
    return {k: {"sha256": digest(v), "shape": list(v.shape), "dtype": str(v.dtype)}
            for k, v in tensors.items()}


def difference(x, y):
    delta = x.astype("float64") - y
    return {"max_abs": float(np.max(np.abs(delta))),
            "relative_l2": float(np.linalg.norm(delta) / max(np.linalg.norm(x.astype("float64")), 1e-30)),
            "different_elements": int(np.count_nonzero(x != y))}


def audit(model, batch, execute):
    model.train()
    initial = {k: v.numpy().copy() for k, v in model.state_dict().items()}
    state_hash = fingerprint(initial)
    feeds = dict(flatten(batch))
    if not feeds or not initial:
        raise RuntimeError("Missing batch or model")
    report = {"paddle": paddle.__version__, "commit": paddle.version.commit,
              "device": str(paddle.get_device()), "model": type(model).__name__,
              "mode": args.mode, "seed": args.seed, "batch_index": args.batch_index,
              "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
              "flags": {k: v for k, v in os.environ.items() if k.startswith(("FLAGS_", "MCDNN_", "NVIDIA_TF32", "CINN_TRAIN"))},
              "inputs": tensor_info(feeds), "input_sha256": fingerprint(feeds),
              "initial_state_sha256": state_hash, "state_tensors": len(initial), "trials": []}
    reference = {}
    for step in range(args.repeats):
        model.clear_gradients(set_to_zero=False)
        for name, tensor in model.state_dict().items():
            tensor.set_value(initial[name])
        loaded = fingerprint({k: v.numpy() for k, v in model.state_dict().items()})
        if loaded != state_hash or fingerprint(dict(flatten(batch))) != report["input_sha256"]:
            raise ValueError("State or input changed before replay")
        random.seed(args.seed)
        np.random.seed(args.seed)
        paddle.seed(args.seed)
        print("AUDIT_BEGIN", step, flush=True)
        prediction, losses = execute()
        losses["loss"].backward()
        observed = {"out" + k: v.copy() for k, v in flatten(prediction)}
        observed.update({"grad/" + k: v.grad.numpy().copy()
                         for k, v in model.named_parameters() if v.grad is not None})
        values = {k: float(v.reshape(-1)[0]) for k, v in flatten(losses) if v.size == 1}
        if not observed or not any(k.startswith("grad/") for k in observed):
            raise RuntimeError("No gradients")
        if not all(np.isfinite(x).all() for x in observed.values()) or not np.isfinite(list(values.values())).all():
            raise ValueError("Non-finite output, loss or gradient")
        print("AUDIT_END", step, values, flush=True)
        if step == 0:
            reference = observed
            np.savez(args.output / "first.npz", **reference)
            report["first"] = tensor_info(reference)
        if reference.keys() != observed.keys():
            raise ValueError("Inconsistent tensor names")
        changed = {k: difference(reference[k], v) for k, v in observed.items()
                   if digest(v) != report["first"][k]["sha256"]}
        report["trials"].append({"trial": step, "state_sha256": loaded, "losses": values,
                                 "result_sha256": fingerprint(observed), "changed": changed})
        (args.output / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("AUDIT_COMPLETE", len(report["trials"]), flush=True)


def select_batch(loader):
    iterator = iter(loader)
    for _ in range(args.batch_index):
        next(iterator)
    return next(iterator)


def run():
    import yaml
    from ppocr.utils.logging import get_logger
    from ppocr.utils.utility import set_seed
    import tools.train as train
    import tools.program as program

    config = yaml.safe_load(args.config.read_text())
    config["Global"].update(distributed=False, use_amp=False, to_static=args.mode != "dynamic",
                            seed=args.seed, save_model_dir=str(args.output), use_visualdl=False)
    config["Eval"] = None
    config["Train"]["loader"]["num_workers"] = 0
    set_seed(args.seed)

    def inspect_batch(config, train_loader, valid_loader, device, model, loss_class, optimizer,
                      *unused, **kwargs):
        for _, layer in model.named_sublayers():
            if isinstance(layer, paddle.nn.Dropout):
                layer.p = 0.0
            if hasattr(layer, "drop_prob"):
                layer.drop_prob = 0.0
        state = args.fixture / "initial.pdparams"
        manifest = json.loads((args.fixture / "manifest.json").read_text())
        if hashlib.sha256(state.read_bytes()).hexdigest() != manifest["initial_state_sha256"]:
            raise ValueError("OCR initial weights mismatch")
        model.set_state_dict(paddle.load(str(state)))
        with np.load(args.batches / "train" / f"{args.batch_index:05d}.npz") as data:
            batch = [paddle.to_tensor(data[f"input_{i}"]) for i in range(len(data.files))]

        def execute():
            preds = model(batch[0], data=batch[1:])
            return preds, loss_class(preds, batch)

        audit(model, batch, execute)

    program.train = inspect_batch
    train.main(config, paddle.set_device("metax_gpu:0"), get_logger(), None)



if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["dynamic", "cinn", "grid-off"], required=True)
    parser.add_argument("--config", type=Path, default=root / "results/metax-c500/retest-2026-12-11/replay/dynamic/config.yaml")
    parser.add_argument("--upstream", type=Path, default=Path("/data/PaddleX-release-3.7/paddlex/repo_manager/repos/PaddleOCR"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-index", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1024)
    previous = Path("/data/Baidu_HIT_CiNN/ppocrv4_server_rec/results")
    parser.add_argument("--fixture", type=Path, default=previous / "alignment-diagnostic-2026-12-09/fixture")
    parser.add_argument("--batches", type=Path, default=previous / "alignment-2026-12-09/batches")
    args = parser.parse_args()
    args.fixture, args.batches = args.fixture.resolve(), args.batches.resolve()
    if args.repeats < 2 or args.batch_index < 0:
        parser.error("Need at least two repetitions and a non-negative batch index")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    args.config = args.config.resolve()
    args.upstream = args.upstream.resolve()
    sys.path.insert(0, str(args.upstream))
    os.chdir(args.upstream)
    for key in ("FLAGS_prim_forward_blacklist", "FLAGS_deny_cinn_ops", "FLAGS_cinn_op_blacklist"):
        os.environ.pop(key, None)
    os.environ.update(MCDNN_TF32_OVERRIDE="0", NVIDIA_TF32_OVERRIDE="0",
                      FLAGS_cudnn_allow_tf32="false", FLAGS_cublas_allow_tf32="false",
                      FLAGS_cudnn_deterministic="true", FLAGS_embedding_deterministic="1",
                      CINN_TRAIN_SEED=str(args.seed), FLAGS_cinn_enable_grid_reduce="0" if args.mode == "grid-off" else "1",
                      FLAGS_use_cinn="0" if args.mode == "dynamic" else "1",
                      FLAGS_prim_all="false" if args.mode == "dynamic" else "true",
                      PADDLE_PDX_DISABLE_DEV_MODEL_WL="true")
    import paddle
    paddle.set_device("metax_gpu:0")
    run()

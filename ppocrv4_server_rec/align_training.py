#!/usr/bin/env python3
"""Capture an OCR epoch before training, then replay its exact tensors.

Both backends use the installed PaddleOCR model, MultiLoss, Adam and evaluator.
Data generation runs separately from compilation and model RNG consumption.
This is an accuracy experiment, not a data-loader or throughput benchmark.
"""
import argparse
import copy
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def array_sha(arrays):
    h = hashlib.sha256()
    for value in arrays:
        h.update(str(value.dtype).encode())
        h.update(json.dumps(list(value.shape)).encode())
        h.update(value.tobytes(order="C"))
    return h.hexdigest()


def state_sha(model):
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["capture", "run"])
    p.add_argument("--ocr", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--batches", type=Path, required=True)
    p.add_argument("--seed", type=int, default=1024)
    p.add_argument("--fixture", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--mode", choices=["dynamic", "cinn"], default="dynamic")
    p.add_argument("--dropout", choices=["keep", "off"], default="keep")
    p.add_argument("--rng", choices=["global", "per-step"], default="global",
                   help="Reset the Paddle/NumPy/Python seed before each step to isolate shape-specific RNG state")
    p.add_argument("--steps", type=int, help="Diagnostic prefix only; omit for a complete epoch")
    p.add_argument("--benchmark", action="store_true",
                   help="Measure training throughput on a balanced set of device-resident replay batches")
    p.add_argument("--check-gradients", action="store_true",
                   help="Record per-parameter gradient statistics and stop before a nonfinite update")
    p.add_argument("--dynamic-height", action="store_true",
                   help="Declare the multi-scale image height dynamic in PaddleOCR's InputSpec")
    p.add_argument("--native-bn", action="store_true",
                   help="Keep BatchNorm forward and backward outside primitive decomposition")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.action == "run" and (a.fixture is None or a.output is None):
        p.error("run requires --fixture and --output")
    if a.steps is not None and a.steps < 1:
        p.error("steps must be positive")
    if a.benchmark and (a.action != "run" or a.steps is not None or a.check_gradients or a.rng != "global"):
        p.error("--benchmark requires a run with global RNG and without prefix or gradient diagnostics")
    os.environ.update({
        "CINN_TRAIN_SEED": str(a.seed),
        "FLAGS_use_cinn": "1" if a.action == "run" and a.mode == "cinn" else "0",
        "FLAGS_prim_all": "true" if a.action == "run" and a.mode == "cinn" else "false",
        "FLAGS_cudnn_deterministic": "true", "FLAGS_embedding_deterministic": "1",
        "FLAGS_cudnn_allow_tf32": "false", "FLAGS_cublas_allow_tf32": "false",
        "NVIDIA_TF32_OVERRIDE": "0", "MCDNN_TF32_OVERRIDE": "0",
    })
    if a.native_bn:
        blocked = set(filter(None, os.environ.get("FLAGS_prim_forward_blacklist", "").split(";")))
        os.environ["FLAGS_prim_forward_blacklist"] = ";".join(sorted(blocked | {"pd_op.batch_norm", "pd_op.batch_norm_"}))
    sys.path.insert(0, str(a.ocr.resolve()))
    import numpy as np
    import cv2
    import paddle
    if a.native_bn:
        paddle.base.core._set_prim_backward_blacklist("batch_norm", "batch_norm_", "batch_norm_grad")
    import yaml
    from ppocr.data import build_dataloader
    from ppocr.utils.logging import get_logger
    from ppocr.utils.utility import set_seed

    logger = get_logger()
    config = yaml.safe_load(a.config.read_text())
    config["Global"].update({"seed": a.seed, "distributed": False, "use_amp": False,
                              "log_smooth_window": 1, "print_batch_step": 1, "use_visualdl": False})
    for split in ["Train", "Eval"]:
        config[split]["loader"]["num_workers"] = 0
    source_files = {str(f.relative_to(a.ocr)): file_sha(f)
                    for part in ["ppocr", "tools"] for f in sorted((a.ocr / part).rglob("*.py"))}
    source_hash = hashlib.sha256(json.dumps(source_files, sort_keys=True).encode()).hexdigest()
    environment = {"python": sys.version, "numpy": np.__version__, "opencv": cv2.__version__,
                   "paddle": paddle.__version__, "paddle_commit": paddle.version.commit,
                   "source_tree_sha256": source_hash, "entry_sha256": file_sha(__file__),
                   "flags": {k: v for k, v in os.environ.items() if k.startswith(("FLAGS_", "MCDNN_")) or k in
                             ["NVIDIA_TF32_OVERRIDE", "MCDNN_TF32_OVERRIDE", "CINN_TRAIN_SEED", "CUDA_VISIBLE_DEVICES"]}}
    if a.action == "capture":
        a.batches.mkdir(parents=True, exist_ok=False)
        paddle.set_device("cpu")
        manifest = {"seed": a.seed, "environment": environment, "splits": {},
                    "scope": "CPU-generated complete train and validation tensor streams; no optimizer steps"}
        (a.batches / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        write_json(a.batches / "source-files.json", source_files)
        for split in ["Train", "Eval"]:
            set_seed(a.seed)
            loader = build_dataloader(copy.deepcopy(config), split, paddle.CPUPlace(), logger)
            dest = a.batches / split.lower()
            dest.mkdir()
            rows = []
            for index, batch in enumerate(loader):
                values = [x.numpy() for x in batch]
                name = f"{index:05d}.npz"
                np.savez_compressed(dest / name, **{f"input_{i}": x for i, x in enumerate(values)})
                rows.append({"file": f"{split.lower()}/{name}", "tensor_sha256": array_sha(values),
                             "shapes": [list(x.shape) for x in values],
                             "dtypes": [str(x.dtype) for x in values]})
                if (index + 1) % 100 == 0:
                    print(f"CAPTURE {split} {index + 1}/{len(loader)}", flush=True)
            if len(rows) != len(loader):
                raise ValueError("Captured fewer batches than the dataset declares")
            manifest["splits"][split] = {
                "dataset_size": len(loader.dataset), "batches": len(rows),
                "samples_including_padding": sum(r["shapes"][0][0] for r in rows), "rows": rows,
                "stream_sha256": hashlib.sha256("".join(r["tensor_sha256"] for r in rows).encode()).hexdigest(),
            }
        write_json(a.batches / "manifest.json", manifest)
        print("CAPTURE_COMPLETE " + json.dumps({k: {s: v[s] for s in ["batches", "dataset_size", "stream_sha256"]}
                                               for k, v in manifest["splits"].items()}), flush=True)
        return

    a.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((a.batches / "manifest.json").read_text())
    if manifest["seed"] != a.seed or manifest["environment"]["source_tree_sha256"] != source_hash:
        raise ValueError("Capture seed or source tree differs from training")
    fixture = json.loads((a.fixture / "manifest.json").read_text())
    if file_sha(a.fixture / "initial.pdparams") != fixture["initial_state_sha256"]:
        raise ValueError("Initial state file fingerprint differs")
    # Use the configuration that generated the batch stream, preserving the
    # original optimizer, architecture, dictionary and multi-scale epoch length.
    config = yaml.safe_load((a.batches / "config.yaml").read_text())
    config["Global"].update({"to_static": a.mode == "cinn", "save_model_dir": str(a.output),
                              "pretrained_model": None, "checkpoints": "",
                              "use_gpu": a.device.startswith("gpu"),
                              "use_metax_gpu": a.device.startswith("metax_gpu")})
    if a.dynamic_height:
        config["Global"]["d2s_train_image_shape"][1] = -1
    device = paddle.set_device(a.device)
    set_seed(a.seed)
    import tools.train as train
    import tools.program as program

    class DatasetSize:
        need_reset = False

        def __init__(self, size):
            self.size = size

        def __len__(self):
            return self.size

    class ReplayLoader:
        def __init__(self, split):
            self.spec = manifest["splits"][split]
            self.dataset = DatasetSize(self.spec["dataset_size"])
            self.seen = []

        def __len__(self):
            return self.spec["batches"]

        def __iter__(self):
            self.seen = []
            for row in self.spec["rows"]:
                with np.load(a.batches / row["file"]) as data:
                    values = [data[f"input_{i}"] for i in range(len(data.files))]
                digest = array_sha(values)
                if digest != row["tensor_sha256"]:
                    raise ValueError("Replay tensor fingerprint differs: " + row["file"])
                self.seen.append(digest)
                yield [paddle.to_tensor(x) for x in values]

    train.build_dataloader = lambda _config, split, *_args, **_kwargs: ReplayLoader(split)

    def aligned_epoch(config, train_loader, valid_loader, device, model, loss_class, optimizer,
                      lr_scheduler, post_process_class, eval_class, *unused, **kwargs):
        model.set_state_dict(paddle.load(str(a.fixture / "initial.pdparams")))
        model.train()
        stochastic = []
        for name, layer in model.named_sublayers():
            if isinstance(layer, paddle.nn.Dropout):
                stochastic.append({"name": name, "p": layer.p})
                if a.dropout == "off":
                    layer.p = 0.0
            elif hasattr(layer, "drop_prob"):
                stochastic.append({"name": name, "p": layer.drop_prob})
                if a.dropout == "off":
                    layer.drop_prob = 0.0
        metadata = {"mode": a.mode, "device": a.device, "dropout": a.dropout, "seed": a.seed,
                    "rng": a.rng, "requested_steps": a.steps,
                    "check_gradients": a.check_gradients, "dynamic_height": a.dynamic_height,
                    "native_bn": a.native_bn,
                    "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "environment": environment, "initial_state_file_sha256": fixture["initial_state_sha256"],
                    "loaded_initial_state_sha256": state_sha(model), "stochastic_layers": stochastic,
                    "streams": {k: {s: v[s] for s in ["batches", "dataset_size", "stream_sha256"]}
                                for k, v in manifest["splits"].items()},
                    "optimizer": config["Optimizer"], "architecture": config["Architecture"],
                    "scope": "Complete one-epoch tensor replay with original multi-scale batches, MultiLoss, Adam and validation; not a throughput benchmark"}
        if a.benchmark:
            metadata["scope"] = "Training throughput with real multi-scale inputs preloaded on the device"
        write_json(a.output / "metadata.json", metadata)
        (a.output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        set_seed(a.seed)
        if a.benchmark:
            from benchmark_training import measure_training
            result = measure_training(train_loader, model, loss_class, optimizer, lr_scheduler)
            write_json(a.output / "benchmark.json", result)
            print("BENCHMARK_COMPLETE " + json.dumps(result), flush=True)
            return
        rows = []
        with (a.output / "trace.jsonl").open("w") as log:
            for index, batch in enumerate(train_loader):
                if a.rng == "per-step":
                    set_seed(a.seed + index)
                start = time.monotonic()
                preds = model(batch[0], data=batch[1:])
                losses = loss_class(preds, batch)
                losses["loss"].backward()
                if a.check_gradients:
                    stats = []
                    for name, param in model.named_parameters():
                        if param.grad is None:
                            continue
                        value = param.grad.numpy()
                        stats.append({"name": name, "finite": bool(np.isfinite(value).all()),
                                      "max_abs": float(np.max(np.abs(value))),
                                      "l2": float(np.linalg.norm(value.astype(np.float64)))})
                    with (a.output / "gradients.jsonl").open("a") as gradients:
                        gradients.write(json.dumps({"step": index + 1, "parameters": stats}) + "\n")
                    bad = [r["name"] for r in stats if not r["finite"]]
                    if bad:
                        raise ValueError(f"Nonfinite gradients before optimizer step {index + 1}: {bad}")
                row = {"step": index + 1, "lr": optimizer.get_lr(), "batch_size": int(batch[0].shape[0]),
                       "input_sha256": train_loader.seen[-1],
                       **{k: float(v.numpy().reshape(-1)[0]) for k, v in losses.items()}}
                if not all(np.isfinite(row[k]) for k in ["loss", "CTCLoss", "NRTRLoss"]):
                    raise ValueError(f"Nonfinite loss: {row}")
                optimizer.step()
                optimizer.clear_grad()
                lr_scheduler.step()
                row["seconds"] = time.monotonic() - start
                rows.append(row)
                log.write(json.dumps(row) + "\n")
                log.flush()
                print("ALIGN_STEP " + json.dumps(row), flush=True)
                if a.steps is not None and len(rows) >= a.steps:
                    break
        write_json(a.output / "trace.json", rows)
        if a.steps is not None and len(rows) < manifest["splits"]["Train"]["batches"]:
            write_json(a.output / "completed.json", {"status": "diagnostic-prefix", "steps": len(rows)})
            return
        if len(rows) != manifest["splits"]["Train"]["batches"]:
            raise ValueError("Incomplete epoch")
        paddle.save(model.state_dict(), str(a.output / "final.pdparams"))
        metrics = program.eval(model, valid_loader, post_process_class, eval_class,
                               model_type="rec", extra_input=True)
        if len(valid_loader.seen) != len(valid_loader):
            raise ValueError("Incomplete validation")
        write_json(a.output / "validation.json", metrics)
        result = {"status": "ok", "steps": len(rows), "validation_batches": len(valid_loader),
                  "train_consumed_stream_sha256": hashlib.sha256("".join(train_loader.seen).encode()).hexdigest(),
                  "eval_consumed_stream_sha256": hashlib.sha256("".join(valid_loader.seen).encode()).hexdigest(),
                  "final_state_sha256": state_sha(model), "validation": metrics,
                  "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                  "tail50_raw_loss_mean": float(np.mean([r["loss"] for r in rows[-50:]]))}
        write_json(a.output / "completed.json", result)
        print("ALIGN_COMPLETE " + json.dumps(result), flush=True)

    program.train = aligned_epoch
    train.main(config, device, logger, None)


if __name__ == "__main__":
    main()

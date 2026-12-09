#!/usr/bin/env python3
"""Capture/replay one real OCR batch and initial state for numerical diagnosis.

Runs the installed PaddleOCR model/loss/optimizer setup. Does not edit that
installation. Repeats a frozen batch, so these are diagnostic losses rather
than a replacement for the multi-scale epoch benchmark.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ocr", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--mode", choices=["dynamic", "cinn"], required=True)
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--capture", action="store_true")
    p.add_argument("--dropout", choices=["keep", "off"], default="off")
    p.add_argument("--tf32", choices=["off", "default"], default="off")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--seed", type=int, default=1024)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.steps < 1:
        p.error("--steps must be positive")
    a.output.mkdir(parents=True, exist_ok=False)
    os.environ.update({"FLAGS_use_cinn": "1" if a.mode == "cinn" else "0",
                       "FLAGS_prim_all": "true" if a.mode == "cinn" else "false",
                       "FLAGS_cudnn_deterministic": "true", "FLAGS_embedding_deterministic": "1",
                       "CINN_TRAIN_SEED": str(a.seed)})
    tf32_off = {"FLAGS_cudnn_allow_tf32": "false", "FLAGS_cublas_allow_tf32": "false",
                "NVIDIA_TF32_OVERRIDE": "0", "MCDNN_TF32_OVERRIDE": "0"}
    for key, value in tf32_off.items():
        if a.tf32 == "off":
            os.environ[key] = value
        else:
            os.environ.pop(key, None)
    sys.path.insert(0, str(a.ocr.resolve()))
    import numpy as np
    import paddle
    import yaml
    from ppocr.utils.logging import get_logger
    from ppocr.utils.utility import set_seed
    import tools.train as train
    import tools.program as program

    config = yaml.safe_load(a.config.read_text())
    config["Global"].update({"distributed": False, "to_static": a.mode == "cinn",
                              "use_amp": False, "log_smooth_window": 1,
                              "save_model_dir": str(a.output), "use_visualdl": False})
    config["Train"]["loader"]["num_workers"] = 0
    config["Eval"] = None
    device = paddle.set_device(a.device)
    set_seed(a.seed)
    logger = get_logger()

    def probe(config, train_loader, valid_loader, device, model, loss_class, optimizer,
              lr_scheduler, *unused, **kwargs):
        model.train()
        stochastic = []
        for name, layer in model.named_sublayers():
            if isinstance(layer, paddle.nn.Dropout):
                stochastic.append({"name": name, "type": type(layer).__name__, "p": layer.p})
                if a.dropout == "off":
                    layer.p = 0.0
            elif hasattr(layer, "drop_prob"):
                stochastic.append({"name": name, "type": type(layer).__name__, "p": layer.drop_prob})
                if a.dropout == "off":
                    layer.drop_prob = 0.0
        if a.capture:
            a.fixture.mkdir(parents=True, exist_ok=False)
            batch = next(iter(train_loader))
            np.savez(a.fixture / "batch.npz", **{f"input_{i}": x.numpy() for i, x in enumerate(batch)})
            paddle.save(model.state_dict(), str(a.fixture / "initial.pdparams"))
            manifest = {"batch_sha256": sha(a.fixture / "batch.npz"),
                        "initial_state_sha256": sha(a.fixture / "initial.pdparams"),
                        "seed": a.seed, "capture_device": a.device}
            (a.fixture / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        manifest = json.loads((a.fixture / "manifest.json").read_text())
        for filename, key in [("batch.npz", "batch_sha256"), ("initial.pdparams", "initial_state_sha256")]:
            if sha(a.fixture / filename) != manifest[key]:
                raise ValueError(f"Fixture fingerprint changed: {filename}")
        model.set_state_dict(paddle.load(str(a.fixture / "initial.pdparams")))
        with np.load(a.fixture / "batch.npz") as data:
            batch = [paddle.to_tensor(data[f"input_{i}"]) for i in range(len(data.files))]
        initial_hash = hashlib.sha256()
        for name, tensor in sorted(model.state_dict().items()):
            initial_hash.update(name.encode())
            initial_hash.update(tensor.numpy().tobytes())
        metadata = {"mode": a.mode, "device": a.device, "dropout": a.dropout, "tf32": a.tf32,
                    "entry_sha256": sha(__file__), "config_sha256": sha(a.config),
                    "paddle": paddle.__version__, "paddle_commit": paddle.version.commit,
                    "numpy": np.__version__, "python": sys.version,
                    "fixture": manifest, "loaded_state_tensor_sha256": initial_hash.hexdigest(),
                    "input_shapes": [list(x.shape) for x in batch], "stochastic_layers": stochastic,
                    "source_sha256": {name: sha(a.ocr / name) for name in ["tools/train.py", "tools/program.py",
                                        "ppocr/data/simple_dataset.py", "ppocr/data/multi_scale_sampler.py"]},
                    "flags": {k: v for k, v in os.environ.items() if k.startswith("FLAGS_") or
                              k in ["NVIDIA_TF32_OVERRIDE", "MCDNN_TF32_OVERRIDE", "CINN_TRAIN_SEED"]},
                    "scope": "Frozen batch, train-mode BatchNorm, real MultiLoss/Adam; not a full epoch or accuracy acceptance"}
        (a.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        set_seed(a.seed)
        traces = []
        for step in range(a.steps):
            start = time.monotonic()
            preds = model(batch[0], data=batch[1:])
            losses = loss_class(preds, batch)
            losses["loss"].backward()
            if step == 0:
                arrays = {"pred_" + k: v.numpy() for k, v in preds.items() if isinstance(v, paddle.Tensor)}
                arrays.update({"grad_" + name: v.grad.numpy() for name, v in model.named_parameters() if v.grad is not None})
                np.savez(a.output / "first_forward_backward.npz", **arrays)
            row = {"step": step + 1, "lr": optimizer.get_lr(),
                   **{k: float(v.numpy().reshape(-1)[0]) for k, v in losses.items()}}
            if not all(np.isfinite(v) for v in row.values()):
                raise ValueError(f"Nonfinite loss: {row}")
            optimizer.step()
            optimizer.clear_grad()
            lr_scheduler.step()
            row["seconds"] = time.monotonic() - start
            traces.append(row)
            (a.output / "trace.json").write_text(json.dumps(traces, indent=2) + "\n")
            print("PROBE_STEP " + json.dumps(row), flush=True)
        (a.output / "completed.json").write_text(json.dumps({"steps": len(traces), "status": "ok"}) + "\n")

    program.train = probe
    train.main(config, device, logger, None)


if __name__ == "__main__":
    main()

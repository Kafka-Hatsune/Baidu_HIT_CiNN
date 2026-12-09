#!/usr/bin/env python3
"""Trace NRTR inputs and outputs in one native forward pass with a frozen fixture.

Run in separate processes and compare event-array hashes. No optimizer update
or backward call is made. Hooks synchronize tensors and may affect scheduling.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["ocr", "config", "fixture", "output"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    os.environ.update({"FLAGS_use_cinn": "0", "FLAGS_prim_all": "false",
                       "FLAGS_cudnn_deterministic": "true", "FLAGS_embedding_deterministic": "1",
                       "FLAGS_cudnn_allow_tf32": "false", "FLAGS_cublas_allow_tf32": "false",
                       "MCDNN_TF32_OVERRIDE": "0", "NVIDIA_TF32_OVERRIDE": "0",
                       "MCDNN_USE_DETERMINISTIC_ALGO": "1", "CINN_TRAIN_SEED": "1024"})
    sys.path.insert(0, str(a.ocr))
    import numpy as np
    import paddle
    import yaml
    import tools.train as train
    import tools.program as program
    from ppocr.utils.logging import get_logger
    from ppocr.utils.utility import set_seed

    config = yaml.safe_load(a.config.read_text())
    config["Global"].update({"distributed": False, "to_static": False, "use_amp": False,
                              "save_model_dir": str(a.output), "use_visualdl": False})
    config["Train"]["loader"]["num_workers"] = 0
    config["Eval"] = None
    device = paddle.set_device(a.device)
    set_seed(1024)

    def probe(config, train_loader, valid_loader, device, model, *unused, **kwargs):
        fixture = json.loads((a.fixture / "manifest.json").read_text())
        for f, key in [("batch.npz", "batch_sha256"), ("initial.pdparams", "initial_state_sha256")]:
            if sha(a.fixture / f) != fixture[key]:
                raise ValueError("Fixture mismatch: " + f)
        model.set_state_dict(paddle.load(str(a.fixture / "initial.pdparams")))
        model.train()
        with np.load(a.fixture / "batch.npz") as data:
            batch = [paddle.to_tensor(data[f"input_{i}"]) for i in range(len(data.files))]
        arrays, events = {}, []

        def record(name, values):
            def visit(value, suffix):
                if isinstance(value, paddle.Tensor):
                    arr = value.numpy()
                    key = f"event_{len(events):04d}"
                    arrays[key] = arr
                    events.append({"key": key, "name": name + suffix, "shape": list(arr.shape),
                                   "dtype": str(arr.dtype), "sha256": hashlib.sha256(arr.tobytes()).hexdigest()})
                elif isinstance(value, (list, tuple)):
                    for i, v in enumerate(value):
                        visit(v, f"{suffix}.{i}")
                elif isinstance(value, dict):
                    for k, v in value.items():
                        visit(v, f"{suffix}.{k}")
            visit(values, "")

        handles = []
        for name, layer in model.named_sublayers():
            if name.startswith("head.gtc_head"):
                def hook(layer, inputs, output, name=name):
                    record(name + ":input", inputs)
                    record(name + ":output", output)
                handles.append(layer.register_forward_post_hook(hook))
        set_seed(1024)
        with paddle.no_grad():
            result = model(batch[0], data=batch[1:])
        record("model", result)
        for h in handles:
            h.remove()
        np.savez(a.output / "events.npz", **arrays)
        metadata = {"entry_sha256": sha(__file__), "fixture": fixture, "device": a.device,
                    "paddle": paddle.__version__, "paddle_commit": paddle.version.commit,
                    "flags": {k: v for k, v in os.environ.items() if k.startswith(("FLAGS_", "MCDNN_")) or
                              k in ["NVIDIA_TF32_OVERRIDE", "CINN_TRAIN_SEED"]},
                    "scope": "One train-mode forward, no grad or optimizer; synchronized layer hooks",
                    "events": events}
        (a.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print("NRTR_TRACE_COMPLETE", len(events), flush=True)

    program.train = probe
    train.main(config, device, get_logger(), None)


if __name__ == "__main__":
    main()

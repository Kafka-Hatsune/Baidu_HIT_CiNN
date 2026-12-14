"""Replay the MobileNet classifier with fixed features, weights and bias."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import audit_fixed_step as fixed


def probe(model, batch, execute):
    model.train()
    data = {}

    def store(layer, inputs, output):
        data.update(x=inputs[0].numpy().copy(), w=layer.weight.numpy().copy(),
                    b=layer.bias.numpy().copy(), y=output.numpy().copy())

    model.classifier.register_forward_post_hook(store)
    paddle.seed(args.seed)
    execute()
    leaves = json.loads((args.reference / "leaves.json").read_text())
    calls = [item for item in leaves["trials"][0] if item["name"] == "classifier"]
    if len(calls) != 1 or calls[0]["inputs"]["/0"]["sha256"] != fixed.digest(data["x"]):
        raise ValueError("Classifier input changed")
    x, w, b = [paddle.to_tensor(data[k]) for k in ("x", "w", "b")]
    product = data["x"].astype("float64") @ data["w"].astype("float64")
    expected = product + data["b"].astype("float64")
    ops = [("linear", lambda: paddle.nn.functional.linear(x, w, b), expected),
           ("matmul_add", lambda: paddle.matmul(x, w) + b, expected),
           ("matmul", lambda: paddle.matmul(x, w), product)]
    report = {"tensors": fixed.tensor_info(data), "operations": {},
              "model_vs_fp64": fixed.difference(expected, data["y"]),
              "flags": {k: v for k, v in os.environ.items() if k.startswith(("FLAGS_", "MCDNN_", "NVIDIA_TF32"))}}
    with paddle.no_grad():
        for name, op, ref in ops:
            trials = []
            for j in range(32):
                actual = op().numpy().copy()
                if not j:
                    first = actual.copy()
                trials.append({"sha256": fixed.digest(actual), "vs_fp64": fixed.difference(ref, actual),
                               "vs_first": fixed.difference(first, actual)})
            report["operations"][name] = {
                "unique": len({r["sha256"] for r in trials}),
                "max_relative_l2": max(r["vs_fp64"]["relative_l2"] for r in trials),
                "max_abs_repeat": max(r["vs_first"]["max_abs"] for r in trials), "trials": trials}
            print("LINEAR", name, report["operations"][name]["unique"],
                  report["operations"][name]["max_relative_l2"], flush=True)
    (args.output / "linear.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=root / "train_config.yaml")
    parser.add_argument("--upstream", type=Path, default=Path("/data/PaddleX-release-3.7/paddlex/repo_manager/repos/PaddleClas"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    args.reference = args.reference.resolve()
    args.mode, args.repeats = "dynamic", 4
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.update(MCDNN_USE_DETERMINISTIC_ALGO="1", MCDNN_TF32_OVERRIDE="0", NVIDIA_TF32_OVERRIDE="0",
                      FLAGS_cudnn_allow_tf32="false", FLAGS_cublas_allow_tf32="false",
                      FLAGS_cudnn_deterministic="true", FLAGS_embedding_deterministic="1",
                      CINN_TRAIN_SEED=str(args.seed), FLAGS_cinn_enable_grid_reduce="1",
                      FLAGS_use_cinn="0", FLAGS_prim_all="false",
                      PADDLE_PDX_DISABLE_DEV_MODEL_WL="true")
    import paddle
    paddle.set_device("metax_gpu:0")
    args.config = args.config.resolve()
    args.upstream = args.upstream.resolve()
    sys.path.insert(0, str(args.upstream))
    os.chdir(args.upstream)
    fixed.args, fixed.paddle = args, paddle
    fixed.audit = probe
    fixed.run()

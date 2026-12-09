#!/usr/bin/env python3
"""Repeat the first divergent NRTR Linear on identical tensors, without RNG.

The fixture contains x, weight and bias captured from decoder.0.mlp.fc2.
Compare native Linear, MatMul+Add, and an explicitly flattened MatMul+Add.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", required=True)
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=10)
    a = p.parse_args()
    if a.repeats < 2:
        p.error("Need at least two repetitions")
    a.output.mkdir(parents=True, exist_ok=False)
    os.environ.update({"FLAGS_use_cinn": "0", "FLAGS_prim_all": "false",
                       "FLAGS_cudnn_deterministic": "true",
                       "FLAGS_cudnn_allow_tf32": "false", "FLAGS_cublas_allow_tf32": "false",
                       "MCDNN_TF32_OVERRIDE": "0", "NVIDIA_TF32_OVERRIDE": "0",
                       "MCDNN_USE_DETERMINISTIC_ALGO": "1"})
    import numpy as np
    import paddle

    paddle.set_device(a.device)
    with np.load(a.fixture) as f:
        values = {k: f[k] for k in ["x", "weight", "bias"]}
    ref = values["x"].astype("float64") @ values["weight"].astype("float64") + values["bias"].astype("float64")
    x, w, b = [paddle.to_tensor(values[k]) for k in ["x", "weight", "bias"]]
    operations = {
        "linear": lambda: paddle.nn.functional.linear(x, w, b),
        "matmul_add": lambda: paddle.matmul(x, w) + b,
        "flat_matmul_add": lambda: (paddle.matmul(x.reshape([-1, x.shape[-1]]), w) + b).reshape(ref.shape),
    }
    arrays, results = {}, {}
    with paddle.no_grad():
        for name, operation in operations.items():
            rows = []
            for i in range(a.repeats):
                v = operation().numpy()
                arrays[f"{name}_{i}"] = v
                rows.append({"iteration": i + 1, "sha256": hashlib.sha256(v.tobytes()).hexdigest(),
                             "max_abs_vs_float64": float(np.max(np.abs(v.astype("float64") - ref))),
                             "relative_l2_vs_float64": float(np.linalg.norm(v.astype("float64") - ref) / np.linalg.norm(ref))})
            first = arrays[f"{name}_0"]
            results[name] = {"unique_outputs": len({v["sha256"] for v in rows}),
                             "max_repeat_difference": max(float(np.max(np.abs(arrays[f"{name}_{i}"] - first))) for i in range(a.repeats)),
                             "iterations": rows}
    np.savez(a.output / "outputs.npz", **arrays)
    result = {"device": a.device, "paddle": paddle.__version__, "paddle_commit": paddle.version.commit,
              "entry_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "fixture_sha256": hashlib.sha256(a.fixture.read_bytes()).hexdigest(),
              "shapes": {k: list(v.shape) for k, v in values.items()},
              "flags": {k: v for k, v in os.environ.items() if k.startswith(("FLAGS_", "MCDNN_")) or k == "NVIDIA_TF32_OVERRIDE"},
              "scope": "Isolated FP32 forward operations, no RNG, no backward, no optimizer",
              "results": results}
    (a.output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: {x: v[x] for x in ["unique_outputs", "max_repeat_difference"]} for k, v in results.items()}))


if __name__ == "__main__":
    main()

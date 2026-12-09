#!/usr/bin/env python3
"""Recheck BN with FP64 forward/backward oracles and independent compiler stages.

Each invocation is a fresh process. Outputs are sampled before backward, then
checked again afterwards. A fixed external upstream gradient avoids the near-
zero derivative of mean(BN(x)**2). No optimizer or stochastic layer is used.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path


def digest(value):
    return hashlib.sha256(value.tobytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="metax_gpu:0")
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--backend", choices=["eager", "pir", "prim", "cinn"], required=True)
    p.add_argument("--spec", choices=["fixed", "batch", "height", "batch-height"], default="batch-height")
    p.add_argument("--input", choices=["real", "synthetic"], default="real")
    p.add_argument("--implementation", choices=["native", "centered"], default="native")
    p.add_argument("--forward-only", action="store_true")
    p.add_argument("--native-bn", action="store_true")
    p.add_argument("--dump", action="store_true")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    entry_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    os.environ.update({"FLAGS_use_cinn": "1" if a.backend == "cinn" else "0",
                       "FLAGS_prim_all": "true" if a.backend in ["prim", "cinn"] else "false",
                       "FLAGS_cudnn_deterministic": "true", "FLAGS_cudnn_allow_tf32": "false",
                       "FLAGS_cublas_allow_tf32": "false", "NVIDIA_TF32_OVERRIDE": "0",
                       "MCDNN_TF32_OVERRIDE": "0"})
    if a.native_bn:
        os.environ["FLAGS_prim_forward_blacklist"] = "pd_op.batch_norm;pd_op.batch_norm_"
    import numpy as np
    import paddle

    if a.native_bn:
        paddle.base.core._set_prim_backward_blacklist("batch_norm", "batch_norm_", "batch_norm_grad")
    paddle.set_device(a.device)
    paddle.seed(1024)
    with np.load(a.fixture) as f:
        values = {k: f[k].copy() for k in f.files}
    x_np = values["x"]
    if a.input == "synthetic":
        x_np = np.random.default_rng(20261209).uniform(-1, 1, x_np.shape).astype("float32")
        values.update(weight=np.ones(x_np.shape[1], "float32"), bias=np.zeros(x_np.shape[1], "float32"),
                      mean=np.zeros(x_np.shape[1], "float32"), variance=np.ones(x_np.shape[1], "float32"))
    eps = float(values["epsilon"])
    axes = (0, 2, 3)
    x64 = x_np.astype("float64")
    mean = x64.mean(axes, keepdims=True)
    variance = ((x64 - mean) ** 2).mean(axes, keepdims=True)
    inv = 1 / np.sqrt(variance + eps)
    normalized = (x64 - mean) * inv
    gamma = values["weight"].astype("float64").reshape(1, -1, 1, 1)
    beta = values["bias"].astype("float64").reshape(1, -1, 1, 1)
    expected = normalized * gamma + beta
    upstream = np.random.default_rng(73).normal(size=x_np.shape).astype("float32")
    g = upstream.astype("float64")
    dx = gamma * inv * (g - g.mean(axes, keepdims=True) - normalized * (g * normalized).mean(axes, keepdims=True))
    dw = (g * normalized).sum(axes)
    db = g.sum(axes)
    expected32 = ((x_np - x_np.mean(axes, keepdims=True)) /
                  np.sqrt(x_np.var(axes, keepdims=True) + np.float32(eps)) * gamma.astype("float32") + beta.astype("float32"))

    def error(actual, reference):
        finite = bool(np.isfinite(actual).all())
        result = {"finite": finite, "nonfinite": int((~np.isfinite(actual)).sum()),
                  "sha256": digest(actual), "max_abs": None, "relative_l2": None}
        if finite:
            diff = actual.astype("float64") - reference
            result.update(max_abs=float(np.abs(diff).max()),
                          relative_l2=float(np.linalg.norm(diff) / max(np.linalg.norm(reference), 1e-30)))
        return result

    class CenteredBN(paddle.nn.Layer):
        def __init__(self):
            super().__init__()
            self.weight = self.create_parameter([x_np.shape[1]])
            self.bias = self.create_parameter([x_np.shape[1]])

        def forward(self, x):
            centered = x - x.mean(axis=[0, 2, 3], keepdim=True)
            var = centered.square().mean(axis=[0, 2, 3], keepdim=True)
            return centered * paddle.rsqrt(var + eps) * self.weight.reshape([1, -1, 1, 1]) + self.bias.reshape([1, -1, 1, 1])

    raw = paddle.nn.BatchNorm2D(x_np.shape[1], epsilon=eps) if a.implementation == "native" else CenteredBN()
    raw.weight.set_value(values["weight"])
    raw.bias.set_value(values["bias"])
    if a.implementation == "native":
        raw._mean.set_value(values["mean"])
        raw._variance.set_value(values["variance"])
    raw.train()
    spec = list(x_np.shape)
    if a.spec in ["batch", "batch-height"]:
        spec[0] = -1
    if a.spec in ["height", "batch-height"]:
        spec[2] = -1
    # This installed Paddle defaults to backend="CINN". Passing None explicitly
    # is necessary for PHI controls, even with FLAGS_use_cinn=0.
    layer = raw if a.backend == "eager" else paddle.jit.to_static(
        raw, full_graph=True, input_spec=[paddle.static.InputSpec(spec)],
        backend="CINN" if a.backend == "cinn" else None)
    rows = []
    for step in range(3):
        x = paddle.to_tensor(x_np, stop_gradient=False)
        before_input = digest(x.numpy())
        y = layer(x)
        before = y.numpy().copy()
        row = {"step": step + 1, "before_backward": error(before, expected),
               "input_unchanged_after_forward": before_input == digest(x.numpy())}
        arrays = {"output_before_backward": before}
        if not a.forward_only:
            (y * paddle.to_tensor(upstream)).sum().backward()
            after = y.numpy()
            row.update(output_unchanged_after_backward=digest(before) == digest(after),
                       after_backward=error(after, expected),
                       input_gradient=error(x.grad.numpy(), dx),
                       weight_gradient=error(raw.weight.grad.numpy(), dw),
                       bias_gradient=error(raw.bias.grad.numpy(), db))
            arrays["input_gradient"] = x.grad.numpy()
        if a.implementation == "native":
            row["running_mean_finite"] = bool(np.isfinite(raw._mean.numpy()).all())
            row["running_variance_finite"] = bool(np.isfinite(raw._variance.numpy()).all())
            arrays.update(running_mean=raw._mean.numpy(), running_variance=raw._variance.numpy())
        if a.dump and step == 0:
            np.savez_compressed(a.output / "first-tensors.npz", **arrays)
        raw.clear_gradients()
        rows.append(row)
        print("BN_CONFIRM_STEP", json.dumps(row, allow_nan=False), flush=True)
    if a.backend != "eager":
        try:
            (a.output / "program.txt").write_text(str(layer.forward.concrete_program.main_program))
        except Exception as e:
            (a.output / "program-error.txt").write_text(str(e))
    result = {"backend": a.backend, "spec": spec, "implementation": a.implementation,
              "forward_only": a.forward_only, "native_bn": a.native_bn, "input": a.input,
              "device": a.device, "paddle": paddle.__version__, "paddle_commit": paddle.version.commit,
              "entry_sha256": entry_sha,
              "jit_backend_argument": "CINN" if a.backend == "cinn" else None,
              "paddle_flags": paddle.get_flags(["FLAGS_use_cinn", "FLAGS_cudnn_deterministic",
                                                 "FLAGS_cudnn_allow_tf32", "FLAGS_cublas_allow_tf32"]),
              "fixture_sha256": hashlib.sha256(a.fixture.read_bytes()).hexdigest(),
              "input_sha256": digest(x_np), "upstream_gradient_sha256": digest(upstream),
              "shape": list(x_np.shape), "epsilon": eps,
              "input_range": [float(x64.min()), float(x64.max())],
              "variance_range": [float(variance.min()), float(variance.max())],
              "max_cancellation_ratio": float(((x64*x64).mean(axes, keepdims=True) / np.maximum(variance, 1e-300)).max()),
              "numpy_fp32_reference_error": error(expected32, expected),
              "flags": {k: v for k, v in os.environ.items() if k.startswith(("FLAGS_", "MCDNN_")) or k == "NVIDIA_TF32_OVERRIDE"},
              "steps": rows}
    (a.output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

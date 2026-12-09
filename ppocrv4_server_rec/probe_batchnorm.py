#!/usr/bin/env python3
"""Capture the first divergent HGNet BN input and reproduce it independently."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", required=True)
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--capture", action="store_true")
    p.add_argument("--ocr", type=Path)
    p.add_argument("--initial", type=Path)
    p.add_argument("--batch", type=Path)
    p.add_argument("--mode", choices=["dynamic", "cinn"], default="dynamic")
    p.add_argument("--implementation", choices=["native", "centered"], default="native")
    p.add_argument("--dynamic-shape", action="store_true")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.capture and any(v is None for v in [a.ocr, a.initial, a.batch]):
        p.error("capture requires ocr, initial and batch")
    if not a.capture and a.output is None:
        p.error("run requires output")
    os.environ.update({"FLAGS_use_cinn": "1" if a.mode == "cinn" else "0",
                       "FLAGS_prim_all": "true" if a.mode == "cinn" else "false",
                       "FLAGS_cudnn_allow_tf32": "false", "FLAGS_cublas_allow_tf32": "false",
                       "NVIDIA_TF32_OVERRIDE": "0", "MCDNN_TF32_OVERRIDE": "0",
                       "FLAGS_cudnn_deterministic": "true"})
    import numpy as np
    import paddle

    paddle.set_device(a.device)
    paddle.seed(1024)
    entry_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if a.capture:
        if a.fixture.exists():
            raise FileExistsError(a.fixture)
        sys.path.insert(0, str(a.ocr))
        from ppocr.modeling.backbones.rec_hgnet import PPHGNet_small
        backbone = PPHGNet_small()
        weights = paddle.load(str(a.initial))
        backbone.set_state_dict({k[len("backbone."):]: v for k, v in weights.items() if k.startswith("backbone.")})
        backbone.train()
        with np.load(a.batch) as data:
            x = paddle.to_tensor(data["input_0"])
        x = backbone.stem[2].conv(backbone.stem[1](backbone.stem[0](x)))
        bn = backbone.stem[2].bn
        np.savez(a.fixture, x=x.numpy(), weight=bn.weight.numpy(), bias=bn.bias.numpy(),
                 mean=bn._mean.numpy(), variance=bn._variance.numpy(), epsilon=np.array(bn._epsilon))
        print("BN_FIXTURE", a.fixture, list(x.shape), flush=True)
        return

    with np.load(a.fixture) as data:
        values = {k: data[k] for k in data.files}
    x_np = values["x"]
    eps = float(values["epsilon"])
    gamma = values["weight"].astype("float64").reshape(1, -1, 1, 1)
    beta = values["bias"].astype("float64").reshape(1, -1, 1, 1)
    xd = x_np.astype("float64")
    mean = xd.mean(axis=(0, 2, 3), keepdims=True)
    variance = ((xd - mean) ** 2).mean(axis=(0, 2, 3), keepdims=True)
    expected = (xd - mean) / np.sqrt(variance + eps) * gamma + beta

    class CenteredBN(paddle.nn.Layer):
        def __init__(self):
            super().__init__()
            self.weight = self.create_parameter([x_np.shape[1]])
            self.bias = self.create_parameter([x_np.shape[1]])

        def forward(self, x):
            centered = x - paddle.mean(x, axis=[0, 2, 3], keepdim=True)
            variance = paddle.mean(centered.square(), axis=[0, 2, 3], keepdim=True)
            return centered * paddle.rsqrt(variance + eps) * self.weight.reshape([1, -1, 1, 1]) + self.bias.reshape([1, -1, 1, 1])

    layer = paddle.nn.BatchNorm2D(x_np.shape[1], epsilon=eps) if a.implementation == "native" else CenteredBN()
    layer.weight.set_value(values["weight"])
    layer.bias.set_value(values["bias"])
    if a.implementation == "native":
        layer._mean.set_value(values["mean"])
        layer._variance.set_value(values["variance"])
    layer.train()
    if a.mode == "cinn":
        spec = [-1, x_np.shape[1], -1, x_np.shape[3]] if a.dynamic_shape else list(x_np.shape)
        layer = paddle.jit.to_static(layer, full_graph=True,
                                    input_spec=[paddle.static.InputSpec(spec)])
    rows = []
    for step in range(3):
        x = paddle.to_tensor(x_np, stop_gradient=False)
        y = layer(x)
        y.square().mean().backward()
        out, grad = y.numpy(), x.grad.numpy()
        finite = np.isfinite(out)
        rows.append({"step": step + 1, "output_finite": bool(finite.all()),
                     "nonfinite_output_elements": int((~finite).sum()),
                     "gradient_finite": bool(np.isfinite(grad).all()),
                     "max_abs_vs_float64": float(np.max(np.abs(out.astype("float64") - expected))) if finite.all() else None,
                     "relative_l2_vs_float64": float(np.linalg.norm(out.astype("float64") - expected) / np.linalg.norm(expected)) if finite.all() else None})
        layer.clear_gradients()
    result = {"mode": a.mode, "implementation": a.implementation, "device": a.device,
              "paddle": paddle.__version__, "paddle_commit": paddle.version.commit,
              "shape": list(x_np.shape), "dynamic_shape": a.dynamic_shape, "epsilon": eps, "entry_sha256": entry_sha,
              "fixture_sha256": hashlib.sha256(a.fixture.read_bytes()).hexdigest(),
              "input_finite": bool(np.isfinite(x_np).all()),
              "minimum_float64_variance": float(variance.min()),
              "flags": {k: v for k, v in os.environ.items() if k.startswith("FLAGS_") or k.endswith("TF32_OVERRIDE")},
              "steps": rows}
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

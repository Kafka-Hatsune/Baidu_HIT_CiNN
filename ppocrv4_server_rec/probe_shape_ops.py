#!/usr/bin/env python3
"""Isolate runtime shape changes without optimizer or model/data RNG drift."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", required=True)
    p.add_argument("--kind", choices=["pool", "dropout", "convbn", "backbone", "stem"], required=True)
    p.add_argument("--ocr", type=Path)
    p.add_argument("--fixture", type=Path)
    p.add_argument("--batches", type=Path)
    p.add_argument("--stages", action="store_true", help="Expose the backbone stem, four stages and pooled output")
    p.add_argument("--native-bn", action="store_true", help="Keep BatchNorm forward and backward outside primitive decomposition")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    entry_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if a.kind in ["backbone", "stem"] and any(x is None for x in [a.ocr, a.fixture, a.batches]):
        p.error("backbone/stem requires ocr, fixture and batches")
    os.environ.update({"FLAGS_use_cinn": "1", "FLAGS_prim_all": "true",
                       "FLAGS_cudnn_allow_tf32": "false", "FLAGS_cublas_allow_tf32": "false",
                       "MCDNN_TF32_OVERRIDE": "0", "NVIDIA_TF32_OVERRIDE": "0",
                       "FLAGS_cudnn_deterministic": "true"})
    if a.native_bn:
        os.environ["FLAGS_prim_forward_blacklist"] = "pd_op.batch_norm;pd_op.batch_norm_"
    import numpy as np
    import paddle
    if a.native_bn:
        paddle.base.core._set_prim_backward_blacklist("batch_norm", "batch_norm_", "batch_norm_grad")

    paddle.set_device(a.device)
    paddle.seed(1024)

    class ShapeLayer(paddle.nn.Layer):
        def __init__(self):
            super().__init__()
            self.kind = a.kind
            self.drop = paddle.nn.Dropout(0.1)
            self.conv = paddle.nn.Conv2D(16, 16, 3, padding=1, bias_attr=False)
            self.bn = paddle.nn.BatchNorm2D(16)

        def forward(self, x):
            if self.kind == "pool":
                return paddle.nn.functional.adaptive_avg_pool2d(x, [1, 40])
            if self.kind == "dropout":
                return self.drop(x)
            return paddle.nn.functional.relu(self.bn(self.conv(x)))

    if a.kind in ["backbone", "stem"]:
        sys.path.insert(0, str(a.ocr))
        from ppocr.modeling.backbones.rec_hgnet import PPHGNet_small
        native, compiled = PPHGNet_small(), PPHGNet_small()
        weights = paddle.load(str(a.fixture / "initial.pdparams"))
        native.set_state_dict({k[len("backbone."):]: v for k, v in weights.items() if k.startswith("backbone.")})
        spec = [-1, 3, 48, 320]
        values = []
        for i in range(6):
            with np.load(a.batches / "train" / f"{i:05d}.npz") as data:
                values.append(data["input_0"])
    else:
        native, compiled = ShapeLayer(), ShapeLayer()
        spec = [-1, 16, 3, 80]
        values = [np.random.default_rng(1024 + i).normal(size=(b, 16, h, 80)).astype("float32")
                  for i, (b, h) in enumerate([(8, 2), (5, 3), (5, 3), (4, 4), (8, 2), (5, 3)])]
    compiled.set_state_dict(native.state_dict())
    if a.kind == "stem":
        native, compiled = native.stem, compiled.stem
    if a.stages:
        if a.kind not in ["backbone", "stem"]:
            p.error("stages requires backbone/stem")

        class BackboneStages(paddle.nn.Layer):
            def __init__(self, backbone):
                super().__init__()
                self.backbone = backbone
                self.kind = a.kind

            def forward(self, x):
                if self.kind == "stem":
                    outputs = []
                    for block in self.backbone:
                        x = block.conv(x)
                        outputs.append(x)
                        x = block.bn(x)
                        outputs.append(x)
                        x = block.act(x)
                        outputs.append(x)
                    return tuple(outputs)
                x = self.backbone.stem(x)
                outputs = [x]
                for stage in self.backbone.stages:
                    x = stage(x)
                    outputs.append(x)
                outputs.append(paddle.nn.functional.adaptive_avg_pool2d(x, [1, 40]))
                return tuple(outputs)

        native, compiled = BackboneStages(native), BackboneStages(compiled)
    compiled = paddle.jit.to_static(compiled, full_graph=True,
                                    input_spec=[paddle.static.InputSpec(spec)])
    native.train()
    compiled.train()
    outputs = []
    for model in [native, compiled]:
        paddle.seed(1024)
        rows = []
        for value in values:
            x = paddle.to_tensor(value, stop_gradient=False)
            y = model(x)
            stages = list(y) if a.stages else [y]
            stages[-1].square().mean().backward()
            rows.append(tuple(v.numpy() for v in stages) + (x.grad.numpy(),))
            model.clear_gradients()
            print("SHAPE_STEP", len(outputs), len(rows), value.shape,
                  all(bool(np.isfinite(v).all()) for v in rows[-1]), flush=True)
        outputs.append(rows)
    result = {"kind": a.kind, "device": a.device, "paddle": paddle.__version__, "stages": a.stages,
              "entry_sha256": entry_sha, "native_bn": a.native_bn,
              "flags": {k: v for k, v in os.environ.items() if k.startswith("FLAGS_") or k.endswith("TF32_OVERRIDE")},
              "steps": []}
    for i, (ref, candidate) in enumerate(zip(*outputs)):
        row = {"step": i + 1, "shape": list(values[i].shape)}
        keys = ["stem", "stage1", "stage2", "stage3", "stage4", "output", "input_gradient"] if a.stages else ["output", "input_gradient"]
        if a.stages and a.kind == "stem":
            keys = [f"{op}{i}" for i in range(3) for op in ["conv", "bn", "relu"]] + ["input_gradient"]
        for key, x, y in zip(keys, ref, candidate):
            finite = bool(np.isfinite(y).all())
            row[key] = {"finite": finite,
                        "max_abs": float(np.max(np.abs(x - y))) if finite else None,
                        "relative_l2": float(np.linalg.norm((x - y).astype("float64")) /
                                             max(np.linalg.norm(x.astype("float64")), 1e-30)) if finite else None}
        result["steps"].append(row)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

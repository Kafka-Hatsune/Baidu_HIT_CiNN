"""Capture a real Conv2D upstream gradient and replay just that convolution."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import audit_fixed_step as fixed


def capture(model, batch, execute):
    model.train()
    params = {k: v.numpy() for k, v in model.state_dict().items()}
    layer = dict(model.named_sublayers())[args.layer]
    if not isinstance(layer, paddle.nn.Conv2D) or layer._groups != 1 or layer._data_format != "NCHW":
        raise ValueError("Expected a dense NCHW Conv2D")
    inputs = {}

    def observe(op, x, y):
        if inputs:
            raise RuntimeError("Layer called more than once")
        inputs.update(x=x[0].numpy().copy(), w=op.weight.numpy().copy())
        def upstream(dy):
            inputs["dy"] = dy.numpy().copy()
        y.register_hook(upstream)

    layer.register_forward_post_hook(observe)
    paddle.seed(args.seed)
    _, losses = execute()
    losses["loss"].backward()
    padding = layer._padding
    if isinstance(padding, int):
        padding = [padding, padding]
    if len(padding) != 2:
        raise ValueError("Expected symmetric padding")
    info = {"layer": args.layer, "inputs": fixed.tensor_info(inputs), "source_loss": float(losses["loss"]),
            "source_dw_sha256": fixed.digest(layer.weight.grad.numpy()),
            "batch_sha256": fixed.fingerprint(dict(fixed.flatten(batch))),
            "state_sha256": fixed.fingerprint(params), "stride": list(layer._stride),
            "padding": list(padding), "dilation": list(layer._dilation)}
    np.savez(args.output / "conv.npz", **inputs)
    (args.output / "capture.json").write_text(json.dumps(info, indent=2) + "\n")
    print("CONV_CAPTURE", args.layer, info["inputs"], flush=True)


def fp64(x, w, dy, spec):
    # CPU reference for all dW and dX elements. Explicitly accumulate over kernel offsets.
    x, w, dy = (v.astype("float64") for v in (x, w, dy))
    n, c, h, width = x.shape
    ph, pw = spec["padding"]
    sh, sw = spec["stride"]
    dh, dw = spec["dilation"]
    x = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    dx, grad = np.zeros_like(x), np.zeros_like(w)
    for i in range(w.shape[2]):
        for j in range(w.shape[3]):
            hs = slice(i*dh, i*dh + dy.shape[2]*sh, sh)
            ws = slice(j*dw, j*dw + dy.shape[3]*sw, sw)
            a = x[:, :, hs, ws].reshape(n, c, -1)
            b = dy.reshape(n, dy.shape[1], -1)
            grad[:, :, i, j] = (b @ a.transpose(0, 2, 1)).sum(0)
            dx[:, :, hs, ws] += (w[:, :, i, j].T @ b).reshape(n, c, *dy.shape[2:])
    return {"dw": grad, "dx": dx[:, :, ph:ph+h, pw:pw+width]}


def evaluate(values, expected):
    return {name: {"sha256": fixed.digest(arr), **fixed.difference(expected[name], arr)}
            for name, arr in values.items()}


def replay():
    spec = json.loads((args.replay / "capture.json").read_text())
    with np.load(args.replay / "conv.npz") as data:
        raw = {k: data[k] for k in data.files}
    if fixed.tensor_info(raw) != spec["inputs"]:
        raise ValueError("Conv2D fixture changed")
    expected = fp64(**raw, spec=spec)
    x, w, dy = [paddle.to_tensor(raw[k], stop_gradient=(k == "dy")) for k in ("x", "w", "dy")]
    rows = []
    for i in range(args.repeats):
        y = paddle.nn.functional.conv2d(x, w, stride=spec["stride"], padding=spec["padding"],
                                        dilation=spec["dilation"])
        dx, dw = paddle.grad(y, [x, w], grad_outputs=dy)
        arrays = {"dx": dx.numpy(), "dw": dw.numpy()}
        if i == 0:
            first = {k: v.copy() for k, v in arrays.items()}
        rows.append({"trial": i, "vs_fp64": evaluate(arrays, expected),
                     "vs_first": evaluate(arrays, first)})
    report = {"layer": spec["layer"], "inputs": spec["inputs"], "paddle": paddle.__version__,
              "entry_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "flags": {k: v for k, v in os.environ.items()
                        if k.startswith(("FLAGS_", "MCDNN_", "NVIDIA_TF32"))},
              "readback": paddle.get_flags(["FLAGS_cudnn_deterministic", "FLAGS_cudnn_allow_tf32",
                                           "FLAGS_cublas_allow_tf32", "FLAGS_use_cinn"]),
              "trials": rows}
    for name in ("dx", "dw"):
        report[name] = {"unique": len({r["vs_fp64"][name]["sha256"] for r in rows}),
                        "max_abs_repeat": max(r["vs_first"][name]["max_abs"] for r in rows),
                        "max_relative_l2_vs_fp64": max(r["vs_fp64"][name]["relative_l2"] for r in rows),
                        "max_abs_vs_fp64": max(r["vs_fp64"][name]["max_abs"] for r in rows)}
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("CONV_REPLAY", report["dx"], report["dw"], flush=True)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer", default="backbone.stem.1.conv")
    parser.add_argument("--config", type=Path, default=root / "results/metax-c500/retest-2026-12-11/replay/dynamic/config.yaml")
    parser.add_argument("--upstream", type=Path, default=Path("/data/PaddleX-release-3.7/paddlex/repo_manager/repos/PaddleOCR"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay", type=Path, help="Reuse x, weight, dY from a capture directory")
    parser.add_argument("--repeats", type=int, default=16)
    parser.add_argument("--batch-index", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1024)
    previous = Path("/data/Baidu_HIT_CiNN/ppocrv4_server_rec/results")
    parser.add_argument("--fixture", type=Path, default=previous / "alignment-diagnostic-2026-12-09/fixture")
    parser.add_argument("--batches", type=Path, default=previous / "alignment-2026-12-09/batches")
    args = parser.parse_args()
    args.mode = "dynamic"
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.update(MCDNN_TF32_OVERRIDE="0", NVIDIA_TF32_OVERRIDE="0",
                      FLAGS_cudnn_allow_tf32="false", FLAGS_cublas_allow_tf32="false",
                      FLAGS_cudnn_deterministic="true", FLAGS_embedding_deterministic="1",
                      CINN_TRAIN_SEED=str(args.seed), FLAGS_cinn_enable_grid_reduce="1",
                      FLAGS_use_cinn="0", FLAGS_prim_all="false",
                      PADDLE_PDX_DISABLE_DEV_MODEL_WL="true")
    import paddle
    paddle.set_device("metax_gpu:0")
    if args.replay:
        replay()
    else:
        args.config = args.config.resolve()
        args.upstream = args.upstream.resolve()
        sys.path.insert(0, str(args.upstream))
        os.chdir(args.upstream)
        fixed.args, fixed.paddle = args, paddle
        fixed.audit = capture
        fixed.run()

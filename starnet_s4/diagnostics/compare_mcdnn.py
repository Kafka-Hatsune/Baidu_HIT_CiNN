"""Call mcDNN with fixed data, without importing Paddle. See mcdnn_filter_repro.cc."""
import argparse
import ctypes
import json
import os
import sys
from pathlib import Path

import numpy as np

from audit_conv_backward import fp64
from audit_fixed_step import digest, difference, tensor_info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=16)
    parser.add_argument("--synthetic", action="store_true", help="Use only shape metadata from capture.json")
    args = parser.parse_args()
    if "paddle" in sys.modules or os.environ.get("MCDNN_TF32_OVERRIDE") != "0":
        parser.error("Use a clean Python interpreter and disable mcDNN TF32")
    spec = json.loads((args.capture / "capture.json").read_text())
    if args.synthetic:
        rng = np.random.default_rng(123)
        raw = {k: rng.standard_normal(spec["inputs"][k]["shape"], dtype=np.float32)
               for k in ("x", "w", "dy")}
    else:
        with np.load(args.capture / "conv.npz") as data:
            raw = {k: data[k] for k in data.files}
        if tensor_info(raw) != spec["inputs"]:
            raise ValueError("Unexpected capture contents")
    x, w, dy = (np.ascontiguousarray(raw[k]) for k in ("x", "w", "dy"))
    if not all(a.dtype == np.float32 and a.ndim == 4 for a in (x, w, dy)):
        raise ValueError("Expected FP32 NCHW tensors")
    n, c, h, width = x.shape
    k, ci, r, s = w.shape
    oh, ow = [(dim + 2 * p - d * (size - 1) - 1) // stride + 1
              for dim, p, d, size, stride in zip((h, width), spec["padding"], spec["dilation"],
                                                 (r, s), spec["stride"])]
    if ci != c or dy.shape != (n, k, oh, ow):
        raise ValueError("Unexpected filter or output shape")
    ref = fp64(x, w, dy, spec)["dw"]
    dims = np.array([n, c, h, width, k, r, s, oh, ow, *spec["padding"], *spec["stride"],
                     *spec["dilation"]], dtype=np.int32)
    meta = np.full(4, -1, dtype=np.int32)
    result = np.empty((args.repeats, *w.shape), dtype=np.float32)
    f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    fn = ctypes.CDLL(str(args.library.resolve())).backward
    fn.argtypes = [f32, f32, f32, i32, ctypes.c_int, i32]
    fn.restype = ctypes.c_int
    rc = fn(x, dy, result, dims, args.repeats, meta)
    if rc or not np.isfinite(result).all():
        raise RuntimeError(f"Invalid mcDNN result or failure {rc}")
    rows = [{"sha256": digest(a), "vs_fp64": difference(ref, a), "vs_first": difference(result[0], a)}
            for a in result]
    report = {"layer": spec["layer"], "synthetic": args.synthetic, "inputs": tensor_info({"x": x, "dy": dy}),
              "flags": {k: v for k, v in os.environ.items() if k.startswith("MCDNN_")},
              "paddle_imported": "paddle" in sys.modules, "algo": 1, "requested_math": "MCDNN_FMA_MATH",
              "query_status": int(meta[0]), "query_count": int(meta[1]),
              "algo1_determinism": int(meta[2]), "algo1_math": int(meta[3]),
              "unique": len({r["sha256"] for r in rows}),
              "max_abs_repeat": max(r["vs_first"]["max_abs"] for r in rows),
              "max_relative_l2_vs_fp64": max(r["vs_fp64"]["relative_l2"] for r in rows),
              "max_abs_vs_fp64": max(r["vs_fp64"]["max_abs"] for r in rows)}
    print("NATIVE_RESULT", {k: v for k, v in report.items() if k != "inputs"})
    args.output.write_text(json.dumps({**report, "trials": rows}, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

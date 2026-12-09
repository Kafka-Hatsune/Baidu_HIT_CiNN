#!/usr/bin/env python3
"""Compare frozen-batch forward/backward diagnostics, with fixture checks."""
import argparse
import json
from pathlib import Path

import numpy as np


def compare(root, reference, candidate):
    a, b = root / reference, root / candidate
    ma, mb = [json.loads((p / "metadata.json").read_text()) for p in [a, b]]
    for key in ["fixture", "loaded_state_tensor_sha256", "input_shapes", "dropout", "source_sha256"]:
        if ma[key] != mb[key]:
            raise ValueError(f"Unequal {key}: {reference}, {candidate}")
    for key in ["FLAGS_cudnn_allow_tf32", "FLAGS_cublas_allow_tf32", "NVIDIA_TF32_OVERRIDE", "MCDNN_TF32_OVERRIDE"]:
        if ma["flags"].get(key) != mb["flags"].get(key):
            raise ValueError(f"Unequal precision flag {key}")
    ta, tb = [json.loads((p / "trace.json").read_text()) for p in [a, b]]
    for p, trace in [(a, ta), (b, tb)]:
        completed = json.loads((p / "completed.json").read_text())
        if completed["status"] != "ok" or completed["steps"] != len(trace):
            raise ValueError(f"Incomplete diagnostic: {p}")
    if len(ta) != len(tb) or [x["lr"] for x in ta] != [x["lr"] for x in tb]:
        raise ValueError("Different step count or learning rate")
    result = {"reference": reference, "candidate": candidate, "steps": len(ta),
              "fixture_equal": True, "loaded_initial_tensors_equal": True,
              "dropout": ma["dropout"], "first": {"reference": ta[0], "candidate": tb[0]},
              "last": {"reference": ta[-1], "candidate": tb[-1]},
              "max_raw_loss_relative_difference": max(abs(y["loss"] - x["loss"]) / max(abs(x["loss"]), 1e-12)
                                                        for x, y in zip(ta, tb)),
              "first_tensors": {}}
    total_diff2 = total_ref2 = 0.0
    gradients = []
    with np.load(a / "first_forward_backward.npz") as aa, np.load(b / "first_forward_backward.npz") as bb:
        if set(aa.files) != set(bb.files):
            raise ValueError("Forward/backward tensor names differ")
        for name in aa.files:
            x, y = aa[name].astype(np.float64), bb[name].astype(np.float64)
            if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError(f"Invalid compared tensor: {name}")
            diff2, ref2 = float(np.sum((x - y) ** 2)), float(np.sum(x ** 2))
            metrics = {"name": name, "shape": list(x.shape),
                       "max_abs": float(np.max(np.abs(x - y))),
                       "relative_l2": float(np.sqrt(diff2 / max(ref2, 1e-30))),
                       "reference_max_abs": float(np.max(np.abs(x)))}
            if name.startswith("grad_"):
                total_diff2 += diff2
                total_ref2 += ref2
                gradients.append(metrics)
            else:
                result["first_tensors"][name] = metrics
    result["first_gradients"] = {
        "count": len(gradients), "relative_l2": float(np.sqrt(total_diff2 / max(total_ref2, 1e-30))),
        "largest_relative_l2": sorted(gradients, key=lambda x: x["relative_l2"], reverse=True)[:10],
    }
    result["scope"] = "Numerical diagnostic, not full-epoch accuracy acceptance; historical runtime identity is not established"
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--pair", nargs=2, action="append", metavar=("REFERENCE", "CANDIDATE"))
    a = p.parse_args()
    pairs = a.pair or [("dynamic-" + mode, "cinn-" + mode) for mode in ["off", "keep"]]
    out = {"pairs": [compare(a.root, ref, candidate) for ref, candidate in pairs]}
    a.output.write_text(json.dumps(out, indent=2) + "\n")
    for pair in out["pairs"]:
        print(json.dumps({k: pair[k] for k in ["reference", "candidate", "max_raw_loss_relative_difference"]}))


if __name__ == "__main__":
    main()

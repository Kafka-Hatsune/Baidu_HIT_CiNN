"""Compare full first-step predictions, gradients and the first two Adam updates."""
import argparse
import json
from pathlib import Path

import numpy as np


def compare(reference, candidate):
    metrics = {}
    for snapshot in ("first-fg", "step1-updates", "step2-updates"):
        filename = snapshot + ".npz"
        with np.load(reference / filename) as left, np.load(candidate / filename) as right:
            if set(left.files) != set(right.files):
                raise ValueError(f"Tensor names differ in {filename}")
            for name in sorted(left.files):
                x, y = left[name], right[name]
                if x.dtype != y.dtype or x.shape != y.shape:
                    raise ValueError(f"Tensor shape or dtype differs in {filename}: {name}")
                if snapshot == "first-fg":
                    group = "grad" if name.startswith("grad.") else name
                else:
                    group = snapshot
                values = metrics.setdefault(group, dict(tensors=0, elements=0, nonfinite=0,
                                                        max_abs=0.0, ref_sq=0.0, cand_sq=0.0, diff_sq=0.0))
                x = x.astype(np.float64).ravel()
                y = y.astype(np.float64).ravel()
                valid = np.isfinite(x) & np.isfinite(y)
                values["tensors"] += 1
                values["elements"] += x.size
                values["nonfinite"] += int(x.size - np.count_nonzero(valid))
                if not valid.all():
                    x, y = x[valid], y[valid]
                diff = y - x
                values["ref_sq"] += float(x @ x)
                values["cand_sq"] += float(y @ y)
                values["diff_sq"] += float(diff @ diff)
                values["max_abs"] = max(values["max_abs"], float(np.abs(diff).max(initial=0)))
    for values in metrics.values():
        for field in ("ref", "cand", "diff"):
            values[field + "_l2"] = values.pop(field + "_sq") ** 0.5
        values["relative_l2"] = values["diff_l2"] / values["ref_l2"] if values["ref_l2"] else None
    return {"reference": reference.name, "candidate": candidate.name, "metrics": metrics}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = compare(args.reference, args.candidate)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

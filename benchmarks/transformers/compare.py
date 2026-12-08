"""Compare a model's RESULTS_DIR to itself or a second platform's directory."""
import argparse
import json
from pathlib import Path

import numpy as np


def read(root, mode, task):
    path = root / f"{mode}-{task}"
    if not (path / "complete").is_file():
        raise RuntimeError(f"Incomplete run: {path}")
    return json.loads((path / "data/metrics.json").read_text()), path / "data"


def compare(root1, mode1, root2, mode2, task):
    a, pa = read(root1, mode1, task)
    b, pb = read(root2, mode2, task)
    for key in ("model", "task", "parameters", "initial_hash", "samples_hash",
                "paddleformers_commit", "seed", "warmup", "iterations"):
        if a[key] != b[key]:
            raise ValueError(f"Mismatched {key}: {a[key]} vs {b[key]}")
    if mode1 == mode2 == "cinn" and a.get("deny_cinn_ops") != b.get("deny_cinn_ops"):
        raise ValueError("CINN operator exclusions differ between runs")
    out = dict(a_median_ms=a["median_ms"], b_median_ms=b["median_ms"],
               speedup_pct=100 * (a["median_ms"] / b["median_ms"] - 1))
    if task == "train":
        gap = np.abs(np.asarray(a["losses"]) - np.asarray(b["losses"]))
        out.update(a_loss=a["loss_last"], b_loss=b["loss_last"], loss_gap=gap[-1],
                   max_step_loss_gap=gap.max(), a_fps=a["samples_per_s"], b_fps=b["samples_per_s"])
    else:
        x, y = [np.load(p / "logits.npy", mmap_mode="r") for p in (pa, pb)]
        if x.shape != y.shape:
            raise ValueError(f"Logit shapes differ: {x.shape} vs {y.shape}")
        out.update(a_max_abs=a["max_abs_logits"], b_max_abs=b["max_abs_logits"],
                   max_abs_diff=float(np.abs(x - y).max()))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", nargs="?", type=Path)
    args = parser.parse_args()
    pairs = [("dynamic", "dynamic"), ("cinn", "cinn")] if args.second else [("dynamic", "cinn")]
    report = {f"{a}-{b}": {t: compare(args.first, a, args.second or args.first, b, t)
                            for t in ("train", "infer")} for a, b in pairs}
    print(json.dumps(report, indent=2, allow_nan=False))

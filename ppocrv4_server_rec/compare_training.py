#!/usr/bin/env python3
"""Audit complete tensor-replay epochs and compare unsmoothed loss traces."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def read(path):
    return json.loads(path.read_text())


def load_run(path):
    meta, trace, done = [read(path / name) for name in
                         ["metadata.json", "trace.json", "completed.json"]]
    n = meta["streams"]["Train"]["batches"]
    if done["status"] != "ok" or done["steps"] != n or len(trace) != n:
        raise ValueError(f"Incomplete training: {path}")
    if [r["step"] for r in trace] != list(range(1, n + 1)):
        raise ValueError(f"Nonconsecutive steps: {path}")
    if done["validation_batches"] != meta["streams"]["Eval"]["batches"]:
        raise ValueError(f"Incomplete validation: {path}")
    for split in ["Train", "Eval"]:
        if done[split.lower() + "_consumed_stream_sha256"] != meta["streams"][split]["stream_sha256"]:
            raise ValueError(f"Different consumed {split} stream: {path}")
    digest = hashlib.sha256("".join(r["input_sha256"] for r in trace).encode()).hexdigest()
    if digest != meta["streams"]["Train"]["stream_sha256"]:
        raise ValueError(f"Trace does not match captured inputs: {path}")
    if not all(math.isfinite(r[k]) for r in trace for k in ["loss", "CTCLoss", "NRTRLoss", "lr"]):
        raise ValueError(f"Nonfinite training values: {path}")
    if not all(math.isfinite(done["validation"][k]) for k in ["acc", "norm_edit_dis"]):
        raise ValueError(f"Nonfinite validation values: {path}")
    return meta, trace, done


def compare(root, reference, candidate, atol, rtol):
    ma, ta, da = load_run(root / reference)
    mb, tb, db = load_run(root / candidate)
    for key in ["seed", "dropout", "initial_state_file_sha256", "loaded_initial_state_sha256",
                "streams", "optimizer", "architecture", "stochastic_layers"]:
        if ma[key] != mb[key]:
            raise ValueError(f"Different {key}: {reference}, {candidate}")
    for key, default in [("rng", "global"), ("requested_steps", None), ("dynamic_height", False)]:
        if ma.get(key, default) != mb.get(key, default):
            raise ValueError(f"Different {key}: {reference}, {candidate}")
    for key in ["source_tree_sha256"]:
        if ma["environment"][key] != mb["environment"][key]:
            raise ValueError(f"Different {key}: {reference}, {candidate}")
    for key in ["FLAGS_cudnn_allow_tf32", "FLAGS_cublas_allow_tf32", "NVIDIA_TF32_OVERRIDE",
                "MCDNN_TF32_OVERRIDE", "FLAGS_cudnn_deterministic", "FLAGS_embedding_deterministic"]:
        if ma["environment"]["flags"].get(key) != mb["environment"]["flags"].get(key):
            raise ValueError(f"Different flag {key}")
    for key in ["lr", "batch_size", "input_sha256"]:
        if [r[key] for r in ta] != [r[key] for r in tb]:
            raise ValueError(f"Different per-step {key}: {reference}, {candidate}")
    losses = {}
    for key in ["loss", "CTCLoss", "NRTRLoss"]:
        absolute = [abs(y[key] - x[key]) for x, y in zip(ta, tb)]
        relative = [d / max(abs(x[key]), 1e-12) for x, d in zip(ta, absolute)]
        different = [i + 1 for i, d in enumerate(absolute) if d != 0]
        bad = [i + 1 for i, (x, d) in enumerate(zip(ta, absolute)) if d > atol + rtol * abs(x[key])]
        tail_a = statistics.mean(r[key] for r in ta[-50:])
        tail_b = statistics.mean(r[key] for r in tb[-50:])
        losses[key] = {"atol": atol, "rtol": rtol, "passed": not bad,
                       "different_steps": len(different),
                       "first_different_step": different[0] if different else None,
                       "exceeding_steps": len(bad), "first_exceeding_step": bad[0] if bad else None,
                       "max_absolute_difference": max(absolute),
                       "max_relative_difference": max(relative),
                       "median_relative_difference": statistics.median(relative),
                       "tail50_reference": tail_a, "tail50_candidate": tail_b,
                       "tail50_mean_relative_difference": abs(tail_b - tail_a) / max(abs(tail_a), 1e-12)}
    return {"reference": reference, "candidate": candidate, "steps": len(ta),
            "input_streams_equal": True, "initial_tensors_equal": True,
            "source_tree_equal": True, "dropout": ma["dropout"],
            "runner_entry_equal": ma["environment"]["entry_sha256"] == mb["environment"]["entry_sha256"],
            "final_state_equal": da["final_state_sha256"] == db["final_state_sha256"],
            "native_batchnorm": {"reference": ma.get("native_bn", False), "candidate": mb.get("native_bn", False)},
            "mcdnn_deterministic_algorithm": {
                "reference": ma["environment"]["flags"].get("MCDNN_USE_DETERMINISTIC_ALGO"),
                "candidate": mb["environment"]["flags"].get("MCDNN_USE_DETERMINISTIC_ALGO")},
            "full_loss_trajectory_passed": all(v["passed"] for v in losses.values()),
            "losses": losses, "validation": {
                "reference": {k: da["validation"][k] for k in ["acc", "norm_edit_dis"]},
                "candidate": {k: db["validation"][k] for k in ["acc", "norm_edit_dis"]},
                "accuracy_difference_percentage_points": 100 * (db["validation"]["acc"] - da["validation"]["acc"]),
            }}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--pair", nargs=2, action="append", required=True)
    p.add_argument("--atol", type=float, default=1e-3)
    p.add_argument("--rtol", type=float, default=1e-2)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if not all(math.isfinite(x) and x >= 0 for x in [a.atol, a.rtol]):
        p.error("Tolerances must be finite and nonnegative")
    pairs = [compare(a.root, ref, candidate, a.atol, a.rtol) for ref, candidate in a.pair]
    out = {"scope": "One complete epoch; explicit loss diagnostic tolerance, not final convergence or a throughput benchmark",
           "passed": all(x["full_loss_trajectory_passed"] for x in pairs), "pairs": pairs}
    a.output.write_text(json.dumps(out, indent=2) + "\n")
    for pair in pairs:
        print(json.dumps({k: pair[k] for k in ["reference", "candidate", "full_loss_trajectory_passed", "validation"]}))
    raise SystemExit(0 if out["passed"] else 1)


if __name__ == "__main__":
    main()

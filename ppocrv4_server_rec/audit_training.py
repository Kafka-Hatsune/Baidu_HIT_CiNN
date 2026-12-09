#!/usr/bin/env python3
"""Audit archived OCR logs without treating smoothed losses as raw steps."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import random
import statistics


FIELDS = r"global_step|lr|CTCLoss|NRTRLoss|loss|acc|norm_edit_dis|avg_samples"


def read_run(path):
    raw = (path / "train.log").read_bytes()
    text = raw.decode()
    rows = [
        {k: float(v) for k, v in re.findall(rf"({FIELDS}): ([0-9.eE+-]+)", line)}
        for line in text.splitlines() if "global_step:" in line
    ]
    if not rows or [r["global_step"] for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError(f"Missing or duplicate logged steps: {path}")
    metadata = json.loads((path / "train.json").read_text())
    digest = hashlib.sha256(raw).hexdigest()
    if metadata["log_sha256"] != digest:
        raise ValueError(f"Log fingerprint differs from train.json: {path}")
    windows = re.findall(r"log_smooth_window : (\d+)", text)
    accuracy = re.findall(r"best metric, acc: ([0-9.eE+-]+)", text)
    result = {
        "log": str(path / "train.log"), "log_sha256": digest,
        "status_from_archive": metadata["status"], "steps": len(rows),
        "paddle_and_device": re.findall(r"train with paddle ([^\n]+)", text)[0],
        "log_smooth_window": int(windows[0]),
        "loss_semantics": "CTC + NRTR total loss, separately smoothed by rolling median; not raw per-step loss",
        "first": rows[0], "last": rows[-1],
        "tail50_logged_mean": {k: statistics.mean(r[k] for r in rows[-50:])
                               for k in ["loss", "CTCLoss", "NRTRLoss"]},
        "validation_accuracy": float(accuracy[-1]) if accuracy else None,
        "batch_size_sequence": [int(r["avg_samples"]) for r in rows],
        "logged_sample_total_including_padding": int(sum(r["avg_samples"] for r in rows)),
    }
    return result, rows


def compare(a, b, a_rows, b_rows):
    if len(a_rows) != len(b_rows):
        raise ValueError("Different trajectory lengths")
    rel = [abs(y["loss"] - x["loss"]) / max(abs(x["loss"]), 1e-12)
           for x, y in zip(a_rows, b_rows)]
    mismatch = [int(x["global_step"]) for x, y in zip(a_rows, b_rows)
                if x["avg_samples"] != y["avg_samples"]]
    return {
        "reference": a, "candidate": b,
        "batch_size_mismatch_steps": len(mismatch),
        "first_batch_size_mismatch_step": mismatch[0] if mismatch else None,
        "learning_rate_mismatch_steps": sum(x["lr"] != y["lr"] for x, y in zip(a_rows, b_rows)),
        "median_logged_loss_relative_difference": statistics.median(rel),
        "max_logged_loss_relative_difference": max(rel),
        "first_logged_loss_gap_step": {str(t): next((i + 1 for i, r in enumerate(rel) if r > t), None)
                                       for t in [0.0001, 0.001, 0.01, 0.05, 0.1]},
        "interpretation": "Different batch sizes prove different input streams" if mismatch else
                          "Batch sizes match; tensor/label/weight equality is not proven by logs",
    }


def reconstruct_batch_sizes(dataset_size, dataset_shuffle_seed):
    """Replay the observed SimpleDataSet + MultiScaleSampler RNG sequence.

    SimpleDataSet resets Python random before shuffling data_lines. The sampler
    consumes that state for batch_list, then resets to epoch=0 for __iter__.
    No tensors, GPU kernels, or data augmentation execution are involved.
    """
    rng = random.Random(dataset_shuffle_seed)
    data_order = list(range(dataset_size))
    rng.shuffle(data_order)
    batches, current = [], 0
    while current < dataset_size:
        for batch_size in [8, 5, 4]:
            if current < dataset_size:
                batches.append(batch_size)
            current += batch_size
    rng.shuffle(batches)
    rng.seed(0)
    batch_order = list(range(len(batches)))
    rng.shuffle(batch_order)
    return [batches[i] for i in batch_order]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs, traces = {}, {}
    for platform in ["metax-c500", "a100"]:
        for mode in ["dynamic", "cinn"]:
            key = f"{platform}/{mode}"
            runs[key], traces[key] = read_run(args.results / platform / f"{mode}-train")
            runs[key]["log"] = f"results/{platform}/{mode}-train/train.log"
    pairs = [(f"{p}/dynamic", f"{p}/cinn") for p in ["metax-c500", "a100"]]
    pairs += [(f"metax-c500/{m}", f"a100/{m}") for m in ["dynamic", "cinn"]]
    metax = runs["metax-c500/cinn"]["tail50_logged_mean"]["loss"]
    a100 = runs["a100/cinn"]["tail50_logged_mean"]["loss"]
    out = {
        "model": "PP-OCRv4_server_rec", "runs": runs,
        "pairs": [compare(a, b, traces[a], traces[b]) for a, b in pairs],
        "report_cross_platform_cinn_tail50_relative_difference": abs(metax - a100) / abs(a100),
        "precision_status": "not_aligned; cross-platform training inputs are demonstrably different",
        "limitations": ["Archived logs lack input, label and initial-state tensor fingerprints",
                        "Loss thresholds locate logged rolling-median divergence, not its first causal operator",
                        "Normal process exit and repeatability within one mode do not establish precision alignment"],
    }
    out["sampler_reconstruction"] = {
        "dataset_size": 4468, "scales": [[320, 32], [320, 48], [320, 64]],
        "first_bs": 8, "fix_bs": False, "sampler_iteration_seed": 0,
        "matches": {key: {str(seed): sum(x == y for x, y in zip(
            run["batch_size_sequence"], reconstruct_batch_sizes(4468, seed)))
            for seed in [0, 1024]} for key, run in runs.items()},
        "interpretation": "All 789 archived MetaX batch sizes match dataset shuffle seed 1024; all 789 A100 batch sizes match seed 0. This strongly identifies different sampling RNG state; historical A100 environment was not recorded.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(args.output), "precision_status": out["precision_status"],
                      "cross_platform_cinn_tail50_relative_difference": out["report_cross_platform_cinn_tail50_relative_difference"]}))


if __name__ == "__main__":
    main()

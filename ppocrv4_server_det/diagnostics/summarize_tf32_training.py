"""Audit four standard training runs with and without mcDNN TF32."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(path.read_text())


def one(directory, pattern):
    paths = list(directory.glob(pattern))
    if len(paths) != 1:
        raise ValueError(f"Expected one {pattern} in {directory}, got {len(paths)}")
    return paths[0]


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def read_case(root, setting, mode, expected):
    case = root / setting / mode
    launch = read_json(case / "launch.json")
    if launch["returncode"] != 0:
        raise ValueError(f"Run failed: {case}")
    data = case if (case / "train.json").exists() else case / "work/metax-c500" / (mode + "-train")
    report = read_json(data / "train.json")
    log_bytes = (data / "train.log").read_bytes()
    if report["log_sha256"] != hashlib.sha256(log_bytes).hexdigest():
        raise ValueError(f"Log hash mismatch: {case}")
    log_text = log_bytes.decode(errors="replace")
    if ("Compiling subgraph with CINN backend" in log_text) != (mode == "cinn"):
        raise ValueError(f"Unexpected compilation mode: {case}")
    with np.load(data / "losses.npz") as arrays:
        loss, steps = arrays["loss"], arrays["step"]
    fingerprint = hashlib.sha256(np.stack([loss, steps.astype("float64")]).tobytes()).hexdigest()
    if fingerprint != report["losses_sha256"]:
        raise ValueError(f"Loss array hash mismatch: {case}")
    if (len(loss) != expected or len(np.unique(steps)) != expected
            or not np.all(np.diff(steps) == 1) or report["status"] != "ok"):
        raise ValueError(f"Incomplete training log: {case}")
    audit = case / "audit"
    batches = {row["ordinal"]: row for row in read_lines(one(audit, "batches-*.jsonl"))}
    updates = read_lines(one(audit, "updates-*.jsonl"))
    initial = read_json(one(audit, "initial-parameters-*-0.json"))
    metadata = read_json(one(audit, "environment-*.json"))
    if initial["phase"] != "before_first_batch_yield":
        raise ValueError(f"Initial snapshot was taken after data loading: {case}")
    if len(updates) != expected or [r["step"] for r in updates] != list(range(expected)):
        raise ValueError(f"Incomplete optimizer trace: {case}")
    consumed = [batches[row["batch_ordinal"]]["tensors"] for row in updates]
    used = {row["batch_ordinal"] for row in updates}
    other_batches = [row["tensors"] for ordinal, row in sorted(batches.items()) if ordinal not in used]
    current_hmean = re.findall(r"cur metric,[^\n]*?hmean: ([-+0-9.eE]+)", log_text)
    best_hmean = re.findall(r"best metric,[^\n]*?hmean: ([-+0-9.eE]+)", log_text)
    env = metadata["environment"]
    if env.get("MCDNN_TF32_OVERRIDE") != ("0" if setting == "off" else None):
        raise ValueError(f"Unexpected TF32 setting: {case}")
    summary = {
        "steps": expected, "all_logged_losses_finite": bool(np.isfinite(loss).all()),
        "first_logged_loss": float(loss[0]), "last_logged_loss": float(loss[-1]),
        "last_50_logged_loss_mean": float(loss[-50:].mean()),
        "initial_optimizer_parameters_sha256": initial["sha256"],
        "initial_optimizer_parameter_count": len(initial["parameters"]),
        "initial_optimizer_stop_gradient_count": sum(initial["stop_gradient"]),
        "initial_snapshot_phase": initial["phase"],
        "dataset_types": sorted({batches[u["batch_ordinal"]]["dataset"] for u in updates}),
        "lr_first": updates[0]["lr_used"], "lr_last": updates[-1]["lr_used"],
        "lr_peak": max(row["lr_used"] for row in updates),
        "environment": env, "paddle": metadata["paddle"],
        "training_entry_sha256": metadata["source_entry_sha256"],
        "validation": {"last_hmean": float(current_hmean[-1]) if current_hmean else None,
                       "reported_best_hmean": float(best_hmean[-1]) if best_hmean else None,
                       "evaluations_logged": len(current_hmean)},
        "non_update_batches_count": len(other_batches),
        "non_update_batches_sha256": hashlib.sha256(json.dumps(other_batches, sort_keys=True).encode()).hexdigest(),
    }
    return summary, loss, consumed, [row["lr_used"] for row in updates]


def compare(left, right, reference):
    a, x, inputs_a, lr_a = left
    b, y, inputs_b, lr_b = right
    inputs_equal = [i == j for i, j in zip(inputs_a, inputs_b)]
    different = [i for i, same in enumerate(inputs_equal) if not same]
    error = np.abs(x - y)
    threshold = 0.001 + 0.01 * np.abs(x if reference == "left" else y)
    indices = np.flatnonzero(error > threshold)
    mismatch_keys = sorted({u["key"] for index in different
                            for u in inputs_a[index]
                            if u not in inputs_b[index]})
    return {
        "compared_steps": len(x), "input_batches_identical": sum(inputs_equal),
        "input_batches_different": len(different),
        "first_input_difference_zero_based": different[0] if different else None,
        "different_input_components": mismatch_keys,
        "initial_optimizer_parameters_equal": a["initial_optimizer_parameters_sha256"] == b["initial_optimizer_parameters_sha256"],
        "learning_rates_equal": lr_a == lr_b,
        "training_entry_equal": a["training_entry_sha256"] == b["training_entry_sha256"],
        "non_update_batches_equal": a["non_update_batches_sha256"] == b["non_update_batches_sha256"],
        "non_update_batch_counts": [a["non_update_batches_count"], b["non_update_batches_count"]],
        "all_logged_losses_finite": bool(np.isfinite(x).all() and np.isfinite(y).all()),
        "tolerance": {"atol": 0.001, "rtol": 0.01, "reference": reference},
        "logged_loss_steps_above_tolerance": int(len(indices)),
        "first_loss_exceedance_zero_based": int(indices[0]) if len(indices) else None,
        "max_logged_loss_absolute_difference": float(error.max()),
    }


def summarize(root):
    model = Path(__file__).resolve().parents[1].name
    expected = 500
    reference = "right"
    cases = {(setting, mode): read_case(root, setting, mode, expected)
             for setting in ("default", "off") for mode in ("dynamic", "cinn")}
    return {
        "model": model,
        "loss_kind": "PaddleOCR logged smoothed loss",
        "performance_valid": False,
        "performance_note": "Input copies and hashes synchronize the device; use only for precision.",
        "initial_state_note": "Fingerprint covers all optimizer parameters before the first batch enters the model, including stop-gradient parameters present in that list; buffers outside the optimizer list are not covered.",
        "cases": {setting + "/" + mode: value[0] for (setting, mode), value in cases.items()},
        "dyn_vs_cinn": {setting: compare(cases[setting, "dynamic"], cases[setting, "cinn"], reference)
                        for setting in ("default", "off")},
        "default_vs_off": {mode: compare(cases["default", mode], cases["off", mode], "left")
                           for mode in ("dynamic", "cinn")},
    }


def plot_losses(root, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 4.8))
    styles = (("default", "dynamic", "#386cb0", "-", "Default mcDNN / Dyn"),
              ("default", "cinn", "#f28e2b", "--", "Default mcDNN / CINN"),
              ("off", "dynamic", "#2ca02c", "-", "mcDNN TF32 off / Dyn"),
              ("off", "cinn", "#c84b5e", "--", "mcDNN TF32 off / CINN"))
    for setting, mode, color, style, label in styles:
        case = root / setting / mode
        data = case if (case / "train.json").exists() else case / "work/metax-c500" / (mode + "-train")
        with np.load(data / "losses.npz") as history:
            loss = history["loss"]
        ax.plot(np.arange(len(loss)), loss, color=color, linestyle=style, linewidth=1.2, label=label)
    ax.set(xlabel="Optimizer update (zero-based)", ylabel="Logged training loss",
           title=Path(__file__).resolve().parents[1].name + ": MetaX training")
    ax.grid(alpha=0.2)
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    result = summarize(args.root)
    if args.figure:
        plot_losses(args.root, args.figure)
    print(json.dumps(result, indent=2, allow_nan=False))

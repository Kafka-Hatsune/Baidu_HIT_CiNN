"""Compare the finite CINN prefix before disk exhaustion with its fresh retry."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from summarize_tf32_training import one, read_case, read_json, read_lines


def summarize(root):
    old = root / "history/off-cinn-disk-full"
    launch, report = read_json(old / "launch.json"), read_json(old / "train.json")
    if launch["returncode"] != 1 or report["status"] != "failed(rc=1)":
        raise ValueError("Expected the archived storage failure")
    log = (old / "train.log").read_bytes()
    if b"OSError: [Errno 28] No space left on device" not in log:
        raise ValueError("Expected a disk-space failure")
    if hashlib.sha256(log).hexdigest() != report["log_sha256"]:
        raise ValueError("Archived log hash differs")
    with np.load(old / "losses.npz") as arrays:
        loss, steps = arrays["loss"], arrays["step"]
    fingerprint = hashlib.sha256(np.stack([loss, steps.astype("float64")]).tobytes()).hexdigest()
    if fingerprint != report["losses_sha256"] or len(loss) != 450 or not np.isfinite(loss).all():
        raise ValueError("Unexpected failed-run prefix")
    audit = old / "audit"
    initial = read_json(one(audit, "initial-parameters-*-0.json"))
    environment = read_json(one(audit, "environment-*.json"))
    batches = {row["ordinal"]: row for row in read_lines(one(audit, "batches-*.jsonl"))}
    updates = read_lines(one(audit, "updates-*.jsonl"))
    if initial["phase"] != "before_first_batch_yield" or [r["step"] for r in updates] != list(range(450)):
        raise ValueError("Unexpected parameter or update trace")
    consumed = [batches[row["batch_ordinal"]]["tensors"] for row in updates]
    current, new_loss, new_inputs, new_lr = read_case(root, "off", "cinn", 500)
    n = len(loss)
    difference = np.abs(loss - new_loss[:n])
    threshold = 0.001 + 0.01 * np.abs(loss)
    above = np.flatnonzero(difference > threshold)
    unequal = np.flatnonzero(loss != new_loss[:n])
    return {
        "scope": "The old run failed while saving after 450 finite updates; compare only that prefix with the complete fresh retry, not as a completed training result.",
        "compared_steps": n,
        "input_batches_identical": sum(a == b for a, b in zip(consumed, new_inputs[:n])),
        "initial_optimizer_parameters_equal": initial["sha256"] == current["initial_optimizer_parameters_sha256"],
        "learning_rates_equal": [row["lr_used"] for row in updates] == new_lr[:n],
        "training_entry_equal": environment["source_entry_sha256"] == current["training_entry_sha256"],
        "recorded_environment_equal": environment["environment"] == current["environment"],
        "old_all_losses_finite": True,
        "retry_all_losses_finite": current["all_logged_losses_finite"],
        "logged_loss_values_identical": int(np.count_nonzero(loss == new_loss[:n])),
        "first_logged_loss_difference_zero_based": int(unequal[0]) if len(unequal) else None,
        "logged_loss_steps_above_tolerance": int(len(above)),
        "first_loss_exceedance_zero_based": int(above[0]) if len(above) else None,
        "max_logged_loss_absolute_difference": float(difference.max()),
        "tolerance": {"atol": 0.001, "rtol": 0.01, "reference": "old finite CINN prefix"},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.root), indent=2, allow_nan=False))

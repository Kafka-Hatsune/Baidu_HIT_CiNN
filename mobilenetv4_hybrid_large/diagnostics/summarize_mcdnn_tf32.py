"""Summarize the uninstrumented MobileNetV4 C500 runs made by benchmark_mcdnn_tf32.sh."""
import argparse
import csv
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from statistics import median

import numpy as np


def load_json(path):
    return json.loads(path.read_text())


def change(new, reference):
    return 100 * (new / reference - 1)


def read_training(path, mode):
    report = load_json(path / "train.json")
    log_bytes = (path / "train.log").read_bytes()
    if hashlib.sha256(log_bytes).hexdigest() != report["log_sha256"]:
        raise ValueError(f"Training log hash mismatch: {path}")
    log = log_bytes.decode()
    if report["status"] != "ok" or report["mode"] != mode:
        raise ValueError(f"Training did not complete: {path}")
    if ("Compiling subgraph with CINN backend" in log) != (mode == "cinn"):
        raise ValueError(f"Unexpected compile mode: {path}")
    fps = np.array([float(x) for x in re.findall(
        r"\[Train\]\[Epoch \d+/32\]\[Iter: \d+/16\][^\n]*?\bips: ([\d.]+) samples/s", log
    )])
    with np.load(path / "losses.npz") as history:
        loss = history["loss"]
        steps = history["step"]
    if (len(fps) != 512 or not np.array_equal(steps, np.arange(512))
            or len(loss) != len(fps) or not np.isfinite(loss).all() or not (fps > 0).all()):
        raise ValueError(f"Incomplete training log: {path}")
    kept = fps[5:]
    epochs = steps // 16
    stats = {"logged_steps": len(fps), "measured_steps": len(kept),
             "median_fps": float(np.median(kept)), "p25_fps": float(np.percentile(kept, 25)),
             "p75_fps": float(np.percentile(kept, 75)),
             "median_fps_by_epoch": [float(np.median(kept[epochs[5:] == i])) for i in range(32)]}
    return stats, loss


def training_pair(raw, round_id, setting, wall_seconds):
    stats, losses = {}, {}
    flag = "0" if setting == "off" else "unset"
    for mode in ("dynamic", "cinn"):
        path = raw / f"round-{round_id}" / setting / f"{mode}-train"
        stats[mode], losses[mode] = read_training(path, mode)
        stats[mode]["entry_wall_s"] = wall_seconds[round_id, flag, mode]
    dyn, cinn = stats["dynamic"], stats["cinn"]
    stats["cinn_speedup_pct"] = change(cinn["median_fps"], dyn["median_fps"])
    stats["epochs_cinn_faster_than_dyn"] = sum(
        b > a for a, b in zip(dyn["median_fps_by_epoch"], cinn["median_fps_by_epoch"]))
    stats["logged_loss_above_tolerance"] = int(np.count_nonzero(
        np.abs(losses["cinn"] - losses["dynamic"]) > 0.001 + 0.01 * np.abs(losses["dynamic"])))
    return stats


def summarize(raw):
    settings = ("default", "off")
    modes = ("dynamic", "cinn")
    rounds = (1, 2, 3)
    with (raw / "runs.tsv").open() as file:
        runs = list(csv.DictReader(file, delimiter="\t"))
    planned = {(r, task, flag, mode) for task in ("train", "infer")
               for r in ((1,) if task == "train" else rounds)
               for flag in ("unset", "0") for mode in modes}
    planned.update((2, "train", "0", mode) for mode in modes)
    completed = [(int(x["round"]), x["workload"], x["MCDNN_TF32_OVERRIDE"], x["mode"])
                 for x in runs if x["exit_code"] == "0"]
    if len(runs) != len(planned) or set(completed) != planned:
        raise ValueError("Incomplete run matrix in runs.tsv")
    wall_seconds = {}
    for row in runs:
        if row["workload"] == "train":
            start, end = (datetime.strptime(row[k], "%Y-%m-%dT%H:%M:%SZ")
                          for k in ("started_utc", "finished_utc"))
            wall_seconds[int(row["round"]), row["MCDNN_TF32_OVERRIDE"], row["mode"]] = int((end - start).total_seconds())

    result = {}
    inputs = set()
    for setting in settings:
        inference = {}
        for mode in modes:
            latencies, first_calls = [], []
            for r in rounds:
                path = raw / f"round-{r}" / setting / f"{mode}-infer"
                timing = load_json(path / "inference.json")
                if (timing["warmup"], timing["iters"], timing["mode"], timing["feeds"]) != (
                    30, 200, mode, {"x": [1, 3, 448, 448]}
                ) or not np.isfinite(timing["steady_batch_ms"]) or timing["steady_batch_ms"] <= 0:
                    raise ValueError(f"Unexpected inference benchmark: {path}")
                inputs.add(timing["inputs_sha256"])
                latencies.append(timing["steady_batch_ms"])
                first_calls.append(timing["first_call_ms"])
            inference[mode] = {"mean_ms_per_round": latencies, "median_ms": median(latencies),
                               "first_call_ms_per_round": first_calls, "median_first_call_ms": median(first_calls)}
        diffs = []
        for r in rounds:
            comparison = load_json(raw / f"round-{r}" / setting / "comparison.json")
            if not comparison["ok"]:
                raise ValueError(f"Inference output mismatch: {r}, {setting}")
            diffs.append(comparison["outputs"]["fetch_name_0"]["max_abs_diff"])
        inference["max_output_difference_per_round"] = diffs
        inference["cinn_speedup_pct_by_round"] = [
            change(dyn, cinn) for dyn, cinn in zip(inference["dynamic"]["mean_ms_per_round"],
                                                   inference["cinn"]["mean_ms_per_round"])]
        inference["cinn_speedup_pct"] = change(inference["dynamic"]["median_ms"], inference["cinn"]["median_ms"])
        result[setting] = {"inference": inference, "training": training_pair(raw, 1, setting, wall_seconds)}
    result["off_training_repeat"] = training_pair(raw, 2, "off", wall_seconds)
    if len(inputs) != 1:
        raise ValueError("Inference inputs differ")
    result["inference_input_sha256"] = inputs.pop()
    result["off_vs_default_pct"] = {
        mode: {metric: change(result["off"][task][mode][metric], result["default"][task][mode][metric])
               for task, metric in (("inference", "median_ms"), ("training", "median_fps"))}
        for mode in modes}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, help="Directory containing runs.tsv and round-*")
    print(json.dumps(summarize(parser.parse_args().raw), indent=2, allow_nan=False))

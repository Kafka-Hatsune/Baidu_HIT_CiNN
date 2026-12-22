"""Check EarthFormer accuracy across devices and measure CINN speedups on MetaX."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "model_spec.json").read_text())
COMMIT = (HERE / "paddlescience.commit").read_text().strip()
INPUT_SHAPE = (16, 12, 24, 48, 1)
TARGET_SHAPE = (16, 14, 24, 48, 1)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_tensor(value, shape, path):
    require(value.shape == shape and value.dtype == np.float32, f"Invalid FP32 tensor in {path}")
    require(np.isfinite(value).all(), f"Non-finite values in {path}")


def read_run(root, mode, task, device):
    path = root / f"{mode}-{task}"
    measure = device == "metax_gpu"
    name = "inference" if task == "infer" else "train"
    row = json.loads((path / f"{name}.json").read_text())
    init = row["initialization"]
    require(row["case"] == "earthformer" and row["mode"] == mode, path)
    require(row["ppsci_commit"] == COMMIT and row["device"].startswith(device + ":"), path)
    require(row["paddle_compiled_with_cinn"], f"Build without CINN in {path}")
    require(init["method"] == "numpy_randomstate_v1", f"External weights in {path}")
    require(init["seed"] == row["seed"] == SPEC["seed"], f"Seed mismatch in {path}")
    require(not (path / "init.pdparams").exists(), f"Unexpected initial checkpoint in {path}")
    log = (root / f"{mode}-{task}.log").read_text(errors="replace")
    markers = log.count("Compiling subgraph with CINN backend")
    require((markers > 0) == (mode == "cinn"), f"Unexpected CINN compilation evidence in {path}")
    if measure:
        require(row["warmup"] >= 0 and row["iters"] > 0, f"Invalid iteration count in {path}")
    if task == "infer":
        with np.load(path / "inputs.npz") as saved:
            require(set(saved) == {"sst_data"}, f"Unexpected inputs in {path}")
            inputs = saved["sst_data"]
        digest = hashlib.sha256(b"sst_data" + np.ascontiguousarray(inputs).tobytes()).hexdigest()
        require(digest == row["inputs_sha256"], f"Input hash mismatch in {path}")
        with np.load(path / "outputs.npz") as outputs:
            require(set(outputs) == {"sst_target", "nino_target"}, f"Missing outputs in {path}")
            for key in outputs:
                check_tensor(outputs[key], TARGET_SHAPE, path)
        if measure:
            for field in ("first_call_ms", "steady_batch_ms"):
                require(math.isfinite(row[field]) and row[field] > 0, f"Invalid {field} in {path}")
            require(math.isclose(row["batch_per_second"], 1000 / row["steady_batch_ms"]), path)
    else:
        batch = path / "batch.npz"
        require(hashlib.sha256(batch.read_bytes()).hexdigest() == row["batch_sha256"],
                f"Batch hash mismatch in {path}")
        with np.load(batch) as saved:
            require(set(saved) == {"inputs/sst_data", "labels/sst_target"}, path)
            inputs = saved["inputs/sst_data"]
            check_tensor(saved["labels/sst_target"], TARGET_SHAPE, path)
        total = row["total_steps"]
        require(total >= SPEC["train"]["window"][1], f"Incomplete training window in {path}")
        with np.load(path / "losses.npz") as saved:
            losses = saved["loss"]
            require(losses.shape == (total,), f"Incomplete training trace in {path}")
            require(np.isfinite(losses).all() and np.array_equal(losses, row["losses"]), path)
            if measure:
                require(total == row["iters"] + row["warmup"], path)
                times = saved["step_ms"]
                require(times.shape == (total,), f"Incomplete timing trace in {path}")
                require(np.isfinite(times).all() and (times > 0).all(), path)
                require(math.isclose(float(times[0]), row["first_step_ms"]), path)
                steady = times[row["warmup"]:]
                require(math.isclose(float(steady.mean()), row["steady_step_ms"]), path)
                require(math.isclose(float(np.median(steady)), row["steady_median_ms"]), path)
    check_tensor(inputs, INPUT_SHAPE, path)
    return row, inputs, markers


def compare(left, right, task, report):
    result = subprocess.run(
        [sys.executable, str(HERE / "compare.py"), "--dynamic", str(left),
         "--cinn", str(right), "--report", str(report)],
        capture_output=True, text=True,
    )
    if result.returncode not in (0, 1) or not report.is_file():
        raise RuntimeError(result.stderr or result.stdout)
    data = json.loads(report.read_text())
    require(("outputs" if task == "infer" else "train") in data, "Wrong comparison task")
    require(data["ok"] == (result.returncode == 0), "Inconsistent comparison result")
    return data


def first_loss_from_inference(paths):
    # The pinned case uses the same batch and disables dropout during training.
    with np.load(paths["infer"] / "outputs.npz") as outputs:
        prediction = outputs["sst_target"].astype(np.float64)
    with np.load(paths["train"] / "batch.npz") as batch:
        return float(np.square(prediction - batch["labels/sst_target"]).mean())


def verify(a100, c500):
    roots = {"a100": (a100, "gpu"), "c500": (c500, "metax_gpu")}
    paths, stats, shared, versions = {}, {}, {}, {}
    reference = None

    def match(key, value):
        require(shared.setdefault(key, value) == value, f"Mismatch across runs: {key}")

    for platform, (root, device) in roots.items():
        for mode in ("dynamic", "cinn"):
            key = f"{platform}-{mode}"
            paths[key] = {}
            stats[key] = {}
            for task in ("infer", "train"):
                path = root / f"{mode}-{task}"
                paths[key][task] = path
                row, inputs, markers = read_run(root, mode, task, device)
                version = [row["paddle_version"], row["numpy_version"]]
                require(versions.setdefault(platform, version) == version, "Build mismatch")
                match("initialization", row["initialization"])
                match("weights_sha256", row["weights_sha256" if task == "infer" else "init_weights_sha256"])
                if platform == "c500":
                    stats[key][f"{task}_iterations"] = [row["warmup"], row["iters"]]
                if reference is None:
                    reference = inputs
                require(np.array_equal(reference, inputs), f"Different sst_data in {path}")
                stats[key][f"{task}_compile_markers"] = markers
                if task == "infer":
                    match("inputs_sha256", row["inputs_sha256"])
                    if platform == "c500":
                        stats[key]["infer_mean_ms"] = row["steady_batch_ms"]
                        stats[key]["first_call_ms"] = row["first_call_ms"]
                else:
                    match("train_steps", row["total_steps"])
                    match("batch_sha256", row["batch_sha256"])
                    match("gradient_flags", json.loads((path / "batch.json").read_text()))
                    match("learning_rate", row["learning_rate"])
                    match("dropout_layers_disabled", row["dropout_layers_disabled"])
                    stats[key].update(first_loss=row["losses"][0], last_loss=row["losses"][-1])
                    if platform == "c500":
                        stats[key].update(first_step_ms=row["first_step_ms"],
                                          train_mean_ms=row["steady_step_ms"],
                                          train_median_ms=row["steady_median_ms"])
            mse = first_loss_from_inference(paths[key])
            stats[key]["infer_mse"] = mse
            stats[key]["first_loss_abs_diff_from_infer_mse"] = abs(mse - stats[key]["first_loss"])

    dynamic, cinn = stats["c500-dynamic"], stats["c500-cinn"]
    speedups = {
        task: dynamic[f"{task}_mean_ms"] / cinn[f"{task}_mean_ms"]
        for task in ("infer", "train")
    }
    comparisons = {}
    with tempfile.TemporaryDirectory() as work:
        for left, right in itertools.combinations(paths, 2):
            pair = f"{left}_vs_{right}"
            comparisons[pair] = {
                task: compare(paths[left][task], paths[right][task], task, Path(work) / f"{pair}-{task}.json")
                for task in ("infer", "train")
            }
    ok = all(test["ok"] for pair in comparisons.values() for test in pair.values())
    return dict(ok=ok, shared=shared, paddle_numpy_versions=versions, runs=stats,
                metax_speedups=speedups, comparisons=comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--a100", "--c500", "--report"):
        parser.add_argument(flag, type=Path, required=True)
    args = parser.parse_args()
    summary = verify(args.a100, args.c500)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"ok": summary["ok"], "metax_speedups": summary["metax_speedups"]}, indent=2))
    sys.exit(0 if summary["ok"] else 1)

"""Verify the archived paddleocr_vl runs, or compare one or two new result directories."""
import argparse
import json
from pathlib import Path

import numpy as np

MODEL = "paddleocr_vl"


def read(root, mode, task):
    path = root / f"{mode}-{task}"
    if not (path / "complete").is_file():
        raise RuntimeError(f"Incomplete run: {path}")
    data = path / "data"
    metrics = json.loads((data / "metrics.json").read_text())
    if metrics["model"] != MODEL:
        raise ValueError(f"Expected {MODEL} metrics in {data}")
    return metrics, data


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


def verify_run(root, mode, task, device):
    metrics, data = read(root, mode, task)
    label = f"{root}/{mode}-{task}"
    times = np.array(metrics["times_ms"])
    if (metrics["device"] != device or metrics["mode"] != mode or metrics["task"] != task):
        raise ValueError(f"{label} metadata does not match its directory")
    if len(times) != metrics["iterations"] or not np.all(np.isfinite(times) & (times > 0)):
        raise ValueError(f"{label} has invalid timings")
    if np.median(times) != metrics["median_ms"]:
        raise ValueError(f"{label} has an inconsistent median")
    log = (data.parent / "run.log").read_text()
    if f"completed {task} {mode}," not in log or (
        ("Compiling subgraph with CINN backend" in log) != (mode == "cinn")
    ):
        raise ValueError(f"{label} log does not confirm the execution mode")
    if task == "train":
        loss = np.array(metrics["losses"])
        if (metrics["warmup"] != 5 or len(times) != 500 or len(loss) != 505
                or not np.isfinite(loss).all() or loss[-1] != metrics["loss_last"]
                or 1000 / metrics["median_ms"] != metrics["samples_per_s"]):
            raise ValueError(f"{label} has an inconsistent training record")
    else:
        logits = np.load(data / "logits.npy", mmap_mode="r", allow_pickle=False)
        if (metrics["warmup"] != 10 or len(times) != 200 or not np.isfinite(logits).all()
                or np.abs(logits).max() != metrics["max_abs_logits"]):
            raise ValueError(f"{label} has an inconsistent inference record")


def compare_pair(first, first_mode, second, second_mode, tasks=("train", "infer")):
    return {
        task: compare(first, first_mode, second, second_mode, task)
        for task in tasks
    }


def verify_archive():
    results = Path(__file__).resolve().parent / "results"
    metax, a100 = results / "metax-c500", results / "a100"
    for root, device in ((metax, "metax_gpu:0"), (a100, "gpu:0")):
        for mode in ("dynamic", "cinn"):
            for task in ("train", "infer"):
                verify_run(root, mode, task, device)
        expected = json.loads((root / "comparison.json").read_text())
        if compare_pair(root, "dynamic", root, "cinn") != expected:
            raise ValueError(f"{root} differs from its published comparison")

    expected = json.loads((results / "comparison.json").read_text())
    for mode, key in (("dynamic", "cross_dyn"), ("cinn", "cross_cinn")):
        if compare_pair(metax, mode, a100, mode) != expected[key]:
            raise ValueError(f"{MODEL} cross-platform {mode} results differ")
    loss = expected["cross_cinn"]["train"]
    if loss["loss_gap"] / abs(loss["b_loss"]) != expected["cross_cinn_relative_final_loss_error"]:
        raise ValueError(f"{MODEL} relative final loss error differs")
    print(f"{MODEL}: verified 8 archived runs on MetaX and A100")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", nargs="?", type=Path, help="result directory for one run of both modes")
    parser.add_argument("second", nargs="?", type=Path, help="corresponding results on a second platform")
    parser.add_argument("--task", choices=("train", "infer", "all"), default="all",
                        help="tasks to compare in supplied result directories")
    parser.add_argument("--report", type=Path, help="write the comparison JSON to this file")
    args = parser.parse_args()
    if args.first is None:
        if args.task != "all" or args.report is not None:
            parser.error("--task and --report require a result directory")
        verify_archive()
        return
    tasks = ("train", "infer") if args.task == "all" else (args.task,)
    if args.second is None:
        report = {"dynamic-cinn": compare_pair(args.first, "dynamic", args.first, "cinn", tasks)}
    else:
        report = {
            f"{mode}-{mode}": compare_pair(args.first, mode, args.second, mode, tasks)
            for mode in ("dynamic", "cinn")
        }
    rendered = json.dumps(report, indent=2, allow_nan=False)
    if args.report is not None:
        args.report.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()

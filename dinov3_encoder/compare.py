"""Verify raw artifacts and compare this model across execution modes or devices."""
import argparse
import json
from pathlib import Path

import numpy as np

MODEL = "dinov3_encoder"


def read(root, mode, task):
    path = root / f"{mode}-{task}"
    if not (path / "complete").is_file():
        raise ValueError(f"Incomplete run: {path}")
    record = json.loads((path / "data/metrics.json").read_text())
    if (record["model"], record["mode"], record["task"]) != (MODEL, mode, task):
        raise ValueError(f"Incorrect run identity: {path}")
    times = np.asarray(record["times_ms"])
    assert len(times) == record["iterations"] and np.isfinite(times).all() and (times > 0).all()
    assert float(np.median(times)) == record["median_ms"]
    assert record["batch_size"] * 1000 / record["median_ms"] == record["samples_per_s"]
    log = (path / "run.log").read_text()
    assert ("Compiling subgraph with CINN backend" in log) == (mode == "cinn")
    assert f"completed {task} {mode}," in log
    rows = [json.loads(line) for line in (path / "data/steps.jsonl").read_text().splitlines()]
    assert len(rows) == record["warmup"] + record["iterations"]
    assert [r["elapsed_ms"] for r in rows if not r["warmup"]] == record["times_ms"]
    if task == "train":
        assert [r["loss"] for r in rows] == record["losses"]
        assert np.isfinite(record["losses"]).all() and record["losses"][-1] == record["loss_last"]
    return record, path / "data"


def compare(root_a, mode_a, root_b, mode_b, task):
    a, pa = read(root_a, mode_a, task)
    b, pb = read(root_b, mode_b, task)
    for key in ("model", "task", "seed", "batch_size", "warmup", "iterations", "parameters", "initial_hash",
                "samples_hash", "checkpoint_sha256", "source_commit", "runner_sha256", "scope", "math_flags", "optimizer", "learning_rate", "weight_decay"):
        if a.get(key) != b.get(key):
            raise ValueError(f"Mismatched {key}: {a.get(key)} vs {b.get(key)}")
    if mode_a == mode_b == "cinn" and a["deny_cinn_ops"] != b["deny_cinn_ops"]:
        raise ValueError("CINN exclusions differ")
    out = dict(a_median_ms=a["median_ms"], b_median_ms=b["median_ms"],
               speedup_pct=100 * (a["median_ms"] / b["median_ms"] - 1),
               a_fps=a["samples_per_s"], b_fps=b["samples_per_s"])
    if task == "train":
        x, y = np.asarray(a["losses"]), np.asarray(b["losses"])
        diff = np.abs(x - y)
        out.update(a_loss=float(x[-1]), b_loss=float(y[-1]), final_abs_error=float(diff[-1]),
                   final_relative_error=float(diff[-1] / max(abs(y[-1]), 1e-12)),
                   max_step_abs_error=float(diff.max()),
                   trajectory_allclose_atol_1e3_rtol_1pct=bool(np.allclose(x, y, atol=1e-3, rtol=.01)))
    else:
        xa, xb = np.load(pa / "outputs.npz", allow_pickle=False), np.load(pb / "outputs.npz", allow_pickle=False)
        assert xa.files == xb.files
        comparisons = {}
        for key in xa.files:
            x, y = xa[key].astype("float64"), xb[key].astype("float64")
            assert np.isfinite(x).all() and np.isfinite(y).all()
            if key.endswith("_detections"):
                # NMS tie ordering is not stable; dense scores/distances carry the elementwise comparison.
                ax, by = x[x[:, 1] >= .05], y[y[:, 1] >= .05]
                comparisons[key] = dict(a_shape=list(x.shape), b_shape=list(y.shape),
                                         a_count_score_ge_0_05=len(ax), b_count_score_ge_0_05=len(by))
                continue
            assert x.shape == y.shape, (key, x.shape, y.shape)
            diff = np.abs(x - y)
            comparisons[key] = dict(max_abs_error=float(diff.max(initial=0)), mean_abs_error=float(diff.mean()),
                                   relative_l2_error=float(np.linalg.norm(x-y) / max(np.linalg.norm(y), 1e-12)),
                                   allclose_atol_rtol_1e4=bool(np.allclose(x, y, atol=1e-4, rtol=1e-4)))
        primary = "features" if MODEL == "dinov3_encoder" else "scores"
        selected = [value for key, value in comparisons.items() if key.endswith("_" + primary)]
        out.update(a_max_abs_output=a["max_abs_output"], b_max_abs_output=b["max_abs_output"],
                   max_abs_error=max(x["max_abs_error"] for x in selected),
                   output_comparisons=comparisons)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", nargs="?", type=Path)
    parser.add_argument("second", nargs="?", type=Path)
    parser.add_argument("--task", choices=("train", "infer", "all"), default="all")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.first is None:
        root = Path(__file__).resolve().parent / "results"
        args.first, args.second = root / "metax-c500", root / "a100"
    tasks = ("train", "infer") if args.task == "all" else (args.task,)
    report = {"dynamic-cinn": {task: compare(args.first, "dynamic", args.first, "cinn", task) for task in tasks}}
    if args.second is not None:
        report["second_dynamic-cinn"] = {task: compare(args.second, "dynamic", args.second, "cinn", task) for task in tasks}
        for mode in ("dynamic", "cinn"):
            report["cross_" + mode] = {task: compare(args.first, mode, args.second, mode, task) for task in tasks}
    rendered = json.dumps(report, indent=2, allow_nan=False)
    if args.report:
        args.report.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()

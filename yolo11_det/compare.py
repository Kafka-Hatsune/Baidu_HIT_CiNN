"""Verify raw artifacts and compare this model across execution modes or devices."""
import argparse
import json
from pathlib import Path

import numpy as np

MODEL = "yolo11_det"


def read(root, mode, task):
    path = root / f"{mode}-{task}"
    if not (path / "complete").is_file():
        raise ValueError(f"Incomplete run: {path}")
    assert (path / "exit_code").read_text().strip() == "0"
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
    assert [r["step"] for r in rows] == list(range(len(rows)))
    assert [r["warmup"] for r in rows] == [i < record["warmup"] for i in range(len(rows))]
    assert [r["elapsed_ms"] for r in rows if not r["warmup"]] == record["times_ms"]
    if task == "train":
        assert [r["loss"] for r in rows] == record["losses"]
        assert np.isfinite(record["losses"]).all() and record["losses"][-1] == record["loss_last"]
    return record, path / "data"


def match_detections(x, y):
    """Check equal NMS result sets up to permutation with one-to-one matching."""
    compatible = ((x[:, None, 0] == y[None, :, 0]) &
                  np.isclose(x[:, None, 1:], y[None, :, 1:], atol=1e-4, rtol=1e-4).all(axis=2))
    owner = np.full(len(y), -1, dtype=int)
    def augment(i, seen):
        for j in np.flatnonzero(compatible[i]):
            if seen[j]:
                continue
            seen[j] = True
            if owner[j] < 0 or augment(owner[j], seen):
                owner[j] = i
                return True
        return False
    count = sum(augment(i, np.zeros(len(y), dtype=bool)) for i in range(len(x)))
    matched = [(int(i), j) for j, i in enumerate(owner) if i >= 0]
    return dict(matched_rows=count, a_unmatched_rows=len(x)-count, b_unmatched_rows=len(y)-count,
                matched_allclose=count == len(x) == len(y),
                max_matched_score_abs_error=max((float(abs(x[i,1]-y[j,1])) for i,j in matched), default=0.),
                max_matched_coordinate_abs_error=max((float(np.max(np.abs(x[i,2:]-y[j,2:]))) for i,j in matched), default=0.))


def read_training(root, mode):
    path = root / f"{mode}-train"
    if (path / "complete").is_file():
        record, data = read(root, mode, "train")
        return dict(record, complete=True), data
    code = path / "exit_code"
    if not code.is_file() or int(code.read_text()) == 0:
        raise ValueError(f"Run is still pending or lacks failure evidence: {path}")
    record = json.loads((path / "data/run.json").read_text())
    assert (record["model"], record["mode"], record["task"]) == (MODEL, mode, "train")
    failure = json.loads((path / "data/failure.json").read_text())
    rows = [json.loads(line) for line in (path / "data/steps.jsonl").read_text().splitlines()]
    assert len(rows) < record["warmup"] + record["iterations"]
    assert [row["step"] for row in rows] == list(range(len(rows)))
    assert np.isfinite([row["loss"] for row in rows]).all()
    assert ("Compiling subgraph with CINN backend" in (path / "run.log").read_text()) == (mode == "cinn")
    record.update(complete=False, failure=failure, exit_code=int(code.read_text()),
                  losses=[row["loss"] for row in rows], loss_last=None, median_ms=None, samples_per_s=None)
    return record, path / "data"


def compare(root_a, mode_a, root_b, mode_b, task):
    a, pa = read_training(root_a, mode_a) if task == "train" else read(root_a, mode_a, task)
    b, pb = read_training(root_b, mode_b) if task == "train" else read(root_b, mode_b, task)
    for key in ("model", "task", "seed", "batch_size", "warmup", "iterations", "parameters", "initial_hash",
                "samples_hash", "checkpoint_sha256", "source_commit", "runner_sha256", "scope", "math_flags", "optimizer", "learning_rate", "weight_decay"):
        if a.get(key) != b.get(key):
            raise ValueError(f"Mismatched {key}: {a.get(key)} vs {b.get(key)}")
    if mode_a == mode_b == "cinn" and a["deny_cinn_ops"] != b["deny_cinn_ops"]:
        raise ValueError("CINN exclusions differ")
    out = dict(a_median_ms=a["median_ms"], b_median_ms=b["median_ms"],
               speedup_pct=(100 * (a["median_ms"] / b["median_ms"] - 1) if a["median_ms"] and b["median_ms"] else None),
               a_fps=a["samples_per_s"], b_fps=b["samples_per_s"])
    if task == "train":
        count = min(len(a["losses"]), len(b["losses"]))
        x, y = np.asarray(a["losses"][:count]), np.asarray(b["losses"][:count])
        diff = np.abs(x - y)
        relative = diff / np.maximum(np.abs(y), 1e-12)
        failed = np.flatnonzero(~np.isclose(x, y, atol=1e-3, rtol=.01))
        complete = a["complete"] and b["complete"]
        out.update(a_loss=a["loss_last"], b_loss=b["loss_last"],
                   final_abs_error=float(diff[-1]) if complete else None,
                   final_relative_error=float(relative[-1]) if complete else None,
                   max_step_abs_error=float(diff.max()) if count else None,
                   tolerance={"atol": 1e-3, "rtol": .01},
                   max_step_relative_error=float(relative.max()) if count else None,
                   median_step_relative_error=float(np.median(relative)) if count else None,
                   failed_steps=failed.tolist(), steps_compared=count,
                   required_steps=a["warmup"]+a["iterations"], complete=complete,
                   a_completed_steps=len(a["losses"]), b_completed_steps=len(b["losses"]),
                   a_failure=a.get("failure"), b_failure=b.get("failure"),
                   compared_prefix_allclose=bool(count) and not bool(len(failed)),
                   trajectory_allclose=complete and not bool(len(failed)))
    else:
        xa, xb = np.load(pa / "outputs.npz", allow_pickle=False), np.load(pb / "outputs.npz", allow_pickle=False)
        assert xa.files == xb.files
        comparisons = {}
        for key in xa.files:
            x, y = xa[key].astype("float64"), xb[key].astype("float64")
            assert np.isfinite(x).all() and np.isfinite(y).all()
            if key.endswith("_detections"):
                # NMS row ordering is not stable; compare complete sets via one-to-one matching.
                ax, by = x[x[:, 1] >= .05], y[y[:, 1] >= .05]
                comparisons[key] = dict(a_shape=list(x.shape), b_shape=list(y.shape),
                                         a_count_score_ge_0_05=len(ax), b_count_score_ge_0_05=len(by),
                                         **match_detections(x,y))
                continue
            assert x.shape == y.shape, (key, x.shape, y.shape)
            diff = np.abs(x - y)
            comparisons[key] = dict(max_abs_error=float(diff.max(initial=0)), mean_abs_error=float(diff.mean()),
                                   relative_l2_error=float(np.linalg.norm(x-y) / max(np.linalg.norm(y), 1e-12)),
                                   allclose=bool(np.allclose(x, y, atol=1e-4, rtol=1e-4)))
        primary = "scores"
        selected = [value for key, value in comparisons.items() if key.endswith("_" + primary)]
        out.update(a_max_abs_output=a["max_abs_output"], b_max_abs_output=b["max_abs_output"],
                   max_abs_error=max(x["max_abs_error"] for x in selected),
                   tolerance={"atol": 1e-4, "rtol": 1e-4},
                   dense_allclose=all(v.get("allclose", True) for v in comparisons.values()),
                   nms_allclose=all(v.get("matched_allclose", True) for v in comparisons.values()),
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

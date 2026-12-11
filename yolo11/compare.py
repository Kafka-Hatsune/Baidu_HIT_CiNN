"""Verify raw artifacts and compare this model across execution modes or devices."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

MODEL = "yolo11_cls_n"


def read(root, mode, task):
    path = root / f"{mode}-{task}"
    if not (path / "complete").is_file():
        raise ValueError(f"Incomplete run: {path}")
    assert (path / "exit_code").read_text().strip() == "0"
    record = json.loads((path / "data/metrics.json").read_text())
    launch = json.loads((path / "launch.json").read_text())
    assert launch["exit_code"] == 0 and launch["finished_utc"] >= launch["started_utc"]
    assert launch["script_sha256"]["run_model.py"] == record["runner_sha256"]
    assert hashlib.sha256((path / "data/batch_indices.npy").read_bytes()).hexdigest() == record["batch_order_sha256"]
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


def compare(root_a, mode_a, root_b, mode_b, task, *, bn_ablation=False):
    a, pa = read(root_a, mode_a, task)
    b, pb = read(root_b, mode_b, task)
    for key in ("model", "task", "seed", "batch_size", "warmup", "iterations", "parameters", "initial_hash",
                "samples_hash", "checkpoint_sha256", "source_commit", "runner_sha256", "scope", "math_flags", "optimizer", "learning_rate", "weight_decay", "batch_order_sha256", "input_sha256", "label_sha256",
                "source_sha256", "patched_source_sha256", "data_manifest_sha256", "native_batch_norm", "preprocessing", "loss"):
        if a.get(key) != b.get(key):
            raise ValueError(f"Mismatched {key}: {a.get(key)} vs {b.get(key)}")
    if bn_ablation:
        bn_ops = ["pd_op.batch_norm", "pd_op.batch_norm_"]
        if mode_a != mode_b or a.get("bn_forward_blacklist") != bn_ops or b.get("bn_forward_blacklist") != []:
            raise ValueError("Expected matching execution modes with BN forward blacklist on then off")
        if sorted(set(a["prim_forward_blacklist"]) - set(bn_ops)) != b["prim_forward_blacklist"]:
            raise ValueError("Other primitive decomposition settings differ")
        for key in ("device", "paddle", "paddle_commit", "python", "numpy", "flags"):
            if a[key] != b[key]:
                raise ValueError(f"Mismatched ablation setting: {key}")
        if json.loads((pa / "runtime.json").read_text()) != json.loads((pb / "runtime.json").read_text()):
            raise ValueError("Ablation runs used different runtime libraries or grid-reduce settings")
    elif a.get("prim_forward_blacklist") != b.get("prim_forward_blacklist"):
        raise ValueError("Forward blacklists differ between benchmark runs")
    if a["deny_cinn_ops"] or b["deny_cinn_ops"]:
        raise ValueError("Unexpected CINN operator exclusion")
    for key in ("NVIDIA_TF32_OVERRIDE", "MCDNN_TF32_OVERRIDE", "FLAGS_cudnn_deterministic", "OMP_NUM_THREADS"):
        if a["flags"][key] != b["flags"][key]:
            raise ValueError(f"Mismatched runtime flag: {key}")
    out = dict(a_median_ms=a["median_ms"], b_median_ms=b["median_ms"],
               speedup_pct=100 * (a["median_ms"] / b["median_ms"] - 1),
               a_fps=a["samples_per_s"], b_fps=b["samples_per_s"])
    if task == "train":
        x, y = np.asarray(a["losses"]), np.asarray(b["losses"])
        diff = np.abs(x - y)
        relative = diff / np.maximum(np.abs(y), 1e-12)
        failed = np.flatnonzero(~np.isclose(x, y, atol=1e-3, rtol=.01))
        out.update(a_loss=float(x[-1]), b_loss=float(y[-1]), final_abs_error=float(diff[-1]),
                   final_relative_error=float(diff[-1] / max(abs(y[-1]), 1e-12)),
                   max_step_abs_error=float(diff.max()),
                   tolerance={"atol": 1e-3, "rtol": .01},
                   max_step_relative_error=float(relative.max()), median_step_relative_error=float(np.median(relative)),
                   failed_steps=failed.tolist(), trajectory_allclose=not bool(len(failed)))
    else:
        xa, xb = np.load(pa / "outputs.npz", allow_pickle=False), np.load(pb / "outputs.npz", allow_pickle=False)
        assert xa.files == xb.files
        assert float(np.abs(xa["logits"]).max()) == a["max_abs_output"]
        assert float(np.abs(xb["logits"]).max()) == b["max_abs_output"]
        comparisons = {}
        for key in xa.files:
            x, y = xa[key].astype("float64"), xb[key].astype("float64")
            assert np.isfinite(x).all() and np.isfinite(y).all()
            assert x.shape == y.shape, (key, x.shape, y.shape)
            diff = np.abs(x - y)
            comparisons[key] = dict(max_abs_error=float(diff.max(initial=0)), mean_abs_error=float(diff.mean()),
                                   relative_l2_error=float(np.linalg.norm(x-y) / max(np.linalg.norm(y), 1e-12)),
                                   allclose=bool(np.allclose(x, y, atol=1e-4, rtol=1e-4)))
        selected = [comparisons["logits"]]
        out.update(a_max_abs_output=a["max_abs_output"], b_max_abs_output=b["max_abs_output"],
                   max_abs_error=max(x["max_abs_error"] for x in selected),
                   tolerance={"atol": 1e-4, "rtol": 1e-4},
                   dense_allclose=all(v.get("allclose", True) for v in comparisons.values()),
                   output_comparisons=comparisons,
                   top1_prediction_agreement=bool(np.array_equal(xa["logits"].argmax(-1), xb["logits"].argmax(-1))),
                   a_subset_top1=a["top1"], b_subset_top1=b["top1"])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", nargs="?", type=Path)
    parser.add_argument("second", nargs="?", type=Path)
    parser.add_argument("--task", choices=("train", "infer", "all"), default="all")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--bn-ablation", action="store_true",
                        help="compare blacklist on (first) with off (second) on the same device")
    args = parser.parse_args()
    if args.bn_ablation and (args.first is None or args.second is None):
        parser.error("--bn-ablation requires the on and off result directories")
    if args.first is None:
        root = Path(__file__).resolve().parent / "results"
        args.first, args.second = root / "metax-c500", root / "a100"
    tasks = ("train", "infer") if args.task == "all" else (args.task,)
    if args.bn_ablation:
        report = {mode: {task: compare(args.first, mode, args.second, mode, task, bn_ablation=True)
                         for task in tasks} for mode in ("dynamic", "cinn")}
    else:
        report = {"dynamic-cinn": {task: compare(args.first, "dynamic", args.first, "cinn", task) for task in tasks}}
    if not args.bn_ablation and args.second is not None:
        report["second_dynamic-cinn"] = {task: compare(args.second, "dynamic", args.second, "cinn", task) for task in tasks}
        for mode in ("dynamic", "cinn"):
            report["cross_" + mode] = {task: compare(args.first, mode, args.second, mode, task) for task in tasks}
    rendered = json.dumps(report, indent=2, allow_nan=False)
    if args.report:
        args.report.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()

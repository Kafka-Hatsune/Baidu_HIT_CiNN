"""Recompute per-platform Triton ablations and cross-platform numerical differences."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np


def arrays(first, second):
    with np.load(first, allow_pickle=False) as a, np.load(second, allow_pickle=False) as b:
        if set(a.files) != set(b.files):
            raise ValueError(f"Different tensor names: {first}, {second}")
        details = {}
        for key in a.files:
            x, y = a[key].astype("float64"), b[key].astype("float64")
            if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError(f"Invalid tensor {key}: {first}, {second}")
            delta = x - y
            close = np.isclose(x, y, rtol=1e-5, atol=1e-6)
            details[key] = dict(shape=list(x.shape), max_abs=float(np.abs(delta).max()),
                                relative_l2=float(np.linalg.norm(delta) / max(np.linalg.norm(x), 1e-30)),
                                elements=int(x.size), violations_1e_5_1e_6=int((~close).sum()),
                                allclose_1e_5_1e_6=bool(close.all()))
        return dict(max_abs=max(x["max_abs"] for x in details.values()), tensors=details)


def compare(a, b, cross_platform=False):
    ma, mb = a["metrics"], b["metrics"]
    for key in ("scope", "task", "seed", "parameters", "initial_hash", "samples_hash",
                "paddleformers_commit", "warmup", "iterations"):
        if ma[key] != mb[key]:
            raise ValueError(f"Mismatched {key} in {a['path']} and {b['path']}")
    if not cross_platform:
        for key in ("paddle", "paddle_commit", "python", "triton", "use-triton-in-paddle"):
            if ma[key] != mb[key]:
                raise ValueError(f"Mismatched {key} in {a['path']} and {b['path']}")
    result = dict(first=str(a["path"]), second=str(b["path"]),
                  first_ms=ma["median_ms"], second_ms=mb["median_ms"],
                  second_speedup_pct=100 * (ma["median_ms"] / mb["median_ms"] - 1))
    for name in ("first_outputs.npz", "last_outputs.npz", "first_gradients.npz"):
        pa, pb = a["path"] / "data" / name, b["path"] / "data" / name
        if pa.exists() and pb.exists():
            result[name] = arrays(pa, pb)
    if ma["task"] == "train":
        x, y = np.asarray(ma["losses"]), np.asarray(mb["losses"])
        if x.shape != y.shape:
            raise ValueError("Loss trajectories have different lengths")
        result.update(first_loss=float(x[-1]), second_loss=float(y[-1]),
                      final_loss_abs=float(abs(x[-1] - y[-1])), max_step_loss_abs=float(np.abs(x - y).max()))
    return result


def read(root):
    manifest = json.loads((root / "manifest.json").read_text())
    complete = json.loads((root / "complete.json").read_text())
    status_files = sorted(root.glob("repeat-*/*/*/status.json"))
    if complete["attempted"] != len(status_files):
        raise ValueError(f"Incomplete archive: {root}")
    records, failures = {}, []
    for status_file in status_files:
        status = json.loads(status_file.read_text())
        key = tuple(status[x] for x in ("scope", "task", "mode", "variant"))
        path = status_file.parent
        if status["status"] != "ok":
            failure_file = path / "data/failure.json"
            error = json.loads(failure_file.read_text()) if failure_file.exists() else {}
            failures.append(dict(case=key, path=str(path), returncode=status["returncode"],
                                 stage=error.get("stage"), error=error.get("error")))
            continue
        metrics = json.loads((path / "data/metrics.json").read_text())
        if tuple(metrics[x] for x in ("scope", "task", "mode", "variant")) != key:
            raise ValueError(f"Case metadata mismatch: {path}")
        times = np.asarray(metrics["times_ms"])
        if len(times) != metrics["iterations"] or not np.isfinite(times).all() or np.any(times <= 0):
            raise ValueError(f"Invalid timings: {path}")
        if float(np.median(times)) != metrics["median_ms"]:
            raise ValueError(f"Invalid median: {path}")
        if metrics["mode"] == "cinn" and not status["cinn_compiled"]:
            raise ValueError(f"Unverified CINN result: {path}")
        required = ["first_outputs.npz", "last_outputs.npz"]
        if metrics["task"] == "train":
            required.append("first_gradients.npz")
            losses = np.asarray(metrics["losses"])
            if len(losses) != metrics["warmup"] + metrics["iterations"] or not np.isfinite(losses).all():
                raise ValueError(f"Invalid loss trajectory: {path}")
            if float(losses[-1]) != metrics["loss_last"]:
                raise ValueError(f"Invalid final loss: {path}")
        for name in required:
            if not (path / "data" / name).is_file():
                raise ValueError(f"Missing {name}: {path}")
        records.setdefault(key, []).append(dict(path=path, metrics=metrics, repeat=status["repeat"]))
    for key, values in records.items():
        values.sort(key=lambda x: x["repeat"])
        if [x["repeat"] for x in values] != list(range(1, manifest["repeats"] + 1)):
            raise ValueError(f"Missing or failed repetition for {key}: {root}")
    if {tuple(x["case"]) for x in failures} != {tuple(x) for x in complete["failed_cases"]}:
        raise ValueError(f"Failure manifest mismatch: {root}")
    scopes = ("rope", "model") if manifest["scope"] == "all" else (manifest["scope"],)
    expected = set(itertools.product(scopes, ("infer", "train"), ("dynamic", "cinn"), ("native", "triton")))
    if set(records) | {tuple(x["case"]) for x in failures} != expected:
        raise ValueError(f"Missing matrix cases: {root}")
    return records, failures


def summarize(root):
    records, failures = read(root)
    groups, comparisons = [], []
    for key, values in records.items():
        medians = [x["metrics"]["median_ms"] for x in values]
        groups.append(dict(case=key, repeats=len(values), process_medians_ms=medians,
                           median_ms=float(np.median(medians)), min_ms=min(medians), max_ms=max(medians)))
    pairs = []
    for scope, task, mode in itertools.product(("rope", "model"), ("infer", "train"), ("dynamic", "cinn")):
        pairs.append(((scope, task, mode, "native"), (scope, task, mode, "triton")))
    for scope, task, variant in itertools.product(("rope", "model"), ("infer", "train"), ("native", "triton")):
        pairs.append(((scope, task, "dynamic", variant), (scope, task, "cinn", variant)))
    for ka, kb in pairs:
        if ka in records and kb in records:
            comparisons.append(dict(first_case=ka, second_case=kb,
                repeat_comparisons=[compare(a, b) for a, b in zip(records[ka], records[kb])],
                speedup_pct=100 * (np.median([x["metrics"]["median_ms"] for x in records[ka]]) /
                                   np.median([x["metrics"]["median_ms"] for x in records[kb]]) - 1)))
    return dict(root=str(root), groups=groups, comparisons=comparisons, failures=failures), records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report, records = [], []
    for root in args.roots:
        summary, values = summarize(root)
        report.append(summary)
        records.append(values)
    cross = []
    if len(records) == 2:
        for key in sorted(set(records[0]) & set(records[1])):
            pairs = []
            for a, b in zip(records[0][key], records[1][key]):
                result = compare(a, b, cross_platform=True)
                # Hardware-to-hardware timing ratios do not measure the patch's effect.
                result.pop("second_speedup_pct")
                pairs.append(result)
            cross.append(dict(case=key, repeat_comparisons=pairs))
    args.output.write_text(json.dumps(dict(platforms=report, cross_platform=cross), indent=2, allow_nan=False) + "\n")
    print(f"Wrote {args.output}: {sum(len(x['groups']) for x in report)} groups, "
          f"{sum(len(x['failures']) for x in report)} failed cases")


if __name__ == "__main__":
    main()

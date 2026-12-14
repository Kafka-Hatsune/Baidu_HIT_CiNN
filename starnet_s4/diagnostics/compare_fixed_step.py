"""Validate matching inputs and compare the saved first backward from each mode."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from audit_fixed_step import digest, fingerprint


def load(root, mode):
    folder = root / mode
    if int(folder.with_suffix(".exit").read_text()) != 0:
        raise RuntimeError(f"Failed run {mode}")
    record = json.loads((folder / "result.json").read_text())
    log = folder.with_suffix(".log").read_text(errors="replace")
    if len(record["trials"]) != 4 or "AUDIT_COMPLETE 4" not in log:
        raise ValueError(f"Incomplete run {mode}")
    if any(t["state_sha256"] != record["initial_state_sha256"] for t in record["trials"]):
        raise ValueError("Initial state changed")
    with np.load(folder / "first.npz") as data:
        arrays = {k: data[k] for k in data.files}
    if set(record["first"]) != set(arrays) or fingerprint(arrays) != record["trials"][0]["result_sha256"]:
        raise ValueError("Unverified arrays")
    if any(digest(a) != record["first"][k]["sha256"] for k, a in arrays.items()):
        raise ValueError("Array changed")
    changed = [t["changed"] for t in record["trials"]]
    summary = {"loss": [t["losses"]["/loss"] for t in record["trials"]],
               "launches": log.count("Launching kernel on metax_gpu:"),
               "cooperative": log.count("cooperative=1"),
               "compilations": log.count("ompiling subgraph with CINN backend")}
    for kind in ("grad", "out"):
        keys = [k for k in arrays if k.startswith(kind + "/")]
        changes = [k for k in keys if any(k in d for d in changed)]
        summary[kind] = {"count": len(keys), "changed": len(changes),
                         "max_abs": max((d[k]["max_abs"] for d in changed for k in changes if k in d), default=0)}
    return record, arrays, summary


def compare(a, b):
    if a.keys() != b.keys():
        raise ValueError(f"Names differ: {a.keys() ^ b.keys()}")
    score = {}
    for kind in ("out", "grad"):
        diff2 = norm2 = 0.
        items = {}
        for k in a:
            if not k.startswith(kind + "/"):
                continue
            x, y = a[k], b[k]
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError(f"Shape or dtype mismatch for {k}")
            x = x.astype("float64")
            delta = x - y
            sq = float(np.sum(delta * delta))
            base = float(np.sum(x * x))
            items[k] = {"max_abs": float(np.max(np.abs(delta))),
                        "relative_l2": sq**.5 / max(base**.5, 1e-30),
                        "different_elements": int(np.count_nonzero(delta))}
            diff2 += sq
            norm2 += base
        worst = max(items, key=lambda k: items[k]["max_abs"])
        score[kind] = {"relative_l2": diff2**.5 / max(norm2**.5, 1e-30),
                       "max_abs": items[worst]["max_abs"], "largest_abs_tensor": worst,
                       "count": len(items), "changed": sum(i["max_abs"] != 0 for i in items.values()),
                       "tensors": items}
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--modes", nargs="+", default=["dynamic", "cinn", "grid-off", "deterministic/dynamic", "deterministic/cinn"])
    args = parser.parse_args()
    values = {}
    result = {"repeats": {}, "comparisons": {}}
    for mode in args.modes:
        rec, values[mode], result["repeats"][mode] = load(args.root, mode)
        identity = {k: rec[k] for k in ("model", "paddle", "commit", "device", "seed", "batch_index",
                                         "config_sha256", "source_sha256", "input_sha256", "initial_state_sha256")}
        if result.setdefault("verified", identity) != identity:
            raise ValueError(f"Inputs, initial weights or program differ in {mode}")
    for a, b in itertools.combinations(args.modes, 2):
        if "/" in b and a != b.split("/")[-1] and a != "deterministic/dynamic":
            continue
        pair = compare(values[a], values[b])
        pair["loss_abs"] = abs(result["repeats"][a]["loss"][0] - result["repeats"][b]["loss"][0])
        result["comparisons"][f"{a} vs {b}"] = pair
        print(a, b, "loss abs", pair["loss_abs"], "grad relative L2", pair["grad"]["relative_l2"])
    (args.root / "summary.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()

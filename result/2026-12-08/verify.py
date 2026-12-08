"""Recompute the published four-model comparison from the archived outputs."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "benchmarks/transformers"))
from compare import compare, read


def verify_run(root, mode, task, device):
    metrics, data = read(root, mode, task)
    label = f"{root.relative_to(REPO)}/{mode}-{task}"
    times = np.array(metrics["times_ms"])
    if (metrics["device"] != device or metrics["mode"] != mode or metrics["task"] != task
            or metrics["model"] != root.parent.parent.name):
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


def main():
    published = json.loads((HERE / "alignment.json").read_text())
    for model in ("llama4", "minicpm3", "llama_guard4", "paddleocr_vl"):
        results = REPO / model / "results"
        mx, nv = results / "metax-c500", results / "a100"
        for root, device in ((mx, "metax_gpu:0"), (nv, "gpu:0")):
            for mode in ("dynamic", "cinn"):
                for task in ("train", "infer"):
                    verify_run(root, mode, task, device)
        for label, root_a, mode_a, root_b, mode_b in (
            ("metax", mx, "dynamic", mx, "cinn"),
            ("a100", nv, "dynamic", nv, "cinn"),
            ("cross_dyn", mx, "dynamic", nv, "dynamic"),
            ("cross_cinn", mx, "cinn", nv, "cinn"),
        ):
            for task in ("train", "infer"):
                actual = compare(root_a, mode_a, root_b, mode_b, task)
                if published[model][label][task] != actual:
                    raise ValueError(f"{model} {label} {task} differs from alignment.json")
        loss = published[model]["cross_cinn"]["train"]
        if loss["loss_gap"] / abs(loss["b_loss"]) != published[model]["cross_cinn_relative_final_loss_error"]:
            raise ValueError(f"{model} relative loss error differs")
        print(f"{model}: verified both platforms")


if __name__ == "__main__":
    main()

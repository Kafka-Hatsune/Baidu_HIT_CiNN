"""Recompute the MobileNetV4 training controls from archived traces."""
import argparse
import json
from pathlib import Path

import numpy as np


def read_case(directory):
    meta = json.loads((directory / "run.json").read_text())
    rows = [json.loads(line) for line in (directory / "steps.jsonl").read_text().splitlines()]
    if [r["step"] for r in rows] != list(range(meta["steps_requested"])):
        raise ValueError(f"Incomplete trace: {directory}")
    for epoch in sorted({r["epoch"] for r in rows}):
        total = count = 0
        for r in (x for x in rows if x["epoch"] == epoch):
            total += r["raw_loss"] * r["samples"]
            count += r["samples"]
            if not np.isclose(total / count, r["logged_loss"], rtol=0, atol=1e-12):
                raise ValueError(f"Logged loss differs from the weighted mean at {directory}, step {r['step']}")
    return rows


def loss_summary(values):
    a = np.array(values)
    return {"max": float(a.max()), "peak_step": int(a.argmax()),
            "mean_last_50": float(a[-50:].mean()) if len(a) >= 50 else None}


def compare(left, right):
    n = min(len(left), len(right))
    pairs = list(zip(left[:n], right[:n]))
    result = {"steps": n}
    for key in ("image_sha256", "label_sha256"):
        result[f"matching_{key}"] = sum(a[key] == b[key] for a, b in pairs)
    for key in ("raw_loss", "logged_loss"):
        a, b = np.array([[x[key], y[key]] for x, y in pairs]).T
        diff = np.abs(a - b)
        fails = np.flatnonzero(diff > 0.001 + 0.01 * np.abs(a))
        result[key] = {"max_abs_diff": float(diff.max()), "max_diff_step": int(diff.argmax()),
                       "above_tolerance": len(fails), "first_above": int(fails[0]) if len(fails) else None}
    return result


def compare_probes(directory, a, b):
    with np.load(directory / a / "early-probes.npz") as left, np.load(directory / b / "early-probes.npz") as right:
        results = {}
        for key in left.files:
            x, y = left[key].astype("float64"), right[key].astype("float64")
            delta = x - y
            norm = np.linalg.norm(x)
            results[key] = {"max_abs": float(np.abs(delta).max()),
                            "relative_l2": float(np.linalg.norm(delta) / norm) if norm else None}
        return results


def compare_eager_layers(directory):
    def read_events(name):
        return [json.loads(s) for s in (directory / name / "layers.jsonl").read_text().splitlines()]

    a, b = "trace-dynamic", "trace-repeat-dynamic"
    left_events, right_events = read_events(a), read_events(b)
    if len(left_events) != len(right_events):
        raise ValueError("Layer call counts differ")
    events = list(zip(left_events, right_events))
    differing, identical_inputs = [], []
    for i, (x, y) in enumerate(events):
        if (x["name"], x["type"], x["shape"]) != (y["name"], y["type"], y["shape"]):
            raise ValueError("Layer execution order changed")
        if x["sha256"] != y["sha256"]:
            differing.append(i)
            if x["inputs"] == y["inputs"]:
                identical_inputs.append(i)
    result = {"observed_leaf_calls": len(events), "different_outputs": len(differing),
              "different_outputs_with_identical_inputs": len(identical_inputs)}
    if differing:
        i = differing[0]
        x, y = events[i]
        with np.load(directory / a / "layer-samples.npz") as left, np.load(directory / b / "layer-samples.npz") as right:
            delta = np.abs(left[f"layer_{i}"] - right[f"layer_{i}"])
            result["first_observed_difference"] = {
                "zero_based_call": i, "name": x["name"], "type": x["type"], "shape": x["shape"],
                "identical_input_hashes": x["inputs"] == y["inputs"],
                "sample_max_abs_diff": float(delta.max()), "sample_size": delta.size,
            }
    return result


def summarize_replay(directory, captured):
    import hashlib

    result = {}
    for flag in ("default", "off"):
        pair = [json.loads((directory / f"{flag}-{i}.json").read_text())["runs"] for i in (1, 2)]
        result[flag] = {}
        for name in ("key", "value"):
            a, b = [j[name] for j in pair]
            with np.load(captured / f"{name}.npz") as fixture:
                for r in (a, b):
                    if (r["input_sha256"], r["weight_sha256"]) != tuple(
                        hashlib.sha256(fixture[k]).hexdigest() for k in ("x", "w")
                    ):
                        raise ValueError("Projection replay fixture differs")
            hashes = a["output_hashes"] + b["output_hashes"]
            result[flag][name] = {
                "calls": len(hashes), "distinct_outputs_across_processes": len(set(hashes)),
                "max_abs_vs_first_within_process": max(r["max_abs_vs_first"] for r in (a, b)),
                "max_abs_vs_float64": max(r["max_abs_vs_float64"] for r in (a, b)),
            }
    return result


def draw_figure(traces, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    styles = [
        ("metax-c500", "dynamic", "MetaX Dyn", "#0072b2", "-", "o"),
        ("metax-c500", "cinn", "MetaX CINN", "#009e73", "--", "s"),
        ("a100", "dynamic", "A100 Dyn", "#d55e00", "-.", "^"),
        ("a100", "cinn", "A100 CINN", "#875899", ":", "D"),
    ]
    for ax, (group, title) in zip(axes, (("original", "Peak LR 0.13"), ("low", "Peak LR 0.001"))):
        ax.axhline(np.log(102), color="#888888", linewidth=1, linestyle="--")
        for i, (platform, mode, label, color, line, marker) in enumerate(styles):
            rows = traces[platform][f"{group}-{mode}"]
            # The last recorded mean in each epoch includes all 1,020 examples.
            means = {r["epoch"]: r["logged_loss"] for r in rows}
            ax.plot(list(means), list(means.values()), color=color, linestyle=line,
                    label=label, marker=marker, markevery=(i, 4), markersize=4, linewidth=1.7)
        ax.set(xlabel="Epoch", title=title, xlim=(1, 32), xticks=[1, 8, 16, 24, 32])
        ax.grid(axis="y", alpha=0.2)
    for ax in axes:
        ax.set_ylabel("Mean training cross-entropy per epoch")
    axes[0].legend(loc="upper right", frameon=False)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    parser.add_argument("--date", default="2026-12-11")
    parser.add_argument("--figure", type=Path, help="Write the paired learning-rate figure")
    parser.add_argument("--crop-pair", nargs=2, type=Path, metavar=("METAX_NPZ", "A100_NPZ"),
                        help="Compare private outputs from probe_preprocessing.py --crop-output")
    args = parser.parse_args()
    groups = ("original", "low", "frozen", "nodrop")
    result = {"threshold": "abs(right - left) > 0.001 + 0.01 * abs(left)",
              "step_index_base": 0, "platforms": {}, "cross_platform": {}}
    traces, stages, initial_states = {}, {}, set()
    fixture = args.results / "metax-c500" / f"training-alignment-{args.date}" / "projection-inputs"
    for platform in ("metax-c500", "a100"):
        directory = args.results / platform / f"training-alignment-{args.date}"
        stages[platform] = json.loads((directory / "preprocessing.json").read_text())["samples"]
        names = [f"{g}-{m}" for g in groups for m in ("dynamic", "cinn")] + ["repeat-dynamic", "nodrop-repeat-dynamic"]
        if platform == "metax-c500":
            names.append("low-repeat-dynamic")
        rows = {name: read_case(directory / name) for name in names}
        traces[platform] = rows
        runs = {}
        for name, data in rows.items():
            meta = json.loads((directory / name / "run.json").read_text())
            initial_states.add(meta["initial_state_sha256"])
            runs[name] = {k: loss_summary([r[k] for r in data]) for k in ("raw_loss", "logged_loss")}
            runs[name]["steps"] = len(data)
            if name.startswith(("frozen", "nodrop")) and any(r["lr_used"] != 0 for r in data):
                raise ValueError("Frozen control had a nonzero learning rate")
        pairs = [(f"{g}-dynamic", f"{g}-cinn") for g in groups] + [
            ("original-dynamic", "repeat-dynamic"), ("original-dynamic", "low-dynamic"),
            ("original-cinn", "low-cinn"), ("nodrop-dynamic", "nodrop-repeat-dynamic")]
        if platform == "metax-c500":
            pairs.append(("low-dynamic", "low-repeat-dynamic"))
        summary = {"runs": runs, "pairs": {}, "early_probes": {}}
        summary["projection_replay"] = summarize_replay(directory / "projection-replay", fixture)
        for a, b in pairs:
            key = f"{a} vs {b}"
            summary["pairs"][key] = compare(rows[a], rows[b])
            summary["early_probes"][key] = compare_probes(directory, a, b)
        baseline = args.results / platform
        if platform == "metax-c500":
            baseline = baseline / f"retest-{args.date}"
            summary["eager_layer_repeat"] = compare_eager_layers(directory)
            off_names = ["original-dynamic", "original-cinn", "low-dynamic", "low-cinn", "repeat-dynamic"]
            off = {name: read_case(directory / "tf32off" / name) for name in off_names}
            ablation = {"runs": {}, "pairs": {}, "matching_inputs_vs_default": {}}
            for name, data in off.items():
                meta = json.loads((directory / "tf32off" / name / "run.json").read_text())
                if meta["environment"]["MCDNN_TF32_OVERRIDE"] != "0":
                    raise ValueError("Expected MCDNN_TF32_OVERRIDE=0")
                initial_states.add(meta["initial_state_sha256"])
                ablation["runs"][name] = {k: loss_summary([r[k] for r in data]) for k in ("raw_loss", "logged_loss")}
                ablation["matching_inputs_vs_default"][name] = sum(
                    (x["image_sha256"], x["label_sha256"]) == (y["image_sha256"], y["label_sha256"])
                    for x, y in zip(rows[name], data))
            for a, b in (("original-dynamic", "original-cinn"), ("low-dynamic", "low-cinn"),
                         ("original-dynamic", "repeat-dynamic")):
                ablation["pairs"][f"{a} vs {b}"] = compare(off[a], off[b])
            ablation["eager_layer_repeat"] = compare_eager_layers(directory / "tf32off")
            ablation["early_repeat_probes"] = compare_probes(directory / "tf32off", "trace-dynamic", "trace-repeat-dynamic")
            ablation["early_dyn_cinn_probes"] = compare_probes(directory / "tf32off", "original-dynamic", "original-cinn")
            summary["tf32_override_0"] = ablation
        summary["published_logs_vs_instrumented"] = {}
        for mode in ("dynamic", "cinn"):
            with np.load(baseline / f"{mode}-train" / "losses.npz") as archive:
                logged = archive["loss"]
            observed = np.array([r["logged_loss"] for r in rows[f"original-{mode}"]])
            delta = np.abs(logged - observed)
            summary["published_logs_vs_instrumented"][mode] = {
                "matched_at_5_printed_decimals": int(np.count_nonzero(logged == np.round(observed, 5))),
                "above_tolerance": int(np.count_nonzero(delta > 0.001 + 0.01 * np.abs(logged))),
                "max_abs_diff": float(delta.max()),
            }
        result["platforms"][platform] = summary

    if len(initial_states) != 1:
        raise ValueError("The controls did not use identical initial model states")
    result["initial_state_sha256"] = initial_states.pop()
    for name in traces["a100"]:
        result["cross_platform"][name] = compare(traces["metax-c500"][name], traces["a100"][name])
    if len(stages["metax-c500"]) != len(stages["a100"]):
        raise ValueError("Preprocessing sample counts differ")
    pairs = list(zip(stages["metax-c500"], stages["a100"]))
    if not all(a["file"] == b["file"] and a["seed"] == b["seed"] for a, b in pairs):
        raise ValueError("Preprocessing fixture differs")
    result["preprocessing"] = {"samples": len(pairs), "matching_stage_hashes": {
        name: sum(a["stages"][name] == b["stages"][name] for a, b in pairs)
        for name in pairs[0][0]["stages"]}}
    override = json.loads((args.results / "metax-c500" / f"training-alignment-{args.date}"
                           / "preprocessing-pillow12.json").read_text())
    if len(override["samples"]) != len(stages["a100"]):
        raise ValueError("Pillow control sample count differs")
    result["preprocessing"]["metax_with_a100_pillow_all_stages_matched"] = sum(
        x == y for x, y in zip(override["samples"], stages["a100"]))
    if args.crop_pair:
        import hashlib

        with np.load(args.crop_pair[0]) as mx, np.load(args.crop_pair[1]) as nv:
            left, right = mx["pixels"], nv["pixels"]
        for pixels, samples in ((left, stages["metax-c500"]), (right, stages["a100"])):
            if len(pixels) != len(samples) or any(
                hashlib.sha256(img).hexdigest() != sample["stages"]["RandCropImage"]
                for img, sample in zip(pixels, samples)
            ):
                raise ValueError("Crop arrays do not match the archived hashes")
        diff = np.abs(left.astype("int16") - right.astype("int16"))
        result["preprocessing"]["resized_rgb_values"] = {
            "shape": list(left.shape), "elements": diff.size,
            "different": int(np.count_nonzero(diff)), "max_abs": int(diff.max()),
            "mean_abs": float(diff.mean()),
        }
    if args.figure:
        draw_figure(traces, args.figure)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

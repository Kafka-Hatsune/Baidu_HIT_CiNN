#!/usr/bin/env python3
"""Plot raw stepwise tolerance ratios and validation accuracy for replay runs."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    suffix = "alignment-2026-12-09"
    runs = {}
    for platform in ["metax-c500", "a100"]:
        for mode in ["dynamic", "cinn", "cinn-native-bn", "dynamic-repeat", "dynamic-repeat1", "dynamic-repeat2",
                     "dynamic-deterministic1", "dynamic-deterministic2", "cinn-native-bn-deterministic"]:
            root = a.root / platform / suffix / mode
            if (root / "completed.json").exists() and (root / "trace.json").exists():
                done = json.loads((root / "completed.json").read_text())
                if done["status"] == "ok":
                    runs[(platform, mode)] = (json.loads((root / "trace.json").read_text()), done)
    metax_dyn = "dynamic-deterministic1" if ("metax-c500", "dynamic-deterministic1") in runs else "dynamic"
    metax_cinn = "cinn-native-bn-deterministic" if ("metax-c500", "cinn-native-bn-deterministic") in runs else "cinn-native-bn"
    pairs = [
        (("metax-c500", metax_dyn), ("metax-c500", metax_cinn), "MetaX: Dyn vs CINN + native BN"),
        (("a100", "dynamic"), ("a100", "cinn-native-bn"), "A100: Dyn vs CINN + native BN"),
        (("a100", "dynamic"), ("metax-c500", metax_dyn), "A100 vs MetaX: Dyn"),
        (("metax-c500", "dynamic-repeat"), ("metax-c500", "dynamic-repeat2"), "MetaX: repeats without mcDNN flag"),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), gridspec_kw={"height_ratios": [2, 1]}, constrained_layout=True)
    for reference, candidate, label in pairs:
        if reference not in runs or candidate not in runs:
            continue
        x = np.array([v["loss"] for v in runs[reference][0]])
        y = np.array([v["loss"] for v in runs[candidate][0]])
        if len(x) != len(y):
            raise ValueError("Incomplete compared trajectory")
        ratio = np.abs(x - y) / (1e-3 + .01 * np.abs(x))
        axes[0].plot(np.arange(1, len(x) + 1), np.maximum(ratio, 1e-7), label=label, linewidth=.8, alpha=.8)
    axes[0].axhline(1, color="#be123c", linestyle="--", linewidth=1.5, label="Tolerance boundary")
    axes[0].set(yscale="log", ylim=(1e-5, 1e4), xlabel="Training step", ylabel="|loss difference| / (0.001 + 0.01 |reference|)",
                title="PP-OCRv4_server_rec: exact input replay, strict FP32, original Dropout")
    axes[0].grid(alpha=.2)
    axes[0].legend(loc="upper left", fontsize=9, ncol=2)
    labels, accuracy, colors = [], [], []
    for platform, name, color in [("metax-c500", "MetaX", "#2563eb"), ("a100", "A100", "#ea580c")]:
        for mode, short in [(metax_dyn if platform == "metax-c500" else "dynamic", "Dyn"),
                            (metax_cinn if platform == "metax-c500" else "cinn-native-bn", "CINN + native BN")]:
            if (platform, mode) in runs:
                labels.append(name + "\n" + short)
                accuracy.append(100 * runs[(platform, mode)][1]["validation"]["acc"])
                colors.append(color)
    bars = axes[1].bar(labels, accuracy, color=colors, alpha=.8, width=.55)
    axes[1].bar_label(bars, labels=[f"{x:.2f}%" for x in accuracy], padding=4)
    axes[1].set(ylim=(0, 75), ylabel="Validation accuracy (%)", title="2,077 validation images; one warmup epoch, not final convergence")
    axes[1].grid(axis="y", alpha=.2)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()

"""Plot the archived training traces. Pass the results root and the output PNG."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(root, output):
    experiment = Path(__file__).resolve().parent.name
    colors = {"A100 dynamic": "#215a87", "A100 CINN": "#1e8290",
              "C500 dynamic": "#a34e19", "C500 CINN": "#a42c50"}
    loss = {}
    for platform, device in (("a100", "A100"), ("metax-c500", "C500")):
        for mode, label in (("dynamic", "dynamic"), ("cinn", "CINN")):
            trace = json.loads((root / platform / experiment / mode / "trace.json").read_text())
            loss[f"{device} {label}"] = np.array([row["loss"] for row in trace])

    fig, (trend, failures) = plt.subplots(1, 2, figsize=(11, 4.1), constrained_layout=True)
    steps = np.arange(1, 1 + len(loss["A100 CINN"]))
    window = 50
    for label, values in loss.items():
        trend.plot(steps[window-1:], np.convolve(values, np.ones(window) / window, mode="valid"),
                   label=label, color=colors[label], linewidth=1.6)
    trend.set(title="Total loss over one warmup epoch", ylabel="Trailing 50-step mean")
    pairs = [("A100 CINN", "C500 CINN", "#a42c50", "Cross-device CINN"),
             ("A100 dynamic", "C500 dynamic", "#a34e19", "Cross-device dynamic"),
             ("C500 dynamic", "C500 CINN", "#1e8290", "C500 dynamic vs CINN"),
             ("A100 dynamic", "A100 CINN", "#215a87", "A100 dynamic vs CINN")]
    for reference, candidate, color, label in pairs:
        x, y = loss[reference], loss[candidate]
        exceeded = np.abs(y - x) > 0.001 + 0.01 * np.abs(x)
        failures.plot(steps, np.cumsum(exceeded), label=label, color=color, linewidth=1.6)
    failures.set(title="Steps exceeding the raw-loss tolerance", ylabel="Cumulative count")
    for axis in (trend, failures):
        axis.set(xlabel="Training step", xlim=(1, steps[-1]))
        axis.grid(alpha=.18)
        axis.legend(frameon=False, fontsize=9)
        for side in ("right", "top"):
            axis.spines[side].set_visible(False)
    fig.savefig(output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.root, args.output)

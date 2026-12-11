"""Correlate standard MobileNetV4 training logs with external C500 telemetry."""
import argparse
import datetime as dt
import json
import re
from pathlib import Path

import numpy as np

from summarize_mcdnn_tf32 import read_training


UTC = dt.timezone.utc


def distribution(values):
    return {"n": len(values), "min": float(np.min(values)),
            "median": float(np.median(values)), "max": float(np.max(values))} if values else None


def field(text, name, unit):
    match = re.search(r"^\s*" + re.escape(name) + r"\s*:\s*([\d.]+)\s*" + re.escape(unit), text, re.M)
    if not match:
        raise ValueError(f"Missing telemetry field {name}")
    return float(match.group(1))


def telemetry(path):
    records = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["returncode"]:
            raise ValueError("mx-smi failed")
        text = row["mx_smi"]
        records.append({
            "time": dt.datetime.fromisoformat(row["started_utc"]),
            "clock_mhz": field(text, "XCORE", "MHz"),
            "memory_clock_mhz": field(text, "MC", "MHz"),
            "gpu_utilization_pct": field(text, "GPU", "%"),
            "board_power_w": field(text, "Total", "W"),
            "hotspot_c": float(re.search(r"hotspot\(sensor\d+\)\s*:\s*([\d.]+)\s*C", text).group(1)),
            "active_throttle_reasons": re.findall(r"^\s*([\w ]+?)\s*:\s*Active\s*$", text, re.M),
            "gpu_processes": re.findall(r"^\|\s*0\s+(\d+)\s+(\S+)\s+(\d+)\s*\|", text, re.M),
        })
    return records


def summarize_case(root, name, mode):
    directory = root / name
    data = directory if (directory / "train.json").exists() else directory / "work/metax-c500" / (mode + "-train")
    training, loss = read_training(data, mode)
    training["logged_losses_finite"] = True
    training["last_50_logged_loss_mean"] = float(loss[-50:].mean())
    training["max_logged_loss"] = float(loss.max())
    run = json.loads((directory / "run.json").read_text())
    if run["returncode"] or run["mode"] != mode:
        raise ValueError("Training failed")
    start, end = (dt.datetime.fromisoformat(run[key]) for key in ("started_utc", "finished_utc"))
    training["entry_wall_s"] = (end - start).total_seconds()
    text = (data / "train.log").read_text()
    rows = re.findall(r"\[(\d{4}/\d\d/\d\d \d\d:\d\d:\d\d)\][^\n]*?\[Train\]\[Epoch \d+/32\]\[Iter: \d+/16\][^\n]*?reader_cost: ([\d.]+), ips: ([\d.]+) samples/s", text)
    if len(rows) != 512:
        raise ValueError("Missing timestamped training rows")
    rows = rows[5:]
    seconds = {int(dt.datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S").replace(tzinfo=UTC).timestamp()) for row in rows}
    hardware = telemetry(directory / "hardware.jsonl")
    in_training = [row for row in hardware if int(row["time"].timestamp()) in seconds]
    active = [row for row in in_training if row["gpu_utilization_pct"] >= 50]
    summary = {"all_samples": len(hardware), "training_timestamp_seconds": len(seconds),
               "training_second_samples": len(in_training), "active_training_samples": len(active),
               "max_sampling_gap_s": max((b["time"] - a["time"]).total_seconds() for a, b in zip(hardware, hardware[1:])),
               "active_throttle_reasons_all_samples": sorted({reason for row in hardware for reason in row["active_throttle_reasons"]}),
               "max_gpu_processes": max(len(row["gpu_processes"]) for row in hardware)}
    for label, group in (("training_seconds", in_training), ("active_training_seconds", active)):
        summary[label] = {key: distribution([row[key] for row in group]) for key in (
            "clock_mhz", "memory_clock_mhz", "gpu_utilization_pct", "board_power_w", "hotspot_c")}
        summary[label]["samples_below_1000_mhz"] = sum(row["clock_mhz"] < 1000 for row in group)
        summary[label]["max_gpu_processes"] = max((len(row["gpu_processes"]) for row in group), default=0)
        summary[label]["active_throttle_reasons"] = sorted({reason for row in group for reason in row["active_throttle_reasons"]})
    training["reader_cost_s"] = distribution([float(row[1]) for row in rows])
    return {"training": training, "hardware": summary}


def summarize(root):
    result = {name: summarize_case(root, name, mode)
              for name, mode in (("dynamic", "dynamic"), ("cinn-1", "cinn"), ("cinn-2", "cinn"))}
    dyn = result["dynamic"]["training"]["median_fps"]
    losses = {}
    for name, mode in (("dynamic", "dynamic"), ("cinn-1", "cinn"), ("cinn-2", "cinn")):
        case = root / name
        data = case if (case / "train.json").exists() else case / "work/metax-c500" / (mode + "-train")
        with np.load(data / "losses.npz") as history:
            losses[name] = history["loss"]
    for name in ("cinn-1", "cinn-2"):
        result[name]["training"]["speedup_vs_dynamic_pct"] = 100 * (result[name]["training"]["median_fps"] / dyn - 1)
        result[name]["training"]["logged_loss_steps_above_tolerance_vs_dynamic"] = int(np.count_nonzero(
            np.abs(losses[name] - losses["dynamic"]) > 0.001 + 0.01 * np.abs(losses["dynamic"])))
    return {"method": "Drop first 5 log points, median of remaining 507 IPS values. Hardware samples match UTC seconds with those training log lines; active subset requires GPU utilization >= 50%. Sampling is about 1 Hz and cannot exclude briefer frequency changes.",
            "config": json.loads((root / "config.json").read_text()), "cases": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(summarize(parser.parse_args().root), indent=2, allow_nan=False))

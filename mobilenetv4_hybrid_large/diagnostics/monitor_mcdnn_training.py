"""Repeat the standard C500 training entry while recording device clocks."""
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import threading
import time
from pathlib import Path


def timestamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def monitor(stop, path):
    command = ["mx-smi", "--show-clock", "--show-clk-tr", "--show-temperature",
               "--show-board-power", "--show-usage", "--show-process"]
    with path.open("x", buffering=1) as output:
        while not stop.is_set():
            before = timestamp()
            result = subprocess.run(command, capture_output=True, text=True, timeout=15)
            cpu = Path("/proc/stat").read_text().splitlines()[0]
            output.write(json.dumps({"started_utc": before, "finished_utc": timestamp(),
                                     "returncode": result.returncode, "mx_smi": result.stdout,
                                     "stderr": result.stderr, "cpu_stat": cpu,
                                     "loadavg": Path("/proc/loadavg").read_text().strip()}) + "\n")
            stop.wait(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    model = Path(__file__).resolve().parents[1]
    env = dict(os.environ, MCDNN_TF32_OVERRIDE="0", GPU_ID="0", CUDA_VISIBLE_DEVICES="0",
               PADDLE_DEVICE="metax_gpu", CINN_PLATFORM="metax-c500", EPOCHS="32",
               SEED="42", DETERMINISTIC="1", FLAGS_cudnn_deterministic="true")
    for name in ("NVIDIA_TF32_OVERRIDE", "FLAGS_deny_cinn_ops", "FLAGS_cinn_op_blacklist"):
        env.pop(name, None)
    config = {"script_sha256": hashlib.sha256((model / "train.sh").read_bytes()).hexdigest(),
              "config_sha256": hashlib.sha256((model / "train_config.yaml").read_bytes()).hexdigest(),
              "governor": Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip(),
              "environment": {k: v for k, v in env.items()
                              if k.startswith(("FLAGS_", "MCDNN_", "NVIDIA_"))
                              or k in ("CUDA_VISIBLE_DEVICES", "EPOCHS", "SEED", "DETERMINISTIC")}}
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for name, mode in (("dynamic", "dynamic"), ("cinn-1", "cinn"), ("cinn-2", "cinn")):
        target = args.output / name
        target.mkdir()
        stop = threading.Event()
        worker = threading.Thread(target=monitor, args=(stop, target / "hardware.jsonl"))
        worker.start()
        started = timestamp()
        env.update(MODE=mode, RESULTS_DIR=str(target / "work"))
        try:
            with (target / "console.log").open("x") as log:
                process = subprocess.run(["bash", str(model / "train.sh")],
                                         env=env, stdout=log, stderr=subprocess.STDOUT)
        finally:
            stop.set()
            worker.join()
        (target / "run.json").write_text(json.dumps(
            {"mode": mode, "started_utc": started, "finished_utc": timestamp(),
             "returncode": process.returncode}, indent=2) + "\n")
        print(name, process.returncode, timestamp(), flush=True)
        if process.returncode:
            raise SystemExit(process.returncode)


if __name__ == "__main__":
    main()

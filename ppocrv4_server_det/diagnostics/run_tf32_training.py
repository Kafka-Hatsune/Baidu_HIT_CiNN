"""Compare default and disabled mcDNN TF32 through this model's standard training entry."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--setting", choices=("default", "off"), help="Run only this TF32 setting")
    parser.add_argument("--mode", choices=("dynamic", "cinn"), help="Run only this execution mode")
    args = parser.parse_args()
    args.output = args.output.resolve()
    storage = args.output.parent
    while not storage.exists():
        storage = storage.parent
    run_count = (1 if args.setting else 2) * (1 if args.mode else 2)
    required = run_count * 7 * 1024**3
    available = shutil.disk_usage(storage).free
    if available < required:
        raise SystemExit(f"Need at least {required / 1024**3:.0f} GiB free for {run_count} runs; "
                         f"{storage} has {available / 1024**3:.1f} GiB. Select another output volume "
                         "or run individual --setting / --mode cases and archive between runs.")
    args.output.mkdir(parents=True, exist_ok=False)
    model = Path(__file__).resolve().parents[1]
    files = [model / "train.sh", model / "diagnostics/tf32_probe/sitecustomize.py"]
    files += [p for p in (model / "train_config.yaml", model / "patch.sh") if p.exists()]
    (args.output / "source.json").write_text(json.dumps(
        {str(p.relative_to(model)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        indent=2) + "\n")
    for setting in ((args.setting,) if args.setting else ("default", "off")):
        for mode in ((args.mode,) if args.mode else ("dynamic", "cinn")):
            case = args.output / setting / mode
            case.mkdir(parents=True)
            env = dict(os.environ, MODE=mode, GPU_ID="0", CUDA_VISIBLE_DEVICES="0",
                       CINN_PLATFORM="metax-c500", DETERMINISTIC="1",
                       EPOCHS="10", SEED="1024", BATCH="4", PADDLE_DEVICE="metax_gpu:0",
                       TF32_AUDIT_DIR=str(case / "audit"), RESULTS_DIR=str(case / "work"))
            env["PYTHONPATH"] = str(model / "diagnostics/tf32_probe") + os.pathsep + env.get("PYTHONPATH", "")
            env.pop("MCDNN_TF32_OVERRIDE", None)
            env.pop("NVIDIA_TF32_OVERRIDE", None)
            if setting == "off":
                env["MCDNN_TF32_OVERRIDE"] = "0"
            started = datetime.datetime.now(datetime.timezone.utc).isoformat()
            with (case / "console.log").open("x") as log:
                result = subprocess.run(["bash", str(model / "train.sh")], env=env,
                                        stdout=log, stderr=subprocess.STDOUT)
            finished = datetime.datetime.now(datetime.timezone.utc).isoformat()
            (case / "launch.json").write_text(json.dumps(
                {"setting": setting, "mode": mode, "started_utc": started,
                 "finished_utc": finished, "returncode": result.returncode}, indent=2) + "\n")
            print(model.name, setting, mode, result.returncode, finished, flush=True)
            if result.returncode:
                raise SystemExit(result.returncode)
            if not list((case / "audit").glob("updates-*.jsonl")):
                raise RuntimeError("Training entry did not produce an optimizer trace")


if __name__ == "__main__":
    main()


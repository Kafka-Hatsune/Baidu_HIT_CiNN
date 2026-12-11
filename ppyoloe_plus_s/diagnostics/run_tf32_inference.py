"""Repeat PP-YOLOE inference with matched inputs and both mcDNN TF32 settings."""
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
    parser.add_argument("--inputs", type=Path, required=True)
    args = parser.parse_args()
    root, inputs = args.output.resolve(), args.inputs.resolve()
    root.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(inputs, root / "inputs.npz")
    inputs = root / "inputs.npz"
    model = Path(__file__).resolve().parents[1]
    commands = []
    for setting in ("default", "off"):
        for mode in ("dynamic", "cinn"):
            env = dict(os.environ, GPU_ID="0", CUDA_VISIBLE_DEVICES="0", CINN_PLATFORM="metax-c500",
                       RESULTS_DIR=str(root / setting), INPUTS_NPZ=str(inputs), WARMUP="5", ITERS="50")
            env.pop("MCDNN_TF32_OVERRIDE", None)
            if setting == "off":
                env["MCDNN_TF32_OVERRIDE"] = "0"
            script = model / ("run_model.sh" if mode == "dynamic" else "run_model_cinn.sh")
            start = datetime.datetime.now(datetime.timezone.utc).isoformat()
            with (root / f"{setting}-{mode}.log").open("x") as log:
                result = subprocess.run(["bash", str(script)], env=env, stdout=log, stderr=subprocess.STDOUT)
            commands.append({"setting": setting, "mode": mode, "started_utc": start,
                             "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                             "returncode": result.returncode,
                             "input_file_sha256": hashlib.sha256(inputs.read_bytes()).hexdigest(),
                             "MCDNN_TF32_OVERRIDE": env.get("MCDNN_TF32_OVERRIDE"),
                             "entry": str(script), "entry_sha256": hashlib.sha256(script.read_bytes()).hexdigest()})
            (root / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")
            print(setting, mode, result.returncode, flush=True)
            if result.returncode:
                raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()

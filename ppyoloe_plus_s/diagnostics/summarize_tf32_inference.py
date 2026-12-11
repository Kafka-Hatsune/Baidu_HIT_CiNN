"""Compare the PP-YOLOE TF32 controls with each other and archived A100 outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def result_directory(root, setting, mode):
    platform = root / setting / "metax-c500"
    return (platform if platform.exists() else root / setting) / (mode + "-infer")


def summarize(root, a100):
    model = Path(__file__).resolve().parents[1]
    commands = json.loads((root / "commands.json").read_text())
    expected = [(setting, mode) for setting in ("default", "off") for mode in ("dynamic", "cinn")]
    if [(r["setting"], r["mode"]) for r in commands] != expected or any(r["returncode"] for r in commands):
        raise ValueError("Incomplete inference matrix")
    for row in commands:
        if row["MCDNN_TF32_OVERRIDE"] != ("0" if row["setting"] == "off" else None):
            raise ValueError("Unexpected mcDNN setting")
    paths = {setting + "/" + mode: result_directory(root, setting, mode)
             for setting, mode in expected}
    paths.update({"a100/" + mode: a100 / (mode + "-infer") for mode in ("dynamic", "cinn")})
    metadata = {}
    for name, path in paths.items():
        metadata[name] = json.loads((path / "inference.json").read_text())
        with np.load(path / "outputs.npz") as arrays:
            if not all(np.isfinite(arrays[k]).all() for k in arrays.files):
                raise ValueError(f"Nonfinite inference output: {name}")
    inputs = {row["inputs_sha256"] for row in metadata.values()}
    if len(inputs) != 1:
        raise ValueError("MetaX and A100 input tensors differ")
    input_file = root / "inputs.npz"
    file_hash = hashlib.sha256(input_file.read_bytes()).hexdigest()
    if {row["input_file_sha256"] for row in commands} != {file_hash}:
        raise ValueError("Archived input file does not match the launched runs")
    digest = hashlib.sha256()
    with np.load(input_file) as feeds:
        for name in sorted(feeds.files):
            digest.update(name.encode())
            digest.update(np.ascontiguousarray(feeds[name]).tobytes())
    if {digest.hexdigest()} != inputs:
        raise ValueError("Archived input tensors do not match inference metadata")
    pairs = {setting + "_dyn_vs_cinn": (setting + "/dynamic", setting + "/cinn")
             for setting in ("default", "off")}
    for mode in ("dynamic", "cinn"):
        for setting in ("default", "off"):
            pairs["a100_vs_" + setting + "_" + mode] = ("a100/" + mode, setting + "/" + mode)
        pairs["default_vs_off_" + mode] = ("default/" + mode, "off/" + mode)
    comparisons = {}
    target = root / "comparisons"
    target.mkdir(exist_ok=True)
    for name, (left, right) in pairs.items():
        report = target / (name + ".json")
        result = subprocess.run([sys.executable, str(model / "compare.py"),
                                 "--dynamic", str(paths[left]), "--cinn", str(paths[right]),
                                 "--report", str(report)], text=True, capture_output=True)
        (target / (name + ".log")).write_text(result.stdout + result.stderr)
        if result.returncode not in (0, 1) or not report.exists():
            raise RuntimeError(f"Comparison failed: {name}: {result.stderr}")
        comparisons[name] = json.loads(report.read_text())
        if comparisons[name]["ok"] != (result.returncode == 0):
            raise ValueError("Comparison status does not match its return code")
    return {"scope": "The existing PP-YOLOE criterion checks detection counts and sorted top-50 scores; it does not validate one-to-one bounding-box coordinate correspondence. A100 outputs are historical references, not new A100 runs.",
            "inputs_sha256": inputs.pop(), "cases": metadata, "comparisons": comparisons,
            "source_sha256": {name: hashlib.sha256((model / name).read_bytes()).hexdigest()
                              for name in ("compare.py", "infer_impl.py", "model_spec.json", "asset_manifest.json")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--a100", type=Path, default=Path(__file__).resolve().parents[1] / "results/a100")
    args = parser.parse_args()
    print(json.dumps(summarize(args.root, args.a100), indent=2, allow_nan=False))

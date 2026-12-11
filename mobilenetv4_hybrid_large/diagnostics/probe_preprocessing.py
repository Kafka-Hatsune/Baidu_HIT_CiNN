"""Fingerprint the two installations' CPU transforms on the same 64 files."""
import argparse
import hashlib
import json
import platform
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import PIL
import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paddleclas", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--crop-output", type=Path, help="Optional private pixel arrays for a byte-level comparison")
    args = parser.parse_args()
    sys.path.insert(0, str(args.paddleclas.resolve()))
    from ppcls.data.dataloader.common_dataset import create_operators

    cfg = Path(__file__).resolve().parents[1] / "train_config.yaml"
    ops = create_operators(yaml.safe_load(cfg.read_text())["DataLoader"]["Train"]["dataset"]["transform_ops"])
    images = (args.dataset / "train.txt").read_text().splitlines()
    rows, crops = [], []
    crop = next(op for op in ops if type(op).__name__ == "RandCropImage")
    resize = crop._resize_func

    def observe_resize(pixels, size):
        stages["crop_before_resize"] = hashlib.sha256(np.ascontiguousarray(pixels)).hexdigest()
        return resize(pixels, size)

    crop._resize_func = observe_resize
    for i in np.linspace(0, len(images) - 1, 64, dtype=int):
        name = images[i].rsplit(" ", 1)[0]
        value = (args.dataset / name).read_bytes()
        stages = {"jpeg": hashlib.sha256(value).hexdigest()}
        random.seed(42 + int(i))
        np.random.seed(42 + int(i))
        for op in ops:
            value = op(value)
            stages[type(op).__name__] = hashlib.sha256(np.ascontiguousarray(value)).hexdigest()
            if op is crop and args.crop_output:
                crops.append(value.copy())
        rows.append({"file": name, "seed": 42 + int(i), "stages": stages})
    versions = {"python": platform.python_version(), "numpy": np.__version__,
                "pillow": PIL.__version__, "opencv": cv2.__version__}
    args.output.write_text(json.dumps({"versions": versions, "samples": rows}, indent=2) + "\n")
    if args.crop_output:
        np.savez_compressed(args.crop_output, pixels=np.stack(crops))


if __name__ == "__main__":
    main()

"""Pack a balanced, fixed selection from the historical RGB224 ImageNet subset."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="directory containing data.npz and manifest.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent / "data"
    source = np.load(args.source / "data.npz", allow_pickle=False)
    manifest = json.loads((args.source / "manifest.json").read_text())
    classes = np.unique(source["train_y"])
    # Four images per class, interleaved so that consecutive batches mix classes.
    selected = np.array([np.flatnonzero(source["train_y"] == label)[:4] for label in classes]).T.ravel()
    arrays = {"train_x": source["train_x"][selected], "train_y": source["train_y"][selected],
              "val_x": source["val_x"][:4], "val_y": source["val_y"][:4]}
    root.mkdir(exist_ok=True)
    np.savez_compressed(root / "data.npz", **arrays)
    info = {"source": manifest["source"], "source_sha256": hashlib.sha256((args.source / "data.npz").read_bytes()).hexdigest(),
            "selection": "first four training images per available class, interleaved; first four validation images",
            "train": [manifest["train"][i] for i in selected], "val": manifest["val"][:4],
            "preprocessing": "inherited RGB224 resize/center crop; runtime /255 then ImageNet mean/std",
            "data_sha256": hashlib.sha256((root / "data.npz").read_bytes()).hexdigest()}
    (root / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    print({key: value.shape for key, value in arrays.items()})


if __name__ == "__main__":
    main()

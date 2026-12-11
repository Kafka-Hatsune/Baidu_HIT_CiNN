"""Repeat the first differing 1x1 Conv2D on captured inputs and weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import paddle


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--device", choices=("metax_gpu", "gpu"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paddle.set_device(args.device)
    runs = {}
    for name in ("key", "value"):
        with np.load(args.inputs / f"{name}.npz") as data:
            x, w = data["x"], data["w"]
        layer = paddle.nn.Conv2D(x.shape[1], w.shape[0], 1, bias_attr=False)
        layer.weight.set_value(w)
        layer.train()
        image = paddle.to_tensor(x)
        reference = np.einsum("bihw,oi->bohw", x.astype("float64"), w[:, :, 0, 0].astype("float64"), optimize=True)
        hashes = []
        max_repeat, max_oracle = 0.0, 0.0
        changed = 0
        for i in range(32):
            out = layer(image).numpy()
            if i == 0:
                first = out.copy()
            hashes.append(sha(out))
            changed = max(changed, int(np.count_nonzero(out != first)))
            max_repeat = max(max_repeat, float(np.abs(out - first).max()))
            max_oracle = max(max_oracle, float(np.abs(reference - out).max()))
        runs[name] = {"input_shape": list(x.shape), "weight_shape": list(w.shape),
                      "input_sha256": sha(x), "weight_sha256": sha(w), "output_elements": first.size,
                      "distinct_output_hashes": len(set(hashes)), "output_hashes": hashes,
                      "max_elements_changed_vs_first": changed, "max_abs_vs_first": max_repeat,
                      "max_abs_vs_float64": max_oracle}
    result = {"device": str(paddle.get_device()), "paddle": paddle.__version__, "runs": runs,
              "environment": {k: os.environ.get(k) for k in (
                  "CUDA_VISIBLE_DEVICES", "FLAGS_cudnn_deterministic", "MCDNN_TF32_OVERRIDE", "NVIDIA_TF32_OVERRIDE")}}
    with args.output.open("x") as f:
        f.write(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

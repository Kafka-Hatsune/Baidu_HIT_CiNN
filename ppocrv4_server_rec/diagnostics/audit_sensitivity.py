"""Measure sensitivity to one representable FP32 step in the same eager program."""
import argparse
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import audit_fixed_step as fixed
from compare_fixed_step import compare


def probe(model, batch, execute):
    model.train()
    initial = {k: v.numpy().copy() for k, v in model.state_dict().items()}
    image = batch["image"] if isinstance(batch, dict) else batch[0]
    base = image.numpy().copy()
    if base.dtype != np.float32 or not np.isfinite(base).all():
        raise ValueError("Expected a finite FP32 image")
    report = {"input_sha256": fixed.fingerprint(dict(fixed.flatten(batch))),
              "initial_state_sha256": fixed.fingerprint(initial), "trials": {}}
    previous = json.loads((args.reference / "result.json").read_text())
    for key in ("input_sha256", "initial_state_sha256"):
        if previous[key] != report[key]:
            raise ValueError("Prior capture differs")
    gates, mutations = {}, {}
    pin = False

    def watch(name):
        def hook(layer, inputs, result):
            active = (result > 0) & (result < 6)
            if name not in gates:
                gates[name] = active.detach()
            else:
                mutations[name] = int(paddle.sum((gates[name] != active).astype("int64")).item())
            if pin:
                # Keep actual forward intact, replace only its local Jacobian.
                x = inputs[0]
                return result.detach() + (x - x.detach()) * gates[name].astype(x.dtype)
        return hook

    for name, layer in model.named_sublayers():
        if isinstance(layer, paddle.nn.ReLU6):
            layer.register_forward_post_hook(watch(name))
    changed = np.nextafter(base, np.float32(np.inf))
    tests = [("baseline", base, False), ("repeat", base, False), ("plus_one_ulp", changed, False)]
    results = {}
    for name, values, pin in tests:
        image.set_value(values)
        if fixed.digest(image.numpy()) != fixed.digest(values):
            raise ValueError("Input replacement failed")
        model.clear_gradients(set_to_zero=False)
        for key, tensor in model.state_dict().items():
            tensor.set_value(initial[key])
        random.seed(args.seed)
        np.random.seed(args.seed)
        paddle.seed(args.seed)
        prediction, losses = execute()
        losses["loss"].backward()
        arrays = {"out" + k: v.copy() for k, v in fixed.flatten(prediction)}
        arrays.update({"grad/" + k: v.grad.numpy().copy()
                       for k, v in model.named_parameters() if v.grad is not None})
        if not all(np.isfinite(a).all() for a in arrays.values()):
            raise ValueError("Nonfinite result")
        results[name] = arrays
        row = {"loss": float(losses["loss"]), "image_sha256": fixed.digest(values),
               "input_change": fixed.difference(base, values),
               "relu6_mask_flips": dict(mutations),
               "relu6_mask_size": sum(int(np.prod(x.shape)) for x in gates.values()),
               "result_sha256": fixed.fingerprint(arrays)}
        if name == "baseline" and gates:
            tests += [("baseline_pinned", base, True), ("plus_one_ulp_pinned", changed, True)]
        if name != "baseline":
            metrics = compare(results["baseline"], arrays)
            for k in ("out", "grad"):
                metrics[k].pop("tensors")
            row["vs_baseline"] = metrics
        if pin:
            key = name.removesuffix("_pinned")
            row["same_forward_as_unpinned"] = all(fixed.digest(a) == fixed.digest(results[key][k])
                                                   for k, a in arrays.items() if k.startswith("out/"))
            if not row["same_forward_as_unpinned"]:
                raise ValueError("Pinned forward differs")
        report["trials"][name] = row
        print("ULP", name, row["loss"], sum(mutations.values()),
              row.get("vs_baseline", {}).get("grad", {}).get("relative_l2"), flush=True)
    (args.output / "sensitivity.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=root / "results/metax-c500/retest-2026-12-11/replay/dynamic/config.yaml")
    parser.add_argument("--upstream", type=Path, default=Path("/data/PaddleX-release-3.7/paddlex/repo_manager/repos/PaddleOCR"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-index", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1024)
    previous = Path("/data/Baidu_HIT_CiNN/ppocrv4_server_rec/results")
    parser.add_argument("--fixture", type=Path, default=previous / "alignment-diagnostic-2026-12-09/fixture")
    parser.add_argument("--batches", type=Path, default=previous / "alignment-2026-12-09/batches")
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    args.reference = args.reference.resolve()
    args.mode = "dynamic"
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.update(MCDNN_TF32_OVERRIDE="0", NVIDIA_TF32_OVERRIDE="0",
                      FLAGS_cudnn_allow_tf32="false", FLAGS_cublas_allow_tf32="false",
                      FLAGS_cudnn_deterministic="true", FLAGS_embedding_deterministic="1",
                      CINN_TRAIN_SEED=str(args.seed), FLAGS_cinn_enable_grid_reduce="1",
                      FLAGS_use_cinn="0", FLAGS_prim_all="false",
                      PADDLE_PDX_DISABLE_DEV_MODEL_WL="true")
    import paddle
    paddle.set_device("metax_gpu:0")
    args.config = args.config.resolve()
    args.upstream = args.upstream.resolve()
    sys.path.insert(0, str(args.upstream))
    os.chdir(args.upstream)
    fixed.args, fixed.paddle = args, paddle
    fixed.audit = probe
    fixed.run()

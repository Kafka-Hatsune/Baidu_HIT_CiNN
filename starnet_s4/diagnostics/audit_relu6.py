"""Keep CINN forward, substitute a fixed eager ReLU6 Jacobian for diagnosis only."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

import audit_fixed_step as fixed
from compare_fixed_step import compare


def probe(model, batch, execute):
    from ppcls.arch import apply_to_static

    model.train()
    state = {k: v.numpy().copy() for k, v in model.state_dict().items()}
    report = {"input_sha256": fixed.fingerprint(dict(fixed.flatten(batch))),
              "initial_state_sha256": fixed.fingerprint(state), "gates": {}, "reference": {}}
    refs = {}
    for mode in ["dynamic", "cinn", "grid-off"]:
        root = args.reference / mode
        prev = json.loads((root / "result.json").read_text())
        for key in ("input_sha256", "initial_state_sha256"):
            if prev[key] != report[key]:
                raise ValueError("Initial data differ")
        with np.load(root / "first.npz") as data:
            refs[mode] = {k: data[k] for k in data.files}
        if fixed.fingerprint(refs[mode]) != prev["trials"][0]["result_sha256"]:
            raise ValueError(f"Corrupt reference {mode}")

    gates = {}

    def capture(name):
        def observe(layer, inputs, result):
            if name in gates:
                raise ValueError("Layer called twice")
            gates[name] = ((result > 0) & (result < 6)).astype("float32").detach()
            report["gates"][name] = {"elements": int(np.prod(result.shape)),
                                     "sha256": fixed.digest(gates[name].numpy())}
        return observe

    handles = [layer.register_forward_post_hook(capture(name)) for name, layer in model.named_sublayers()
               if isinstance(layer, paddle.nn.ReLU6)]
    paddle.seed(args.seed)
    prediction, _ = execute()
    if not gates or not np.array_equal(prediction["logits"].numpy(), refs["dynamic"]["out/logits"]):
        raise ValueError("Unverified gate donor")
    for handle in handles:
        handle.remove()
    for key, tensor in model.state_dict().items():
        tensor.set_value(state[key])
    for name, mask in gates.items():
        parent, key = name.rsplit(".", 1)
        layer = dict(model.named_sublayers())[parent]
        setattr(layer, key, FrozenJacobian(mask))
    print("GATE_COUNT", len(gates), flush=True)
    apply_to_static({"Global": {"use_cinn": True, "image_shape": list(batch[0].shape[1:])}},
                    model, is_rec=False)
    paddle.seed(args.seed)
    predictions, losses = execute()
    losses["loss"].backward()
    arrays = {"out/logits": predictions["logits"].numpy().copy()}
    arrays.update({"grad/" + k: v.grad.numpy().copy()
                   for k, v in model.named_parameters() if v.grad is not None})
    report["loss"] = float(losses["loss"])
    report["result_sha256"] = fixed.fingerprint(arrays)
    report["grid_reduce"] = os.environ["FLAGS_cinn_enable_grid_reduce"]
    for mode, ref in refs.items():
        result = compare(ref, arrays)
        report["reference"][mode] = result
        print("GATE_TEST", mode, result["out"]["max_abs"], result["grad"]["relative_l2"], flush=True)
    (args.output / "pinned.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "train_config.yaml")
    parser.add_argument("--upstream", type=Path, default=Path("/data/PaddleX-release-3.7/paddlex/repo_manager/repos/PaddleClas"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.mode, args.batch_index = "dynamic", 0
    for name in ("reference", "upstream", "config", "output"):
        setattr(args, name, getattr(args, name).resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.update(MCDNN_TF32_OVERRIDE="0", NVIDIA_TF32_OVERRIDE="0",
                      FLAGS_cudnn_allow_tf32="false", FLAGS_cublas_allow_tf32="false",
                      FLAGS_cudnn_deterministic="true", FLAGS_embedding_deterministic="1",
                      CINN_TRAIN_SEED=str(args.seed), FLAGS_cinn_enable_grid_reduce="1",
                      FLAGS_use_cinn="1", FLAGS_prim_all="true",
                      PADDLE_PDX_DISABLE_DEV_MODEL_WL="true")
    import paddle

    class FrozenJacobian(paddle.nn.Layer):
        def __init__(self, mask):
            super().__init__()
            self.register_buffer("mask", mask, persistable=False)

        def forward(self, x):
            forward = paddle.nn.functional.relu6(x)
            return forward.detach() + (x - x.detach()) * self.mask

    paddle.set_device("metax_gpu:0")
    sys.path.insert(0, str(args.upstream))
    os.chdir(args.upstream)
    fixed.args, fixed.paddle = args, paddle
    fixed.audit = probe
    fixed.run()

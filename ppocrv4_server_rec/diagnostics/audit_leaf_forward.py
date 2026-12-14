"""Trace leaf calls in four fixed-state eager forward/backwards with mcDNN determinism."""
import argparse
import json
import os
from pathlib import Path
import sys

import audit_fixed_step as fixed


def probe(model, batch, execute):
    trials = []
    log = args.output / "leaves.json"

    def record(name):
        def observe(layer, inputs, outputs):
            row = {"name": name, "class": type(layer).__name__}
            for which, value in (("inputs", inputs), ("outputs", outputs)):
                row[which] = fixed.tensor_info(dict(fixed.flatten(value)))
            trials[-1].append(row)
        return observe

    for name, layer in model.named_sublayers():
        if not list(layer.children()):
            layer.register_forward_post_hook(record(name))

    def traced():
        trials.append([])
        result = execute()
        if [x["name"] for x in trials[-1]] != [x["name"] for x in trials[0]]:
            raise ValueError("Call sequence changed")
        return result

    original(model, batch, traced)
    initial = json.loads((args.reference / "result.json").read_text())
    current = json.loads((args.output / "result.json").read_text())
    for key in ("initial_state_sha256", "input_sha256"):
        if initial[key] != current[key]:
            raise ValueError("Control data differ")
    changes = []
    for idx, calls in enumerate(zip(*trials)):
        if any(call["outputs"] != calls[0]["outputs"] for call in calls):
            changes.append({"index": idx, "name": calls[0]["name"], "class": calls[0]["class"],
                            "same_inputs": all(t["inputs"] == calls[0]["inputs"] for t in calls),
                            "unique": len({json.dumps(t["outputs"], sort_keys=True) for t in calls})})
    report = {"calls_per_trial": len(trials[0]), "changes": changes, "trials": trials}
    log.write_text(json.dumps(report, indent=2) + "\n")
    print("LEAF_TRACE", len(trials[0]), len(changes), changes[:1], flush=True)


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
    args.mode, args.repeats = "dynamic", 4
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.update(MCDNN_USE_DETERMINISTIC_ALGO="1", MCDNN_TF32_OVERRIDE="0", NVIDIA_TF32_OVERRIDE="0",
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
    original = fixed.audit
    fixed.audit = probe
    fixed.run()

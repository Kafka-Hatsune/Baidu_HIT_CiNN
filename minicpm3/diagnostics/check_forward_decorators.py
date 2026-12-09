"""Isolate MiniCPM3 forward decorators in CPU dy2static (no CINN backend).

Usage: python check_forward_decorators.py --source /path/to/PaddleFormers --output /new/result
The source tree is copied; its files are never modified. All five variants use
the same RoPE astype adaptation, configuration, seed, and input.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import traceback

VARIANTS = {
    "all_kept": {"model_start", "lm_start", "lm_return"},
    "model_start_only": {"model_start"},
    "lm_start_only": {"lm_start"},
    "lm_return_only": {"lm_return"},
    "all_removed": set(),
}
MODEL_FILE = Path("paddleformers/transformers/minicpm3/modeling.py")


def child(source, output, variant):
    sys.path.insert(0, str(source))
    import types
    import numpy as np
    import paddle

    paddle.set_device("cpu")
    from paddleformers.transformers import MiniCPM3ForCausalLM
    from tests.transformers.minicpm3.test_modeling import tiny_minicpm3_config

    @paddle.jit.not_to_static
    def config_get(self, key, default=None):
        return getattr(self, key, default)

    class TextForward(paddle.nn.Layer):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, ids):
            return self.model(input_ids=ids, use_cache=False, return_dict=False)[0]

    paddle.seed(20260922)
    config = tiny_minicpm3_config(vocab_size=2048, use_cache=False)
    config._attn_implementation = "eager"
    config.get = types.MethodType(config_get, config)
    net = TextForward(MiniCPM3ForCausalLM(config))
    net.eval()
    ids = paddle.to_tensor(np.arange(3, 67, dtype="int64").reshape(1, 64))
    result = {
        "variant": variant,
        "kept_decorators": sorted(VARIANTS[variant]),
        "paddle": paddle.__version__,
        "paddle_commit": paddle.version.commit,
        "device": paddle.device.get_device(),
        "backend": "default static executor; CINN not enabled",
        "source_model_sha256": hashlib.sha256((source / MODEL_FILE).read_bytes()).hexdigest(),
        "shape": [1, 64],
        "seed": 20260922,
    }
    with paddle.no_grad():
        eager = net(ids).numpy()
        np.save(output / "eager.npy", eager)
        result["eager_sha256"] = hashlib.sha256(eager.tobytes()).hexdigest()
        result["eager_ok"] = True
        try:
            static_net = paddle.jit.to_static(
                net, input_spec=[paddle.static.InputSpec([1, 64], "int64")], full_graph=True
            )
            actual = static_net(ids).numpy()
            np.save(output / "static.npy", actual)
            result["static_ok"] = True
            result["max_abs_diff"] = float(np.max(np.abs(eager - actual)))
            result["allclose_atol_1e-6_rtol_1e-5"] = bool(np.allclose(eager, actual, atol=1e-6, rtol=1e-5))
        except Exception as exc:
            result["static_ok"] = False
            result["exception_type"] = type(exc).__name__
            result["exception"] = str(exc)
            traceback.print_exc()
    cache = Path.home() / ".cache/paddle/to_static_tmp" / str(os.getpid())
    generated = output / "transformed"
    for file in sorted(cache.glob("MiniCPM*forward*.py")):
        generated.mkdir(exist_ok=True)
        shutil.copy2(file, generated / file.name)
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print("AUDIT_RESULT", json.dumps(result), flush=True)


def patched_source(original, kept):
    text = original
    for name in ("q", "k"):
        old = f"{name}.to(dtype=paddle.float32, device={name}.device)"
        assert text.count(old) == 1, old
        text = text.replace(old, f"{name}.astype(paddle.float32)")
    current_class = ""
    found = set()
    lines = []
    for line in text.splitlines(keepends=True):
        if line.startswith("class "):
            current_class = line.split("(")[0].split()[1]
        key = None
        if line.strip().startswith("@add_start_docstrings_to_model_forward("):
            key = {"MiniCPM3Model": "model_start", "MiniCPM3ForCausalLM": "lm_start"}.get(current_class)
        elif line.strip().startswith("@replace_return_docstrings(") and current_class == "MiniCPM3ForCausalLM":
            key = "lm_return"
        if key:
            found.add(key)
        if key is None or key in kept:
            lines.append(line)
    assert found == VARIANTS["all_kept"], found
    return "".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--child", choices=tuple(VARIANTS))
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if args.child:
        child(source, output, args.child)
        return
    output.mkdir(parents=True, exist_ok=False)
    original = (source / MODEL_FILE).read_text()
    summary = {"input_model_sha256": hashlib.sha256(original.encode()).hexdigest(), "runs": {}}
    with tempfile.TemporaryDirectory(prefix="minicpm-decorators-") as temp:
        copied = Path(temp)
        for directory in ("paddleformers", "tests"):
            shutil.copytree(source / directory, copied / directory, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for variant, kept in VARIANTS.items():
            folder = output / variant
            folder.mkdir()
            (copied / MODEL_FILE).write_text(patched_source(original, kept))
            command = [sys.executable, "-B", str(Path(__file__).resolve()), "--source", str(copied), "--output", str(folder), "--child", variant]
            env = dict(os.environ, PYTHONPATH=str(copied), OMP_NUM_THREADS="1", PYTHONUNBUFFERED="1")
            print("START", variant, flush=True)
            with (folder / "run.log").open("w") as log:
                completed = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=180)
            result_file = folder / "result.json"
            result = json.loads(result_file.read_text()) if result_file.exists() else {"harness_error": True}
            result["exit_code"] = completed.returncode
            summary["runs"][variant] = result
            print("FINISH", variant, "eager", result.get("eager_ok"), "static", result.get("static_ok"), flush=True)
    runs = list(summary["runs"].values())
    summary["all_eager_identical"] = len({x.get("eager_sha256") for x in runs}) == 1 and all(x.get("eager_ok") for x in runs)
    summary["expected_decorator_failure_pattern"] = all(
        result.get("eager_ok") and result.get("static_ok") == (variant == "all_removed")
        for variant, result in summary["runs"].items()
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "runs"}), flush=True)
    if any(x["exit_code"] != 0 for x in runs):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

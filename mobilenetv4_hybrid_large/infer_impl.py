"""Run a PaddleX official inference model in eager (dynamic) or CINN mode.

The weights come from the PaddleX official inference artifact
(inference.json + inference.pdiparams), loaded with paddle.jit.load as a
TranslatedLayer. The dynamic baseline is TRUE eager execution (layer(inputs)
under no_grad, like the PaddleScience cases); the cinn mode wraps the same
layer in to_static(full_graph=True, backend="CINN") so the speedup is
measured against eager, not against an IR-optimized static graph.

The entry is device agnostic: CUDA builds use gpu:0, Metax builds use the
first registered custom device (metax_gpu:0), and PADDLE_DEVICE overrides
the choice. Inputs are seeded and also dumped to inputs.npz so the other
platform can replay the exact same tensors (--inputs).
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

root = Path(__file__).parent

# The metax CINN compiler races on first-visit symbol registration when
# multiple subgraph groups compile in parallel (SIGSEGV inside
# RegisterCustomDeviceModuleSymbol); single-threaded group compile avoids it.
os.environ.setdefault("FLAGS_cinn_compile_thread_num", "1")

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["dynamic", "cinn"], required=True)
p.add_argument("--weights", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--warmup", type=int, default=5)
p.add_argument("--iters", default=50, type=int)
p.add_argument(
    "--device",
    default=os.environ.get("PADDLE_DEVICE", "auto"),
    help="auto|gpu:0|metax_gpu:0|cpu; auto prefers CUDA, then custom device",
)
p.add_argument(
    "--inputs",
    type=Path,
    help="reuse inputs.npz produced by another platform/run",
)
args = p.parse_args()
args.output.mkdir(parents=True, exist_ok=False)

spec = json.loads((root / "model_spec.json").read_text())
os.environ.setdefault("FLAGS_enable_pir_api", "1")
os.environ.setdefault("FLAGS_cudnn_deterministic", "true")
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"

import paddle


def resolve_device(requested):
    if requested != "auto":
        return requested
    if paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0:
        return "gpu:0"
    custom = paddle.device.get_all_custom_device_type() or []
    if custom:
        return f"{custom[0]}:0"
    return "cpu"


device = resolve_device(args.device)
paddle.set_device(device)

layer = paddle.jit.load(str(args.weights / "inference"))
layer.eval()


class Net(paddle.nn.Layer):
    """Wrapper giving to_static a plain forward over the TranslatedLayer.

    Defined at module level (not inline) so dy2static can inspect its source.
    Accepts a single dict so dy2static sees exactly one positional argument
    regardless of how many feed tensors the model has (mirrors PaddleScience).
    """

    def __init__(self, inner, names):
        super().__init__()
        self.inner = inner
        self._names = names  # ordered list of feed keys

    def forward(self, data):
        return self.inner(*[data[n] for n in self._names])


# --- feeds: seeded, or replayed from another run
if args.inputs:
    with np.load(args.inputs) as stored:
        feeds = {name: stored[name] for name in stored.files}
else:
    rng = np.random.default_rng(spec.get("seed", 20261119))
    feeds = {}
    for name, feed in spec["feeds"].items():
        dtype = feed.get("dtype", "float32")
        if "asset" in feed:
            with np.load(root / feed["asset"]) as stored:
                arr = stored[feed.get("key", "image")]
            if list(arr.shape) != feed["shape"]:
                raise SystemExit(
                    f"asset {feed['asset']} shape {list(arr.shape)} != "
                    f"model_spec shape {feed['shape']}"
                )
            feeds[name] = (arr.astype(dtype) * feed.get("scale", 1.0)).astype(dtype)
        elif "constant" in feed:
            feeds[name] = np.asarray(feed["constant"], dtype=dtype)
        else:
            feeds[name] = rng.random(feed["shape"], dtype=np.float64).astype(dtype)
np.savez(args.output / "inputs.npz", **feeds)

np.random.seed(spec.get("seed", 20261119))

ordered_names = list(spec["feeds"].keys())
inputs_dict = {name: paddle.to_tensor(feeds[name]) for name in ordered_names}

if args.mode == "cinn":
    if not paddle.is_compiled_with_cinn():
        raise SystemExit("paddle is not compiled with CINN; rebuild with WITH_CINN=ON")
    # Mirror PaddleScience infer_impl: pass all inputs as a single dict arg so
    # dy2static sees exactly 1 positional param regardless of feed count.
    net = paddle.jit.to_static(
        Net(layer, ordered_names),
        input_spec=[
            {
                name: paddle.static.InputSpec(shape=t.shape, dtype=t.dtype)
                for name, t in inputs_dict.items()
            }
        ],
        full_graph=True,
        backend="CINN",
    )
    run = lambda: net(inputs_dict)
else:
    run = lambda: layer(*[inputs_dict[n] for n in ordered_names])

with paddle.no_grad():
    paddle.device.synchronize()
    start = time.perf_counter()
    out = run()
    paddle.device.synchronize()
    first_call_ms = (time.perf_counter() - start) * 1000

    for _ in range(args.warmup):
        run()
    paddle.device.synchronize()

    start = time.perf_counter()
    for _ in range(args.iters):
        run()
    paddle.device.synchronize()
    steady_ms = (time.perf_counter() - start) * 1000 / args.iters

flat = {}


def flatten(obj, prefix=""):
    if paddle.is_tensor(obj):
        flat[prefix or "out"] = obj.numpy()
    elif isinstance(obj, dict):
        for key, value in obj.items():
            flatten(value, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(obj, (list, tuple)):
        for index, value in enumerate(obj):
            flatten(value, f"{prefix}[{index}]")


flatten(out)
flat = {f"fetch_name_{i}": v for i, v in enumerate(flat.values())}
np.savez(args.output / "outputs.npz", **flat)

digest = hashlib.sha256()
for name in sorted(feeds):
    digest.update(name.encode())
    digest.update(np.ascontiguousarray(feeds[name]).tobytes())

import paddlex

report = dict(
    model=spec["model_name"],
    mode=args.mode,
    baseline="eager (TranslatedLayer called directly under no_grad)",
    weights=str(args.weights),
    device=device,
    paddle_version=paddle.__version__,
    paddle_compiled_with_cinn=paddle.is_compiled_with_cinn(),
    paddlex_version=paddlex.__version__,
    seed=spec.get("seed", 20261119),
    inputs_sha256=digest.hexdigest(),
    feeds={k: list(v.shape) for k, v in feeds.items()},
    outputs={k: list(v.shape) for k, v in flat.items()},
    warmup=args.warmup,
    iters=args.iters,
    first_call_ms=first_call_ms,
    steady_batch_ms=steady_ms,
    batch_per_second=1000.0 / steady_ms,
)
(args.output / "inference.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report))

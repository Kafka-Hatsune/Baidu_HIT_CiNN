"""Test the gradient of the actual PAN neck's 2x nearest-neighbour branches."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

import audit_fixed_step as fixed


def derivatives(dx, dy):
    """Accumulate each group of four dY in CPU double, chunked by batch."""
    err2 = ref2 = peak = 0.
    outside = 0
    unit = 2.0**-24
    for i in range(len(dx)):
        groups = dy[i].reshape(dx.shape[1], dx.shape[2], 2, dx.shape[3], 2).astype("float64")
        ref = groups.sum(axis=(2, 4))
        err = np.abs(ref - dx[i])
        # Conservative bound for adding four normal FP32 terms in arbitrary order.
        bound = (3 * unit / (1 - 3 * unit)) * np.abs(groups).sum(axis=(2, 4)) + 4 * np.finfo("float32").tiny
        outside += int((err > bound).sum())
        peak = max(peak, float(err.max()))
        err2 += float((err * err).sum())
        ref2 += float((ref * ref).sum())
    return {"relative_l2": (err2 / max(1e-60, ref2))**.5, "max_abs": peak, "outside_bound": outside}


def check_pools(model, records):
    from ppdet.modeling.necks import custom_pan

    def wrap(pool, size):
        def pool_call(x):
            branch = x.clone()
            y = pool(branch)
            a = x.numpy()
            n, c, h, w = a.shape
            pad = size // 2
            # At stride one each output window overlaps many other windows.
            padded = np.pad(a, ((0, 0), (0, 0), (pad, pad), (pad, pad)), constant_values=-np.inf)
            windows = np.lib.stride_tricks.sliding_window_view(padded, (size, size), axis=(-2, -1))
            windows = windows.reshape(n, c, h, w, -1)
            maxima = windows.max(axis=-1)
            if not np.array_equal(maxima, y.numpy()):
                raise ValueError("SPP forward mismatch")
            ties = int(((windows == maxima[..., None]).sum(axis=-1) > 1).sum())
            row = {"size": size, "shape": list(a.shape), "x": fixed.digest(a),
                   "output": fixed.digest(maxima), "ties": ties}
            records.append(row)
            k = windows.argmax(axis=-1)
            flat_index = np.arange(a.size).reshape(a.shape) + (k // size - pad) * w + (k % size - pad)
            upstream = []

            def save(dy):
                upstream.append(dy.numpy())

            def replace(dx):
                dy = upstream.pop()
                flat = flat_index.ravel()
                ref = np.bincount(flat, weights=dy.ravel(), minlength=a.size).reshape(a.shape)
                total = np.bincount(flat, weights=np.abs(dy.ravel()), minlength=a.size).reshape(a.shape)
                steps = np.maximum(0, np.bincount(flat, minlength=a.size).reshape(a.shape) - 1)
                g = steps * (2.0 ** -24)
                bound = g / (1 - g) * total + (steps + 1) * np.finfo("float32").tiny
                native = dx.numpy()
                ordered = ref.astype(np.float32)
                row.update(dy=fixed.digest(dy), native_dx=fixed.digest(native),
                           ordered_dx=fixed.digest(ordered), native_vs_fp64=fixed.difference(ref, native),
                           outside_bound=int((np.abs(ref - native) > bound).sum()))
                (args.output / "spp.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
                print("SPP", row, flush=True)
                return paddle.to_tensor(ordered)

            y.register_hook(save)
            branch.register_hook(replace)
            return y
        return pool_call

    for _, layer in model.named_sublayers():
        if isinstance(layer, custom_pan.SPP):
            if len(layer.pool) != 3:
                raise ValueError("Expected 3 SPP pooling layers")
            for i, size in enumerate([5, 9, 13]):
                layer.pool[i] = wrap(layer.pool[i], size)


def probe(model, batch, execute):
    from ppdet.modeling.necks import custom_pan
    raw = custom_pan.F
    records = []

    class CheckedBranch:
        def __getattr__(self, key):
            return getattr(raw, key)

        def interpolate(self, x, **kwargs):
            if kwargs.get("mode", "nearest") != "nearest" or kwargs.get("data_format") != "NCHW":
                raise ValueError("Unexpected PAN interpolation")
            feature = x.clone()
            y = raw.interpolate(feature, **kwargs)
            if list(y.shape) != list(x.shape[:2]) + [2 * x.shape[2], 2 * x.shape[3]]:
                raise ValueError("Expected 2x NCHW nearest neighbour")
            row = {"input_shape": list(x.shape), "x": fixed.digest(x.numpy()),
                   "output_shape": list(y.shape), "output": fixed.digest(y.numpy())}
            records.append(row)
            upstream = []

            def save(dy):
                upstream.append(dy.detach())

            def replace(dx):
                dy = upstream.pop()
                with paddle.no_grad():
                    a = dy[:, :, ::2, ::2] + dy[:, :, ::2, 1::2]
                    b = dy[:, :, 1::2, ::2] + dy[:, :, 1::2, 1::2]
                    ordered = a + b
                dx_np = dx.numpy()
                dy_np = dy.numpy()
                ordered_np = ordered.numpy()
                if not all(np.isfinite(t).all() for t in (dx_np, dy_np, ordered_np)):
                    raise ValueError("Nonfinite gradient")
                row.update(dy=fixed.digest(dy_np), native_dx=fixed.digest(dx_np),
                           ordered_dx=fixed.digest(ordered_np), native_vs_fp64=derivatives(dx_np, dy_np),
                           ordered_vs_fp64=derivatives(ordered_np, dy_np))
                (args.output / "branch.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
                print("BRANCH", row, flush=True)
                return ordered

            y.register_hook(save)
            feature.register_hook(replace)
            return y

    pools = []
    if args.spp:
        check_pools(model, pools)
    custom_pan.F = CheckedBranch()
    try:
        original_audit(model, batch, execute)
    finally:
        custom_pan.F = raw
    if args.spp and (len(pools) != 3 * args.repeats or not all("native_dx" in r for r in pools)):
        raise RuntimeError("Unobserved SPP gradient")
    if len(records) != 2 * args.repeats or not all("native_dx" in row for row in records):
        raise RuntimeError("Unobserved upsampling gradient")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--config", type=Path, default=root / "results/metax-c500/tf32-alignment-2026-12-11/off/dynamic/config.yaml")
    parser.add_argument("--upstream", type=Path, default=Path("/data/PaddleX-release-3.7/paddlex/repo_manager/repos/PaddleDetection"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--spp", action="store_true", help="Also supply a CPU reference for SPP backward")
    args = parser.parse_args()
    args.mode, args.batch_index, args.repeats, args.seed = "dynamic", 0, 4, 1024
    for key in ("output", "config", "upstream"):
        setattr(args, key, getattr(args, key).resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.update(MCDNN_TF32_OVERRIDE="0", NVIDIA_TF32_OVERRIDE="0",
                      MCDNN_USE_DETERMINISTIC_ALGO="1", FLAGS_cudnn_allow_tf32="false",
                      FLAGS_cublas_allow_tf32="false", FLAGS_cudnn_deterministic="true",
                      FLAGS_embedding_deterministic="1", CINN_TRAIN_SEED=str(args.seed),
                      FLAGS_cinn_enable_grid_reduce="1", FLAGS_use_cinn="0", FLAGS_prim_all="false",
                      PADDLE_PDX_DISABLE_DEV_MODEL_WL="true")
    import paddle

    paddle.set_device("metax_gpu:0")
    sys.path.insert(0, str(args.upstream))
    os.chdir(args.upstream)
    fixed.args, fixed.paddle = args, paddle
    original_audit = fixed.audit
    fixed.audit = probe
    fixed.run()

"""Test the gradient of the nearest-neighbour branches of the DB head and optionally LKPAN."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

import audit_fixed_step as fixed


def derivatives(dx, dy):
    """Accumulate each group of dY in CPU double, chunked by batch."""
    err2 = ref2 = peak = 0.
    outside = 0
    unit = 2.0**-24
    factor = dy.shape[-1] // dx.shape[-1]
    additions = factor**2 - 1
    for i in range(len(dx)):
        groups = dy[i].reshape(dx.shape[1], dx.shape[2], factor, dx.shape[3], factor).astype("float64")
        ref = groups.sum(axis=(2, 4))
        err = np.abs(ref - dx[i])
        # Conservative bound for adding normal FP32 terms in arbitrary order.
        bound = (additions * unit / (1 - additions * unit)) * np.abs(groups).sum(axis=(2, 4)) + factor**2 * np.finfo("float32").tiny
        outside += int((err > bound).sum())
        peak = max(peak, float(err.max()))
        err2 += float((err * err).sum())
        ref2 += float((ref * ref).sum())
    return {"relative_l2": (err2 / max(1e-60, ref2))**.5, "max_abs": peak, "outside_bound": outside}


def check_pool(model, records):
    raw = model.backbone.pool

    class CheckedPool(paddle.nn.Layer):
        def forward(self, x):
            branch = x.clone()
            y = raw(branch)
            a, output = x.numpy().copy(), y.numpy().copy()
            row = {"shape": list(a.shape), "x": fixed.digest(a), "output": fixed.digest(output)}
            records.append(row)
            upstream = []

            def save(dy):
                upstream.append(dy.numpy().copy())

            def replace(dx):
                dy, native = upstream.pop(), dx.numpy()
                ordered = np.empty_like(native)
                ties = outside = 0
                sq = base = peak = 0.
                for i in range(len(a)):
                    c, h, w = a[i].shape
                    padded = np.pad(a[i], ((0, 0), (1, 1), (1, 1)), constant_values=-np.inf)
                    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(-2, -1))
                    tiles = windows[:, ::2, ::2].reshape(c, h // 2, w // 2, 9)
                    maxima = tiles.max(axis=-1)
                    if not np.array_equal(maxima, output[i]):
                        raise ValueError("Stem MaxPool forward mismatch")
                    ties += int(((tiles == maxima[..., None]).sum(axis=-1) > 1).sum())
                    k = tiles.argmax(axis=-1)
                    origin = np.arange(a[i].size).reshape(c, h, w)[:, ::2, ::2]
                    flat = (origin + (k // 3 - 1) * w + k % 3 - 1).ravel()
                    ref = np.bincount(flat, weights=dy[i].ravel(), minlength=a[i].size)
                    total = np.bincount(flat, weights=np.abs(dy[i].ravel()), minlength=a[i].size)
                    steps = np.maximum(0, np.bincount(flat, minlength=a[i].size) - 1)
                    g = steps * (2.0 ** -24)
                    bound = g / (1 - g) * total + (steps + 1) * np.finfo("float32").tiny
                    delta = np.abs(native[i].ravel() - ref)
                    outside += int((delta > bound).sum())
                    sq += float(np.sum(delta**2))
                    base += float(np.sum(ref**2))
                    peak = max(peak, float(delta.max()))
                    ordered[i] = ref.reshape(c, h, w)
                row.update(dy=fixed.digest(dy), native_dx=fixed.digest(native), ordered_dx=fixed.digest(ordered),
                           ties=ties, outside_bound=outside, max_abs=peak, relative_l2=(sq / max(base, 1e-60))**.5)
                (args.output / "pool.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
                print("POOL", row, flush=True)
                return paddle.to_tensor(ordered)

            y.register_hook(save)
            branch.register_hook(replace)
            return y

    model.backbone.pool = CheckedPool()


def probe(model, batch, execute):
    from ppocr.modeling.necks import db_fpn
    raw = model.head.up_conv
    functional = db_fpn.F
    records = []

    class CheckedBranch(paddle.nn.Layer):
        def forward(self, x, neck_options=None):
            # The original feature is also read by conv3. Interpose on this edge only.
            feature = x.clone()
            y = raw(feature) if neck_options is None else functional.upsample(feature, **neck_options)
            factor = y.shape[-1] // x.shape[-1]
            if factor not in (2, 4, 8) or list(y.shape) != list(x.shape[:2]) + [factor * x.shape[2], factor * x.shape[3]]:
                raise ValueError("Expected 2x, 4x or 8x nearest neighbour")
            row = {"branch": "head" if neck_options is None else "neck", "input_shape": list(x.shape), "x": fixed.digest(x.numpy()),
                   "output_shape": list(y.shape), "output": fixed.digest(y.numpy())}
            records.append(row)
            upstream = []

            def save(dy):
                upstream.append(dy.detach())

            def replace(dx):
                dy = upstream.pop()
                dx_np = dx.numpy()
                dy_np = dy.numpy()
                with paddle.no_grad():
                    if factor == 2:
                        a = dy[:, :, ::2, ::2] + dy[:, :, ::2, 1::2]
                        b = dy[:, :, 1::2, ::2] + dy[:, :, 1::2, 1::2]
                        ordered = a + b
                    else:
                        n, c, h, w = dx.shape
                        tiles = dy_np.reshape(n, c, h, factor, w, factor)
                        ordered = paddle.to_tensor(tiles.sum(axis=(3, 5), dtype=np.float32))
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

    class CheckedNeck:
        def __getattr__(self, key):
            return getattr(functional, key)

        def upsample(self, x, **kwargs):
            if kwargs.get("mode") != "nearest":
                raise ValueError("Unexpected LKPAN interpolation")
            return CheckedBranch()(x, kwargs)

    pools = []
    if args.pool:
        check_pool(model, pools)
    model.head.up_conv = CheckedBranch()
    if args.all_nearest:
        db_fpn.F = CheckedNeck()
    try:
        original_audit(model, batch, execute)
    finally:
        db_fpn.F = functional
    if args.pool and (len(pools) != args.repeats or not all("native_dx" in r for r in pools)):
        raise RuntimeError("Unobserved pooling gradient")
    count = 7 if args.all_nearest else 1
    if len(records) != count * args.repeats or not all("native_dx" in row for row in records):
        raise RuntimeError("Unobserved upsampling gradient")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--config", type=Path, default=root / "results/metax-c500/tf32-alignment-2026-12-11/off/dynamic/config.yml")
    parser.add_argument("--upstream", type=Path, default=Path("/data/PaddleX-release-3.7/paddlex/repo_manager/repos/PaddleOCR"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--all-nearest", action="store_true")
    parser.add_argument("--pool", action="store_true", help="Use CPU reference for the stem MaxPool backward")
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

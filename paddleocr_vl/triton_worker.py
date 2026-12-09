"""One fresh-process vision RoPE ablation; launched by triton_ablation.py."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import paddle

import run_model as baseline


class VisionRoPE(paddle.nn.Layer):
    def forward(self, q, k, cos, sin):
        from paddleformers.transformers.paddleocr_vl.modeling import apply_rotary_pos_emb_vision
        return apply_rotary_pos_emb_vision(q, k, cos, sin)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("native", "triton"), required=True)
    parser.add_argument("--scope", choices=("rope", "model"), required=True)
    parser.add_argument("--mode", choices=("dynamic", "cinn"), required=True)
    parser.add_argument("--task", choices=("train", "infer"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, required=True)
    parser.add_argument("--iterations", type=int, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    meta = vars(args).copy()
    meta["output"] = str(out)
    meta.update(paddle=paddle.__version__, paddle_commit=paddle.version.commit,
                python=sys.version, seed=baseline.SEED,
                device=paddle.device.get_device(), stage="environment")
    for name in ("triton", "use-triton-in-paddle"):
        try:
            meta[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            meta[name] = None
    meta["environment"] = {k: v for k, v in os.environ.items()
                           if k.startswith(("FLAGS_", "TRITON_", "MCDNN_")) or
                           k in ("CUDA_VISIBLE_DEVICES", "NVIDIA_TF32_OVERRIDE", "OMP_NUM_THREADS")}
    meta["cpu_governors"] = sorted({p.read_text().strip() for p in
        Path("/sys/devices/system/cpu").glob("cpu*/cpufreq/scaling_governor")})
    write(out / "run.json", meta)
    try:
        if args.warmup < 1 or args.iterations < 1:
            raise ValueError("warmup and iterations must be positive")
        device = meta["device"]
        if device.split(":")[0] not in ("gpu", "metax_gpu"):
            raise RuntimeError(f"Accelerator required, got {device}")
        flags = ["FLAGS_cublas_allow_tf32", "FLAGS_cudnn_allow_tf32"]
        meta["runtime_flags"] = paddle.get_flags([*flags, "FLAGS_deny_cinn_ops"])
        if any(meta["runtime_flags"][key] for key in flags):
            raise RuntimeError("TF32 must be disabled before launching this worker")
        src = Path(os.environ["PADDLEFORMERS_DIR"])
        meta["paddleformers_commit"] = (src / "SOURCE_COMMIT").read_text().strip()
        expected = (baseline.HERE / "paddleformers.commit").read_text().strip()
        if meta["paddleformers_commit"] != expected:
            raise ValueError("Unexpected PaddleFormers source commit")
        model_file = src / "paddleformers/transformers/paddleocr_vl/modeling.py"
        meta["modeling_sha256"] = hashlib.sha256(model_file.read_bytes()).hexdigest()
        meta["stage"] = "import_and_dispatch"
        write(out / "run.json", meta)
        from paddleformers.transformers.paddleocr_vl import modeling
        if args.variant == "triton":
            from paddleformers.triton_kernels import rope_triton
            available = bool(rope_triton.apply_rotary_pos_emb_vision.is_available())
            meta["triton_dispatch_available"] = available
            if not available:
                raise RuntimeError("Triton dispatch unavailable; refusing native fallback")
            if not hasattr(modeling.apply_rotary_pos_emb_vision, "__original_fn__"):
                raise RuntimeError("Expected the unmodified upstream Triton dispatcher")
        elif hasattr(modeling.apply_rotary_pos_emb_vision, "__original_fn__"):
            raise RuntimeError("Native patch was not applied")

        training = args.task == "train"
        paddle.set_device("cpu")
        paddle.seed(baseline.SEED)
        if args.scope == "model":
            net = baseline.build_model()
            meta["initial_hash"] = baseline.initialize(net)
            rows = list(baseline.samples())
            meta["samples_hash"] = baseline.digest_arrays(
                (f"{i}.{j}", x) for i, (xs, y) in enumerate(rows) for j, x in enumerate((*xs, y)))
        else:
            net = VisionRoPE()
            rng = np.random.RandomState(baseline.SEED)
            # Exactly the tiny model's vision attention shape: B=1,L=4,H=4,D=36.
            q, k = [rng.normal(size=(1, 4, 4, 36)).astype("float32") for _ in range(2)]
            angle = rng.uniform(-np.pi, np.pi, (4, 18)).astype("float32")
            arrays = (q, k, np.cos(angle), np.sin(angle))
            cotangents = [rng.normal(size=q.shape).astype("float32") for _ in range(2)]
            rows = [(arrays, None)]
            meta["samples_hash"] = baseline.digest_arrays(enumerate((*arrays, *cotangents)))
            meta["initial_hash"] = "no-parameters"
            meta["shape"] = list(q.shape)
        paddle.set_device(device)
        paddle.seed(baseline.SEED)
        net.to(device=device)
        if args.variant == "triton" and device.startswith("metax_gpu"):
            # MacaDriver uses torch's current stream. Paddle produces/consumes
            # these tensors on its own stream, so explicitly share that stream.
            # This changes runtime interop only; the upstream kernel is unchanged.
            import torch
            from triton.runtime import driver
            index = int(device.split(":")[1])
            paddle_stream = paddle.device.current_stream(device).stream_base.raw_stream
            previous_stream = torch.cuda.current_stream(index).cuda_stream
            external_stream = torch.cuda.ExternalStream(paddle_stream, device=index)
            torch.cuda.set_stream(external_stream)
            actual_stream = driver.active.get_current_stream(index)
            if actual_stream != paddle_stream:
                raise RuntimeError("Triton and Paddle must execute on the same MetaX stream")
            meta["metax_stream_interop"] = dict(torch=torch.__version__,
                previous_torch_stream=previous_stream, paddle_stream=paddle_stream,
                triton_stream=actual_stream, same_stream=True,
                target=str(driver.active.get_current_target()))
        if args.scope == "rope":
            cotangents = [paddle.to_tensor(x) for x in cotangents]
        batches = []
        for xs, labels in rows:
            inputs = [paddle.to_tensor(x) for x in xs]
            if args.scope == "rope" and training:
                inputs[0].stop_gradient = inputs[1].stop_gradient = False
            batches.append((inputs, paddle.to_tensor(labels) if labels is not None else None))
        net.train() if training else net.eval()
        meta["parameters"] = sum(int(x.numel()) for x in net.parameters())
        opt = paddle.optimizer.AdamW(learning_rate=2e-5, parameters=net.parameters()) \
            if training and args.scope == "model" else None
        if args.mode == "cinn":
            net = baseline.compile_model(net) if args.scope == "model" else paddle.jit.to_static(
                net, full_graph=True, backend="CINN")
        meta["stage"] = "forward_backward"
        write(out / "run.json", meta)
        times, losses = [], []
        with paddle.set_grad_enabled(training):
            for step in range(args.warmup + args.iterations):
                index = (step % 20 if training else 20) if args.scope == "model" else 0
                inputs, labels = batches[index]
                paddle.device.synchronize()
                start = time.perf_counter()
                outputs = net(*inputs)
                if training:
                    loss = paddle.nn.functional.cross_entropy(outputs, labels) if args.scope == "model" \
                        else ((outputs[0] * cotangents[0]).mean() + (outputs[1] * cotangents[1]).mean())
                    loss.backward()
                    if opt is not None:
                        opt.step()
                # The first step is warmup. Capture gradients before clear_grad;
                # this additional copying never enters the steady-state timings.
                if step == 0:
                    initial_outputs = (outputs,) if args.scope == "model" else outputs
                    np.savez_compressed(out / "first_outputs.npz", **{
                        f"output_{i}": x.numpy() for i, x in enumerate(initial_outputs)})
                    if training:
                        gradients = {f"input_{i}": x.grad.numpy() for i, x in enumerate(inputs[:2])} \
                            if args.scope == "rope" else {
                                name: p.grad.numpy() for name, p in net.named_parameters()
                                if ".visual." in name and ("q_proj" in name or "k_proj" in name)
                                and p.grad is not None}
                        if not gradients:
                            raise RuntimeError("No requested vision gradients were captured")
                        np.savez_compressed(out / "first_gradients.npz", **gradients)
                if training:
                    if opt is not None:
                        opt.clear_grad()
                    else:
                        inputs[0].clear_gradient()
                        inputs[1].clear_gradient()
                paddle.device.synchronize()
                elapsed = 1000 * (time.perf_counter() - start)
                if training:
                    losses.append(float(loss))
                    if not np.isfinite(losses[-1]):
                        raise FloatingPointError(f"Nonfinite loss at step {step}")
                if step >= args.warmup:
                    times.append(elapsed)
                print(json.dumps(dict(step=step + 1, warmup=step < args.warmup,
                                      elapsed_ms=elapsed, loss=losses[-1] if training else None)), flush=True)
        final_outputs = (outputs,) if args.scope == "model" else outputs
        np.savez_compressed(out / "last_outputs.npz", **{
            f"output_{i}": x.numpy() for i, x in enumerate(final_outputs)})
        if not all(np.isfinite(x.numpy()).all() for x in final_outputs):
            raise FloatingPointError("Nonfinite output")
        cache = Path(os.environ["TRITON_CACHE_DIR"])
        artifacts = [str(p.relative_to(cache)) for p in cache.rglob("*") if p.is_file()]
        # A fresh per-process cache plus successful synchronized execution confirms
        # the Triton compiler was reached. Full model profiling can add launch evidence.
        meta["triton_cache_files"] = artifacts
        if args.variant == "triton" and not any("_rotary_kernel" in p for p in artifacts):
            raise RuntimeError("No compiled _rotary_kernel found; refusing an unverified Triton result")
        for p in cache.rglob("*.json"):
            dest = out / "kernel_metadata" / p.relative_to(cache)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(p.read_bytes())
        meta.update(status="ok", stage="complete", times_ms=times, losses=losses,
                    median_ms=float(np.median(times)), samples_per_s=1000 / float(np.median(times)))
        if training:
            meta["loss_last"] = losses[-1]
        write(out / "metrics.json", meta)
        print(f"completed {args.scope} {args.variant} {args.mode} {args.task}", flush=True)
    except Exception as error:
        meta.update(status="failed", exception_type=type(error).__name__, error=str(error),
                    traceback=traceback.format_exc())
        write(out / "failure.json", meta)
        raise


if __name__ == "__main__":
    main()

"""Inspect the actual Triton backend and stream; run after setup_triton.sh."""
import argparse
import importlib.metadata
import json
import sys
import traceback
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--align-metax-stream", action="store_true")
    args = parser.parse_args()
    report = dict(python=sys.version, packages={})
    for name in ("triton", "use-triton-in-paddle", "torch", "numpy"):
        try:
            report["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report["packages"][name] = None
    report["cpu_governors"] = sorted({p.read_text().strip() for p in
        Path("/sys/devices/system/cpu").glob("cpu*/cpufreq/scaling_governor")})
    try:
        import paddle
        import triton
        from triton.runtime import driver
        device = paddle.device.get_device()
        report.update(paddle=paddle.__version__, paddle_commit=paddle.version.commit, device=device,
                      triton_module=triton.__file__)
        paddle.ones([1])
        paddle.device.synchronize()
        index = int(device.split(":")[1])
        stream = paddle.device.current_stream(device)
        paddle_stream = stream.stream_base.raw_stream if device.startswith("metax_gpu") else stream.cuda_stream
        report["paddle_stream"] = paddle_stream
        if device.startswith("metax_gpu"):
            import torch
            report["torch_stream_before"] = torch.cuda.current_stream(index).cuda_stream
            if args.align_metax_stream:
                external = torch.cuda.ExternalStream(paddle_stream, device=index)
                torch.cuda.set_stream(external)
        report["target"] = str(driver.active.get_current_target())
        report["triton_stream"] = driver.active.get_current_stream(index)
        report["same_stream"] = paddle_stream == report["triton_stream"]
        report["status"] = "ok" if report["same_stream"] else "different_streams"
    except Exception:
        report.update(status="failed", traceback=traceback.format_exc())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if report["status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

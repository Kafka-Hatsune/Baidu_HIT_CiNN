"""Run native/Triton x eager/CINN in separate processes, retaining failures."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def snapshot():
    result = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    for cmd in (["nvidia-smi"], ["mx-smi"]):
        if shutil.which(cmd[0]):
            r = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
            result[cmd[0]] = r.stdout
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=("a100", "metax-c500"), required=True)
    parser.add_argument("--source", type=Path, default=os.environ.get("PADDLEFORMERS_DIR"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--scope", choices=("all", "rope", "model"), default="all")
    parser.add_argument("--train-iterations", type=int, default=500)
    parser.add_argument("--infer-iterations", type=int, default=200)
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    if args.source is None:
        parser.error("--source or PADDLEFORMERS_DIR is required")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    src = args.source.resolve()
    commit = (src / "SOURCE_COMMIT").read_text().strip() if (src / "SOURCE_COMMIT").exists() else \
        subprocess.check_output(["git", "-C", str(src), "rev-parse", "HEAD"], text=True).strip()
    if commit != (HERE / "paddleformers.commit").read_text().strip():
        raise ValueError(f"Unexpected source revision: {commit}")
    root = (args.output or HERE / "results/triton" / args.platform / "runs").resolve()
    root.mkdir(parents=True, exist_ok=False)
    write(root / "manifest.json", dict(platform=args.platform, source_commit=commit,
          repeats=args.repeats, scope=args.scope, train_iterations=args.train_iterations,
          infer_iterations=args.infer_iterations,
          script_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                         (HERE / "triton_ablation.py", HERE / "triton_worker.py", HERE / "run_model.py")},
          initial_hardware=snapshot()))
    # The official bridge edits Triton driver files. Do this in a disposable
    # process so measured workers import the patched drivers from the start.
    with (root / "bridge-bootstrap.log").open("w") as log:
        bootstrap = subprocess.run([sys.executable, "-c",
            "import use_triton_in_paddle as bridge; bridge.make_triton_compatible_with_paddle()"],
            stdout=log, stderr=subprocess.STDOUT)
    write(root / "bridge-bootstrap.json", dict(returncode=bootstrap.returncode))
    records, failed = [], set()
    with tempfile.TemporaryDirectory(prefix="ocr-rope-") as scratch:
        variants = {}
        for variant in ("native", "triton"):
            dest = Path(scratch) / variant
            dest.mkdir()
            for folder in ("paddleformers", "tests"):
                shutil.copytree(src / folder, dest / folder,
                                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"))
            (dest / "SOURCE_COMMIT").write_text(commit + "\n")
            if variant == "native":
                with (HERE / "patches/native-rope.patch").open() as patch:
                    subprocess.run(["patch", "--batch", "-p1"], cwd=dest, stdin=patch, check=True)
            variants[variant] = dest
        scopes = ("rope", "model") if args.scope == "all" else (args.scope,)
        cases = list(itertools.product(scopes, ("infer", "train"), ("dynamic", "cinn"), ("native", "triton")))
        for repeat in range(args.repeats):
            # Reverse order on alternate repetitions to expose order/clock effects.
            for scope, task, mode, variant in (cases if repeat % 2 == 0 else reversed(cases)):
                case = (scope, task, mode, variant)
                if case in failed:
                    continue
                dest = root / f"repeat-{repeat + 1}" / scope / f"{variant}-{mode}-{task}"
                dest.mkdir(parents=True)
                env = os.environ.copy()
                env.update(PADDLEFORMERS_DIR=str(variants[variant]),
                    PYTHONPATH=str(variants[variant]) + os.pathsep + env.get("PYTHONPATH", ""),
                    NVIDIA_TF32_OVERRIDE="0", MCDNN_TF32_OVERRIDE="0", OMP_NUM_THREADS="1", FLAGS_cudnn_deterministic="true",
                    FLAGS_cublas_allow_tf32="false", FLAGS_cudnn_allow_tf32="false",
                    FLAGS_cinn_compile_thread_num="1",
                    FLAGS_deny_cinn_ops="slice" if mode == "cinn" and task == "train" else "",
                    TRITON_CACHE_DIR=str(dest / "triton-cache"))
                cmd = [sys.executable, "-u", str(HERE / "triton_worker.py"), "--variant", variant,
                       "--scope", scope, "--mode", mode, "--task", task,
                       "--output", str(dest / "data"), "--warmup", "5" if task == "train" else "10",
                       "--iterations", str(args.train_iterations if task == "train" else args.infer_iterations)]
                record = dict(repeat=repeat + 1, scope=scope, task=task, mode=mode, variant=variant,
                              command=cmd, path=str(dest.relative_to(root)), before=snapshot())
                write(dest / "launch.json", record)
                print("RUN", record["path"], flush=True)
                with (dest / "run.log").open("w") as log:
                    try:
                        r = subprocess.run(cmd, env=env, cwd=HERE, stdout=log, stderr=subprocess.STDOUT,
                                           timeout=args.timeout)
                        record["returncode"] = r.returncode
                    except subprocess.TimeoutExpired:
                        record["returncode"] = 124
                record["after"] = snapshot()
                text = (dest / "run.log").read_text(errors="replace")
                record["cinn_compiled"] = "Compiling subgraph with CINN backend" in text
                record["status"] = "ok" if record["returncode"] == 0 and (
                    mode != "cinn" or record["cinn_compiled"]) else "failed"
                if record["status"] != "ok":
                    failed.add(case)
                write(dest / "status.json", record)
                records.append(record)
                write(root / "runs.json", records)
                # Cache binaries are reproducible, kernel metadata is retained by the worker.
                shutil.rmtree(dest / "triton-cache", ignore_errors=True)
                print(record["status"], record["path"], flush=True)
    write(root / "complete.json", dict(attempted=len(records), failed_cases=[list(x) for x in sorted(failed)]))


if __name__ == "__main__":
    main()

#!/usr/bin/env bash
set -euo pipefail
model_dir=$(cd "$(dirname "$0")" && pwd)
model=$(basename "$model_dir")
suite=$(dirname "$model_dir")/benchmarks/transformers
mode=${1:?Usage: ./benchmark.sh dynamic|cinn [train|infer|all]}
task=${2:-all}
case "$mode" in dynamic|cinn) ;; *) exit 2 ;; esac
case "$task" in train|infer|all) ;; *) exit 2 ;; esac
: "${PADDLEFORMERS_DIR:?Set PADDLEFORMERS_DIR to the pinned source directory}"
if [[ $model == paddleocr_vl ]]; then
    # The pinned release eagerly imports an optional Triton decorator. Select
    # its native Paddle RoPE on both accelerators in a disposable source copy.
    src=$PADDLEFORMERS_DIR
    scratch=$(mktemp -d)
    trap 'rm -rf -- "$scratch"' EXIT
    if [[ -f $src/SOURCE_COMMIT ]]; then
        cp "$src/SOURCE_COMMIT" "$scratch/"
    else
        git -C "$src" rev-parse HEAD > "$scratch/SOURCE_COMMIT"
    fi
    cp -R "$src/paddleformers" "$src/tests" "$scratch/"
    (cd "$scratch" && patch --batch -p1 < "$model_dir/native-rope.patch")
    export PADDLEFORMERS_DIR=$scratch
fi
export PYTHONPATH="$PADDLEFORMERS_DIR${PYTHONPATH:+:$PYTHONPATH}"
export NVIDIA_TF32_OVERRIDE=0 FLAGS_cudnn_deterministic=true OMP_NUM_THREADS=1
export FLAGS_cinn_compile_thread_num=${FLAGS_cinn_compile_thread_num:-1}
export CUDA_VISIBLE_DEVICES=${GPU_ID:-${CUDA_VISIBLE_DEVICES:-0}}
root=${RESULTS_DIR:-$model_dir/results/benchmark}
mkdir -p "$root"
run() {
    local task=$1 warmup=$2 iterations=$3 dest="$root/$mode-$1"
    # A directory reservation prevents two processes from sharing a partial log.
    mkdir "$dest"
    "${PYTHON_BIN:-python}" -u "$suite/run.py" "$model" "$mode" "$task" "$dest/data" \
        --warmup "$warmup" --iterations "$iterations" 2>&1 | tee "$dest/run.log"
    if [[ $mode == cinn ]]; then
        grep -q 'Compiling subgraph with CINN backend' "$dest/run.log" || {
            echo 'Missing CINN compilation evidence' >&2
            return 4
        }
    fi
    touch "$dest/complete"
}
if [[ $task != infer ]]; then run train "${TRAIN_WARMUP:-5}" "${TRAIN_ITERS:-500}"; fi
if [[ $task != train ]]; then run infer "${INFER_WARMUP:-10}" "${INFER_ITERS:-200}"; fi

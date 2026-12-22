#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ -n ${CHECKPOINT_DIR:-} ]]; then
    exec bash "$here/run_checkpoint.sh"
fi
mode=${MODE:-dynamic}
task=${TASK:-all}
case "$mode" in dynamic|cinn) ;; *) echo "Expected MODE=dynamic or cinn" >&2; exit 2 ;; esac
case "$task" in train|infer|all) ;; *) echo "Expected TASK=train, infer or all" >&2; exit 2 ;; esac
: "${PADDLEFORMERS_DIR:?Set PADDLEFORMERS_DIR to the pinned source directory}"
"${PYTHON_BIN:-python}" "$here/prepare_inputs.py"

export PYTHONPATH="$PADDLEFORMERS_DIR${PYTHONPATH:+:$PYTHONPATH}"
export NVIDIA_TF32_OVERRIDE=0 FLAGS_cudnn_deterministic=true OMP_NUM_THREADS=1
export FLAGS_cinn_compile_thread_num=${FLAGS_cinn_compile_thread_num:-1}
export CUDA_VISIBLE_DEVICES=${GPU_ID:-${CUDA_VISIBLE_DEVICES:-0}}
root=${RESULTS_DIR:-$here/results}
mkdir -p "$root"
run() (
    local task=$1 warmup=$2 iterations=$3 dest="$root/$mode-$1"
    # A directory reservation prevents two processes from sharing a partial log.
    mkdir "$dest"
    "${PYTHON_BIN:-python}" -u "$here/run_model.py" --mode "$mode" --task "$task" --output "$dest/data" \
        --warmup "$warmup" --iterations "$iterations" 2>&1 | tee "$dest/run.log"
    if [[ $mode == cinn ]]; then
        grep -q 'Compiling subgraph with CINN backend' "$dest/run.log" || {
            echo 'Missing CINN compilation evidence' >&2
            return 4
        }
    fi
    touch "$dest/complete"
    if [[ -f "$root/dynamic-$task/complete" && -f "$root/cinn-$task/complete" ]]; then
        "${PYTHON_BIN:-python}" "$here/compare.py" "$root" --task "$task" \
            --report "$root/comparison-$task.json" 2>&1 | tee "$root/comparison-$task.log"
    fi
)
if [[ $task != infer ]]; then run train "${TRAIN_WARMUP:-5}" "${TRAIN_ITERS:-500}"; fi
if [[ $task != train ]]; then run infer "${INFER_WARMUP:-10}" "${INFER_ITERS:-200}"; fi

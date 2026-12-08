#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mode=${MODE:-dynamic}
task=${TASK:-all}
case "$mode" in dynamic|cinn) ;; *) echo 'Expected MODE=dynamic or cinn' >&2; exit 2 ;; esac
case "$task" in train|infer|all) ;; *) echo 'Expected TASK=train, infer or all' >&2; exit 2 ;; esac
export CUDA_VISIBLE_DEVICES=${GPU_ID:-${CUDA_VISIBLE_DEVICES:-0}}
export NVIDIA_TF32_OVERRIDE=0 FLAGS_cudnn_deterministic=true OMP_NUM_THREADS=1
export FLAGS_cublas_allow_tf32=false FLAGS_cudnn_allow_tf32=false
export FLAGS_cinn_compile_thread_num=${FLAGS_cinn_compile_thread_num:-1}
python_bin=${PYTHON_BIN:-python}
export CHECKPOINT_PATH=${CHECKPOINT_PATH:-$here/.cache/dinov3-vits16.pdparams}
"$python_bin" "$here/prepare_assets.py" --checkpoint "$CHECKPOINT_PATH"
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
cp "$here/upstream/dinov3.py" "$scratch/dinov3.py"
(cd "$scratch" && patch --batch -p1 < "$here/patches/standalone-import.patch")
export DINOV3_SOURCE=$scratch/dinov3.py
root=${RESULTS_DIR:-$here/results}
mkdir -p "$root"
run() (
    local task=$1 warmup=$2 iterations=$3 dest="$root/$mode-$1"
    mkdir "$dest"
    set +e
    "$python_bin" -u "$here/run_model.py" --mode "$mode" --task "$task" --output "$dest/data" \
        --checkpoint "$CHECKPOINT_PATH" --warmup "$warmup" --iterations "$iterations" 2>&1 | tee "$dest/run.log"
    local rc=${PIPESTATUS[0]}
    set -e
    printf '%s\n' "$rc" > "$dest/exit_code"
    [[ $rc == 0 ]] || return "$rc"
    if [[ $mode == cinn ]]; then
        grep -q 'Compiling subgraph with CINN backend' "$dest/run.log" || {
            echo 'Missing CINN compilation evidence' >&2
            return 4
        }
    fi
    touch "$dest/complete"
    if [[ -f "$root/dynamic-$task/complete" && -f "$root/cinn-$task/complete" ]]; then
        "$python_bin" "$here/compare.py" "$root" --task "$task" --report "$root/comparison-$task.json" | tee "$root/comparison-$task.log"
    fi
)
if [[ $task != infer ]]; then run train "${TRAIN_WARMUP:-5}" "${TRAIN_ITERS:-500}"; fi
if [[ $task != train ]]; then run infer "${INFER_WARMUP:-10}" "${INFER_ITERS:-200}"; fi

#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mode=${MODE:-dynamic}
task=${TASK:-all}
case "$mode" in dynamic|cinn) ;; *) echo 'Expected MODE=dynamic or cinn' >&2; exit 2 ;; esac
case "$task" in train|infer|all) ;; *) echo 'Expected TASK=train, infer or all' >&2; exit 2 ;; esac
export CUDA_VISIBLE_DEVICES=${GPU_ID:-${CUDA_VISIBLE_DEVICES:-0}}
export NVIDIA_TF32_OVERRIDE=0 MCDNN_TF32_OVERRIDE=0 FLAGS_cudnn_deterministic=true OMP_NUM_THREADS=1
export FLAGS_cublas_allow_tf32=false FLAGS_cudnn_allow_tf32=false FLAGS_cudnn_exhaustive_search=false
export FLAGS_cinn_compile_thread_num=${FLAGS_cinn_compile_thread_num:-1}
# This classification benchmark needs no operator-level CINN exclusions.
export FLAGS_deny_cinn_ops=''
export YOLO11_BN_FORWARD_BLACKLIST=${YOLO11_BN_FORWARD_BLACKLIST:-off}
case "$YOLO11_BN_FORWARD_BLACKLIST" in on|off) ;; *) echo 'Expected YOLO11_BN_FORWARD_BLACKLIST=on or off' >&2; exit 2 ;; esac
python_bin=${PYTHON_BIN:-python}
export CHECKPOINT_PATH=${CHECKPOINT_PATH:-${CHECKPOINT_DIR:+$CHECKPOINT_DIR/initial.pdparams}}
export CHECKPOINT_PATH=${CHECKPOINT_PATH:-$here/.cache/YOLO11_cls_n_pretrained.pdparams}
"$python_bin" "$here/prepare_inputs.py"
"$python_bin" "$here/prepare_assets.py" --checkpoint "$CHECKPOINT_PATH"
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
cp "$here/upstream/yolo11.py" "$scratch/yolo11.py"
(cd "$scratch" && patch --batch -p1 < "$here/patches/standalone-import.patch")
export YOLO11_SOURCE=$scratch/yolo11.py
root=${RESULTS_DIR:-$here/results}
mkdir -p "$root"
run() (
    local task=$1 warmup=$2 iterations=$3 dest="$root/$mode-$1"
    mkdir "$dest" || return $?
    "$python_bin" "$here/run_metadata.py" start "$dest/launch.json" "$mode" "$task" "$warmup" "$iterations" || return $?
    set +e
    "$python_bin" -u "$here/run_model.py" --mode "$mode" --task "$task" --output "$dest/data" \
        --checkpoint "$CHECKPOINT_PATH" --warmup "$warmup" --iterations "$iterations" \
        --bn-forward-blacklist "$YOLO11_BN_FORWARD_BLACKLIST" 2>&1 | tee "$dest/run.log"
    local pipeline_status=("${PIPESTATUS[@]}")
    local rc=${pipeline_status[0]}
    [[ ${pipeline_status[1]} == 0 ]] || rc=5
    set -e
    if [[ $rc == 0 && $mode == cinn ]]; then
        grep -q 'Compiling subgraph with CINN backend' "$dest/run.log" || rc=4
    fi
    printf '%s\n' "$rc" > "$dest/exit_code"
    "$python_bin" "$here/run_metadata.py" finish "$dest/launch.json" "$rc" || return $?
    [[ $rc == 0 ]] || return "$rc"
    touch "$dest/complete"
    if [[ -f "$root/dynamic-$task/complete" && -f "$root/cinn-$task/complete" ]]; then
        "$python_bin" "$here/compare.py" "$root" --task "$task" --report "$root/comparison-$task.json" | tee "$root/comparison-$task.log"
    fi
)
# Run both tasks even when one task fails, preserving independent evidence.
status=0
if [[ $task != infer ]]; then run train "${TRAIN_WARMUP:-5}" "${TRAIN_ITERS:-500}" || status=$?; fi
if [[ $task != train ]]; then run infer "${INFER_WARMUP:-10}" "${INFER_ITERS:-200}" || status=$?; fi
exit "$status"

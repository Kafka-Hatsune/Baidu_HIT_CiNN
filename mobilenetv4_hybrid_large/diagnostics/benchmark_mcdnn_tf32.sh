#!/usr/bin/env bash
# Run on one idle C500 after sourcing /data/env.sh.
set -euo pipefail
model=$(cd "$(dirname "$0")/.." && pwd)
: "${OUT:?Set OUT to a new benchmark output directory}"
mkdir -p "$OUT"
out=$(cd "$OUT" && pwd)
export GPU_ID=${GPU_ID:-0} CINN_PLATFORM=metax-c500
export CUDA_VISIBLE_DEVICES=$GPU_ID FLAGS_cudnn_deterministic=true
export DETERMINISTIC=1 SEED=42 EPOCHS=32 WARMUP=30 ITERS=200
unset NVIDIA_TF32_OVERRIDE FLAGS_deny_cinn_ops FLAGS_cinn_op_blacklist
stage=${1:-all}
case "$stage" in
    all)
        mkdir "$out/raw" "$out/work"
        mx-smi > "$out/raw/device-before.log"
        printf 'round\tworkload\tmode\tMCDNN_TF32_OVERRIDE\tstarted_utc\tfinished_utc\texit_code\n' > "$out/raw/runs.tsv"
        ;;
    repeat-off-training)
        # Append the reverse-order confirmation to a completed first matrix.
        test -s "$out/raw/round-3/off/comparison.json"
        test ! -e "$out/work/round-2/off/dynamic-train"
        test ! -e "$out/work/round-2/off/cinn-train"
        ;;
    *) echo "Unknown benchmark stage: $stage" >&2; exit 2 ;;
esac

run_case() (
    round=$1 workload=$2 setting=$3 mode=$4
    if [[ "$setting" == off ]]; then
        export MCDNN_TF32_OVERRIDE=0
    else
        unset MCDNN_TF32_OVERRIDE
    fi
    export MODE=$mode RESULTS_DIR="$out/work/round-$round/$setting"
    if [[ "$workload" == train ]]; then
        export PADDLE_DEVICE=metax_gpu
        entry=train.sh
    else
        export PADDLE_DEVICE=metax_gpu:0
        entry=run_model_common.sh
    fi
    dest="$out/raw/round-$round/$setting"
    mkdir -p "$dest" "$RESULTS_DIR"
    start=$(date -u +%FT%TZ)
    echo "$start round $round $workload $setting $mode"
    rc=0
    bash "$model/$entry" > "$RESULTS_DIR/$mode-$workload.console" 2>&1 || rc=$?
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$round" "$workload" "$mode" \
        "${MCDNN_TF32_OVERRIDE:-unset}" "$start" "$(date -u +%FT%TZ)" "$rc" >> "$out/raw/runs.tsv"
    if [[ -d "$RESULTS_DIR/$CINN_PLATFORM" ]]; then
        cp -a "$RESULTS_DIR/$CINN_PLATFORM/." "$dest/"
    fi
    if (( rc != 0 )); then
        tail -n 10 "$RESULTS_DIR/$mode-$workload.console" >&2
        return "$rc"
    fi
)

# Each measurement uses a fresh process. Reverse the run order for the
# second inference round and start the third round with the other mode.
if [[ "$stage" == all ]]; then
    run_case 1 infer default dynamic
    run_case 1 infer off dynamic
    run_case 1 infer off cinn
    run_case 1 infer default cinn

    run_case 1 train default dynamic
    run_case 1 train off cinn
    run_case 1 train off dynamic
    run_case 1 train default cinn

    run_case 2 infer default cinn
    run_case 2 infer off cinn
    run_case 2 infer off dynamic
    run_case 2 infer default dynamic
    run_case 3 infer off cinn
    run_case 3 infer default cinn
    run_case 3 infer default dynamic
    run_case 3 infer off dynamic
fi

run_case 2 train off dynamic
run_case 2 train off cinn
mx-smi > "$out/raw/device-after.log"

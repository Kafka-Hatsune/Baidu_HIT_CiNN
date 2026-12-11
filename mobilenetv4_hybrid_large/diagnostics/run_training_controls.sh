#!/usr/bin/env bash
# Run in the platform's Paddle environment. Each case gets a fresh process.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${PADDLECLAS:?Set PADDLECLAS to the installed PaddleClas checkout}"
: "${DATASET_DIR:?Set DATASET_DIR to cls_flowers_examples}"
: "${DEVICE:?Set DEVICE to gpu or metax_gpu}"
: "${OUT:?Set OUT to the diagnosis output directory}"
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
export FLAGS_cudnn_deterministic=true PADDLE_PDX_DISABLE_DEV_MODEL_WL=true PYTHONUNBUFFERED=1
if [[ $# -eq 0 ]]; then
    set -- original-dynamic low-dynamic original-cinn low-cinn
fi
for name in "$@"; do
    case "$name" in
        original-dynamic|original-cinn) options=() ;;
        low-dynamic|low-cinn|low-repeat-dynamic) options=(--peak-lr 0.001) ;;
        frozen-dynamic|frozen-cinn) options=(--peak-lr 0 --steps 16) ;;
        nodrop-dynamic|nodrop-cinn|nodrop-repeat-dynamic) options=(--peak-lr 0 --drop-path 0 --steps 6) ;;
        trace-dynamic|trace-repeat-dynamic) options=(--peak-lr 0 --steps 1 --layer-trace) ;;
        repeat-dynamic) options=(--steps 192) ;;
        *) echo "Unknown case: $name" >&2; exit 2 ;;
    esac
    mode=${name##*-}
    if [[ -e "$OUT/$name" || -e "$OUT/$name.log" ]]; then
        echo "Case already exists: $OUT/$name" >&2
        exit 2
    fi
    python "$here/probe_training.py" \
        --paddleclas "$PADDLECLAS" --dataset "$DATASET_DIR" --device "$DEVICE" \
        --mode "$mode" --output "$OUT/$name" "${options[@]}" >"$OUT/$name.log" 2>&1
done

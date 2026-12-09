#!/usr/bin/env bash
# Rerun both training modes in a fresh directory, with UTC/environment records.
# source /data/env.sh
# RESULTS_DIR="$PWD/results/retest-2026-12-09" bash retest_train.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
export PADDLEX=${PADDLEX:-/data/PaddleX-release-3.7}
export PYTHON_BIN=${PYTHON_BIN:-python}
export DATASET_DIR=${DATASET_DIR:-${DATASET_ROOT:-/data/paddlex_train/datasets}/ocr_det_dataset_examples}
export EPOCHS=${EPOCHS:-10} BATCH=${BATCH:-4}
export DETERMINISTIC=1 SEED=${SEED:-1024} CINN_TRAIN_SEED=${SEED:-1024}
export FLAGS_cudnn_deterministic=true FLAGS_embedding_deterministic=1
export CUDA_VISIBLE_DEVICES=${GPU_ID:-${CUDA_VISIBLE_DEVICES:-0}}
export PADDLE_DEVICE=${PADDLE_DEVICE:-metax_gpu:0}
export CINN_PLATFORM=${CINN_PLATFORM:-metax-c500}
export RESULTS_DIR=${RESULTS_DIR:-$HERE/results/retest-$(date -u +%Y%m%dT%H%M%SZ)}
[[ ! -e "$RESULTS_DIR" ]] || { echo "Refusing to overwrite $RESULTS_DIR" >&2; exit 3; }
mkdir -p "$RESULTS_DIR"
failed=0
for MODE in dynamic cinn; do
  export MODE
  export FLAGS_use_cinn=false FLAGS_prim_all=false
  if [[ "$MODE" == cinn ]]; then export FLAGS_use_cinn=1 FLAGS_prim_all=true; fi
  DEST="$RESULTS_DIR/$CINN_PLATFORM/$MODE-train"
  mkdir -p "$DEST"
  "$PYTHON_BIN" "$HERE/train_metadata.py" start --output "$DEST/launch.json"
  if command -v mx-smi >/dev/null; then mx-smi > "$DEST/device-before.log"; fi
  set +e
  bash "$HERE/train.sh" > "$DEST/driver.log" 2>&1
  rc=$?
  set -e
  "$PYTHON_BIN" "$HERE/train_metadata.py" finish --output "$DEST/launch.json" --rc "$rc"
  printf '%s\n' "$rc" > "$DEST/exit_code"
  echo "completed model=$(basename "$HERE") mode=$MODE rc=$rc output=$DEST"
  if [[ "$rc" != 0 ]]; then failed=1; fi
done
exit "$failed"

#!/usr/bin/env bash
set -euo pipefail
source /data/env.sh
cd /data/Baidu_HIT_CiNN/ppocrv4_server_rec
export CUDA_VISIBLE_DEVICES=0
OUT="$PWD/results/alignment-diagnostic-2026-12-09"
ARGS=(--ocr /data/PaddleX-release-3.7/paddlex/repo_manager/repos/PaddleOCR --config "$PWD/results/dynamic-train/config.yml" --device metax_gpu:0 --fixture "$OUT/fixture" --steps 20)
python probe_training.py "${ARGS[@]}" --capture --mode dynamic --dropout off --output "$OUT/dynamic-off" > "$OUT/dynamic-off.log" 2>&1
python probe_training.py "${ARGS[@]}" --mode dynamic --dropout keep --output "$OUT/dynamic-keep" > "$OUT/dynamic-keep.log" 2>&1
python probe_training.py "${ARGS[@]}" --mode cinn --dropout off --output "$OUT/cinn-off" > "$OUT/cinn-off.log" 2>&1
python probe_training.py "${ARGS[@]}" --mode cinn --dropout keep --output "$OUT/cinn-keep" > "$OUT/cinn-keep.log" 2>&1

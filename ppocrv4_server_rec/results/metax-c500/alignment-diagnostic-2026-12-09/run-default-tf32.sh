#!/usr/bin/env bash
set -euo pipefail
source /data/env.sh
cd /data/Baidu_HIT_CiNN/ppocrv4_server_rec
export CUDA_VISIBLE_DEVICES=0
OUT="$PWD/results/alignment-diagnostic-2026-12-09"
ARGS=(--ocr /data/PaddleX-release-3.7/paddlex/repo_manager/repos/PaddleOCR --config "$PWD/results/dynamic-train/config.yml" --device metax_gpu:0 --fixture "$OUT/fixture" --steps 20 --dropout keep --tf32 default)
python probe_training.py "${ARGS[@]}" --mode dynamic --output "$OUT/dynamic-default-tf32" > "$OUT/dynamic-default-tf32.log" 2>&1
python probe_training.py "${ARGS[@]}" --mode cinn --output "$OUT/cinn-default-tf32" > "$OUT/cinn-default-tf32.log" 2>&1
python compare_probe.py --root "$OUT" --output "$OUT/default-tf32-comparison.json" --pair dynamic-default-tf32 cinn-default-tf32

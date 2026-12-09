#!/usr/bin/env bash
set -euo pipefail
source /data/env.sh
export MCDNN_USE_DETERMINISTIC_ALGO=1
r=/data/Baidu_HIT_CiNN/ppocrv4_server_rec/results/alignment-2026-12-09
m=/data/Baidu_HIT_CiNN/ppocrv4_server_rec
printf 'MCDNN_USE_DETERMINISTIC_ALGO=%s\n' "$MCDNN_USE_DETERMINISTIC_ALGO"
for n in 1 2; do
 python "$m/probe_training.py" --ocr "$r/ocr-source" --config "$m/results/dynamic-train/config.yml" --device metax_gpu:0 --mode dynamic --fixture "$r/repeat-fixture" --dropout keep --tf32 off --steps 3 --output "$r/gradient-deterministic$n" > "$r/gradient-deterministic$n.log" 2>&1
done
python "$m/compare_probe.py" --root "$r" --pair gradient-deterministic1 gradient-deterministic2 --output "$r/gradient-deterministic-comparison.json"

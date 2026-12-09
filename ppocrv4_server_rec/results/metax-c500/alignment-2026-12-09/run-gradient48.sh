#!/usr/bin/env bash
set -euo pipefail
source /data/env.sh
export MCDNN_USE_DETERMINISTIC_ALGO=1
r=/data/Baidu_HIT_CiNN/ppocrv4_server_rec/results/alignment-2026-12-09
m=/data/Baidu_HIT_CiNN/ppocrv4_server_rec
for i in $(seq 1 600); do
 [[ -f "$r/cinn-native-bn-deterministic/completed.json" ]] && break
 sleep 1
done
[[ -f "$r/cinn-native-bn-deterministic/completed.json" ]]
for n in 1 2; do
 python "$m/probe_training.py" --ocr "$r/ocr-source" --config "$m/results/dynamic-train/config.yml" --device metax_gpu:0 --mode dynamic --fixture "$r/repeat-fixture48" --dropout keep --tf32 off --steps 3 --output "$r/gradient48-deterministic$n" > "$r/gradient48-deterministic$n.log" 2>&1
done
python "$m/compare_probe.py" --root "$r" --pair gradient48-deterministic1 gradient48-deterministic2 --output "$r/gradient48-deterministic-comparison.json"

#!/usr/bin/env bash
set -euo pipefail
source /data/env.sh
export MCDNN_USE_DETERMINISTIC_ALGO=1
r=/data/Baidu_HIT_CiNN/ppocrv4_server_rec/results/alignment-2026-12-09
m=/data/Baidu_HIT_CiNN/ppocrv4_server_rec
fixture="$m/results/alignment-diagnostic-2026-12-09/fixture"
for n in 1 2; do
 python "$m/align_training.py" run --ocr "$r/ocr-source" --config "$m/results/dynamic-train/config.yml" --batches "$r/batches" --fixture "$fixture" --device metax_gpu:0 --mode dynamic --output "$r/dynamic-deterministic$n" > "$r/dynamic-deterministic$n.log" 2>&1
done
python "$m/align_training.py" run --ocr "$r/ocr-source" --config "$m/results/dynamic-train/config.yml" --batches "$r/batches" --fixture "$fixture" --device metax_gpu:0 --mode cinn --native-bn --output "$r/cinn-native-bn-deterministic" > "$r/cinn-native-bn-deterministic.log" 2>&1

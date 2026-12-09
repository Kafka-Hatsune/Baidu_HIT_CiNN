#!/usr/bin/env bash
set -euo pipefail
source /data/env.sh
r=/data/Baidu_HIT_CiNN/ppocrv4_server_rec/results/alignment-2026-12-09
m=/data/Baidu_HIT_CiNN/ppocrv4_server_rec
for n in 1 2; do
 python "$m/probe_nrtr_repro.py" --ocr "$r/ocr-source" --config "$m/results/dynamic-train/config.yml" --fixture "$r/repeat-fixture48" --device metax_gpu:0 --output "$r/nrtr-trace$n" > "$r/nrtr-trace$n.log" 2>&1
done

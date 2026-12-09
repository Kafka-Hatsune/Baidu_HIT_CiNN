#!/bin/bash
set -euo pipefail
source /data/env.sh
root=/data/Baidu_HIT_CiNN/ppocrv4_server_rec/results/alignment-2026-12-09
python /data/Baidu_HIT_CiNN/ppocrv4_server_rec/align_training.py run --ocr "$root/ocr-source" --config /data/Baidu_HIT_CiNN/ppocrv4_server_rec/results/dynamic-train/config.yml --batches "$root/batches" --fixture /data/Baidu_HIT_CiNN/ppocrv4_server_rec/results/alignment-diagnostic-2026-12-09/fixture --device metax_gpu:0 --mode cinn --dropout off --check-gradients --steps 6 --output "$root/cinn-off-prefix"

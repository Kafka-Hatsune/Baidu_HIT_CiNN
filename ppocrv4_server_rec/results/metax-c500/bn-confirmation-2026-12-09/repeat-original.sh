#!/usr/bin/env bash
set -euo pipefail
source /data/env.sh
m=/data/Baidu_HIT_CiNN/ppocrv4_server_rec
r="$m/results/bn-confirmation-2026-12-09"
f="$m/results/alignment-2026-12-09/bn-fixture.npz"
for n in 1 2 3; do
 python "$m/probe_batchnorm.py" --device metax_gpu:0 --fixture "$f" --mode cinn --dynamic-shape --output "$r/original-dynamic-spec-$n.json" > "$r/original-dynamic-spec-$n.log" 2>&1
done

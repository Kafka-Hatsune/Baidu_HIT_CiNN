#!/usr/bin/env bash
set -euo pipefail
source /data/env.sh
r=/data/Baidu_HIT_CiNN/ppocrv4_server_rec/results/alignment-2026-12-09
m=/data/Baidu_HIT_CiNN/ppocrv4_server_rec
for n in 1 2; do
 python "$m/probe_linear_repro.py" --fixture "$r/linear-fixture.npz" --device metax_gpu:0 --output "$r/linear-repeat$n" > "$r/linear-repeat$n.log" 2>&1
done

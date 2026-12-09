#!/usr/bin/env bash
set -euo pipefail
source /data/env.sh
m=/data/Baidu_HIT_CiNN/ppocrv4_server_rec
r="$m/results/bn-confirmation-2026-12-09"
f="$m/results/alignment-2026-12-09/bn-fixture.npz"
for i in $(seq 1 600); do
 [[ -f "$r/cinn-native-bn/result.json" ]] && break
 sleep 1
done
[[ -f "$r/cinn-native-bn/result.json" ]]
run() {
 name=$1; shift
 python "$m/confirm_batchnorm_v2.py" --fixture "$f" --device metax_gpu:0 --output "$r/$name" "$@" > "$r/$name.log" 2>&1
}
run pir-explicit --backend pir --dump
run prim-explicit --backend prim --dump
run cinn-explicit --backend cinn --dump
run cinn-explicit-forward-only --backend cinn --forward-only --dump

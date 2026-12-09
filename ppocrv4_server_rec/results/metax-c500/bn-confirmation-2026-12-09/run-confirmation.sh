#!/usr/bin/env bash
set -euo pipefail
source /data/env.sh
m=/data/Baidu_HIT_CiNN/ppocrv4_server_rec
r="$m/results/bn-confirmation-2026-12-09"
f="$m/results/alignment-2026-12-09/bn-fixture.npz"
run() {
 name=$1; shift
 python "$m/confirm_batchnorm.py" --fixture "$f" --device metax_gpu:0 --output "$r/$name" "$@" > "$r/$name.log" 2>&1
}
run eager --backend eager --dump
run pir-dynamic --backend pir
run prim-dynamic --backend prim --dump
run cinn-fixed --backend cinn --spec fixed
run cinn-dynamic --backend cinn --dump
run cinn-forward-only --backend cinn --forward-only --dump
run cinn-batch --backend cinn --spec batch
run cinn-height --backend cinn --spec height
run cinn-centered --backend cinn --implementation centered
run cinn-synthetic --backend cinn --input synthetic
run cinn-native-bn --backend cinn --native-bn

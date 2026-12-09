#!/usr/bin/env bash
set -euo pipefail
source /data/env.sh
m=/data/Baidu_HIT_CiNN/ppocrv4_server_rec
r="$m/results/bn-root-cause-2026-12-09"
for i in $(seq 1 600); do
 [[ -f "$r/centered-capability-false/result.json" ]] && break
 sleep 1
done
[[ -f "$r/centered-capability-false/result.json" ]]
export LD_PRELOAD="$r/capability_probe.so${LD_PRELOAD:+:$LD_PRELOAD}"
export FLAGS_cinn_enable_grid_reduce=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MCDNN_USE_DETERMINISTIC_ALGO=1
export FLAGS_cinn_parallel_compile_thread=1 FLAGS_cinn_compile_thread_num=1
for kind in stem backbone; do
 python "$m/probe_shape_ops.py" --device metax_gpu:0 --kind "$kind" --stages \
  --ocr "$m/results/alignment-2026-12-09/ocr-source" \
  --fixture "$m/results/alignment-diagnostic-2026-12-09/fixture" \
  --batches "$m/results/alignment-2026-12-09/batches" \
  --output "$r/$kind-capability-false-serial.json" > "$r/$kind-capability-false-serial.log" 2>&1
 echo "$kind completed"
done

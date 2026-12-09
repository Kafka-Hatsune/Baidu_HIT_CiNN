#!/bin/bash
set -euo pipefail
source /data/env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root=/data/Baidu_HIT_CiNN/ppocrv4_server_rec/results/alignment-2026-12-09
script=/data/Baidu_HIT_CiNN/ppocrv4_server_rec/probe_batchnorm.py
python "$script" --device metax_gpu:0 --fixture "$root/bn-fixture.npz" --capture --ocr "$root/ocr-source" --initial /data/Baidu_HIT_CiNN/ppocrv4_server_rec/results/alignment-diagnostic-2026-12-09/fixture/initial.pdparams --batch "$root/batches/train/00001.npz" > "$root/bn-capture.log" 2>&1
for mode in dynamic cinn; do
 for impl in native centered; do
  python "$script" --device metax_gpu:0 --fixture "$root/bn-fixture.npz" --mode "$mode" --implementation "$impl" --output "$root/bn-$mode-$impl.json" > "$root/bn-$mode-$impl.log" 2>&1
 done
done

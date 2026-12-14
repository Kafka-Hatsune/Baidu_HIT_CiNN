#!/usr/bin/env bash
# Run with an absolute output path from the model directory.
set -euo pipefail
out=${1:?pass a new directory}
mkdir -p "$out"
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
unset MCDNN_USE_DETERMINISTIC_ALGO
for kind in capture standard deterministic; do
    [[ ! -e "$out/$kind" && ! -e "$out/$kind.log" ]] || exit 3
    args=()
    level=0
    if [[ "$kind" != capture ]]; then
        level=3
        args=(--replay "$out/capture")
    fi
    if [[ "$kind" == deterministic ]]; then
        export MCDNN_USE_DETERMINISTIC_ALGO=1
    fi
    rc=0
    GLOG_v=$level python diagnostics/audit_conv_backward.py --output "$out/$kind" "${args[@]}" 2>&1 |
        awk '!/^I[0-9][0-9][0-9][0-9] / || /filter algo:|data algo:|CustomDevice: |STATIC INIT|CUSTOM_DEVICE_ROOT/' > "$out/$kind.log" || rc=$?
    echo "$rc" > "$out/$kind.exit"
    echo "$kind exit $rc"
    if ((rc != 0)); then
        exit "$rc"
    fi
    grep -q '^CONV_' "$out/$kind.log"
done

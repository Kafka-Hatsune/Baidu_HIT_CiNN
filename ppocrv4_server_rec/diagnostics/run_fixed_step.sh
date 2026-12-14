#!/usr/bin/env bash
# Run from this model's directory in a fresh MetaX environment.
set -euo pipefail
out=${1:?pass a new directory}
shift
mkdir -p "$out"
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
if [[ $# == 0 ]]; then
    set -- dynamic cinn grid-off
fi
for mode in "$@"; do
    [[ ! -e "$out/$mode" && ! -e "$out/$mode.log" ]] || exit 3
    level=0
    if [[ "$mode" != dynamic ]]; then
        level=3
    fi
    rc=0
    GLOG_v=$level python diagnostics/audit_fixed_step.py --mode "$mode" --output "$out/$mode" --batch-index 1 2>&1 |
        awk '!/^I[0-9][0-9][0-9][0-9] / || /Launching kernel on |ompiling subgraph with CINN backend|CustomDevice: |STATIC INIT|use_cinn|grid_reduce|CUSTOM_DEVICE_ROOT/' > "$out/$mode.log" || rc=$?
    echo "$rc" > "$out/$mode.exit"
    echo "$mode exit $rc"
    if ((rc != 0)); then
        exit "$rc"
    fi
    grep -q '^AUDIT_COMPLETE 4' "$out/$mode.log"
done

#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 || ( $2 != metax-c500 && $2 != a100 ) ]]; then
    echo 'Usage: bash run_bn_comparison.sh NEW_RESULTS_ROOT {metax-c500|a100}' >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "$1"
root=$(cd -- "$1" && pwd)
platform=$2
for policy in off on; do
    [[ ! -e "$root/$policy/$platform" ]] || { echo "Already exists: $root/$policy/$platform" >&2; exit 2; }
done
status=0
for policy in off on; do
    export YOLO11_BN_FORWARD_BLACKLIST=$policy RESULTS_DIR="$root/$policy/$platform"
    mkdir -p "$RESULTS_DIR"
    for entry in run_model.sh run_model_cinn.sh; do
        if bash "$here/$entry"; then
            rc=0
        else
            rc=$?
            status=$rc
        fi
        echo "$rc" > "$RESULTS_DIR/$entry.exit"
    done
done
exit "$status"

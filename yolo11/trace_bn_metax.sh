#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 || ( $2 != on && $2 != off ) || ( $3 != train && $3 != infer ) ]]; then
    echo 'Usage: bash trace_bn_metax.sh NEW_DIR {off|on} {train|infer}' >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mkdir "$1"
export RESULTS_DIR
RESULTS_DIR=$(cd -- "$1" && pwd)
export YOLO11_BN_FORWARD_BLACKLIST=$2 TASK=$3
export TRAIN_WARMUP=0 TRAIN_ITERS=1 INFER_WARMUP=0 INFER_ITERS=1
# Capture the same process's PIR fusion groups, device source and actual JIT launches.
export GLOG_v=6 GLOG_logtostderr=1 FLAGS_print_ir=true
unset GLOG_vmodule
export FLAGS_cinn_source_code_save_path="$RESULTS_DIR/generated.cu"
printf '%s\n' "GLOG_v=$GLOG_v" "FLAGS_print_ir=$FLAGS_print_ir" \
    "FLAGS_cinn_source_code_save_path=$FLAGS_cinn_source_code_save_path" \
    "YOLO11_BN_FORWARD_BLACKLIST=$2" "TASK=$3" > "$RESULTS_DIR/trace-settings.txt"
status=0
bash "$here/run_model_cinn.sh" > /dev/null 2>"$RESULTS_DIR/launcher-stderr.log" || status=$?
log="$RESULTS_DIR/cinn-$TASK/run.log"
if [[ -s "$log" ]]; then
    gzip -6 "$log"
fi
if [[ -s "$FLAGS_cinn_source_code_save_path" ]]; then
    gzip -6 "$FLAGS_cinn_source_code_save_path"
fi
echo "$status" > "$RESULTS_DIR/trace.exit"
exit "$status"

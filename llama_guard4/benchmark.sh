#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export MODE=${1:?Usage: ./benchmark.sh dynamic|cinn [train|infer|all]}
export TASK=${2:-all}
export RESULTS_DIR=${RESULTS_DIR:-$here/results/benchmark}
# This entry always uses the benchmark's deterministic initial weights.
unset CHECKPOINT_DIR
exec bash "$here/run_model_common.sh"

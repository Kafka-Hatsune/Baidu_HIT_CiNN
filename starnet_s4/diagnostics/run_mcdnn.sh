#!/usr/bin/env bash
# A capture.json alone is enough for the synthetic regression.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
capture=${1:?pass a capture directory}
out=${2:?pass a new output directory}
maca=${MACA_PATH:-/opt/maca}
mkdir -p "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MCDNN_TF32_OVERRIDE=0 CUDA_VISIBLE_DEVICES=0
g++ -O2 -fPIC -shared -std=c++17 -I"$maca/include" "$src/mcdnn_filter_repro.cc" \
    -o "$out/filter.so" -L"$maca/lib" -Wl,-rpath,"$maca/lib" -lmcdnn -lmcruntime
for data in synthetic real; do
    args=()
    if [[ "$data" == synthetic ]]; then
        args=(--synthetic)
    elif [[ ! -f "$capture/conv.npz" ]]; then
        echo "Real tensors unavailable. Use run_conv_backward.sh to capture them."
        continue
    fi
    for setting in default deterministic; do
        unset MCDNN_USE_DETERMINISTIC_ALGO
        if [[ "$setting" == deterministic ]]; then
            export MCDNN_USE_DETERMINISTIC_ALGO=1
        fi
        dest="$out/$data-$setting"
        [[ ! -e "$dest.log" ]] || exit 3
        python "$src/compare_mcdnn.py" --capture "$capture" --library "$out/filter.so" \
            --output "$dest.json" "${args[@]}" > "$dest.log" 2>&1
        grep '^NATIVE_RESULT' "$dest.log"
    done
done

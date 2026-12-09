#!/usr/bin/env bash
# Source the platform's env.sh first. Install only into an isolated target.
set -euo pipefail
platform=${1:?Usage: setup_triton.sh a100\|metax-c500 /absolute/deps /absolute/setup-logs}
target=${2:?Specify an empty dependency directory}
logs=${3:?Specify a setup log directory}
case "$platform" in
    a100) version=3.6.0; index=https://pypi.org/simple ;;
    metax-c500) version=3.6.0+metax3.8.3.1; index=https://repos.metax-tech.com/r/maca-pypi/simple ;;
    *) echo 'Expected a100 or metax-c500' >&2; exit 2 ;;
esac
[[ $target = /* && $logs = /* ]] || { echo 'Use absolute paths' >&2; exit 2; }
[[ ! -e $target ]] || { echo 'Dependency target must not already exist' >&2; exit 2; }
mkdir -p "$logs"
"${PYTHON_BIN:-python}" -m pip --isolated install --no-deps --target "$target" \
    "triton==$version" --index-url "$index" 2>&1 | tee "$logs/install-triton.log"
"${PYTHON_BIN:-python}" -m pip --isolated install --no-deps --target "$target" \
    use-triton-in-paddle==0.1.0 --index-url https://pypi.org/simple 2>&1 | tee "$logs/install-bridge.log"
if [[ $platform == metax-c500 ]]; then
    # The vendor's MacaDriver queries torch.cuda; the upstream Paddle bridge
    # patches only the NVIDIA/AMD driver imports.
    "${PYTHON_BIN:-python}" -m pip --isolated install --no-deps --target "$target" \
        'torch==2.10.0+metax3.8.3.1' --index-url "$index" 2>&1 | tee "$logs/install-torch.log"
fi
PYTHONPATH="$target${PYTHONPATH:+:$PYTHONPATH}" "${PYTHON_BIN:-python}" -c \
    'import use_triton_in_paddle as bridge; bridge.make_triton_compatible_with_paddle()' \
    2>&1 | tee "$logs/bridge-bootstrap.log"

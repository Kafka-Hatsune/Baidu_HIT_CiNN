#!/usr/bin/env bash
exec bash "$(dirname "$0")/benchmark.sh" cinn "${TASK:-all}"

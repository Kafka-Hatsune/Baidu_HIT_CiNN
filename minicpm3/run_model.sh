#!/usr/bin/env bash
exec bash "$(dirname "$0")/benchmark.sh" dynamic "${TASK:-all}"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-6}"
export HF_HUB_OFFLINE=1
exec "${PYTHON_BIN:-python}" -u scripts/history_experiment.py "$@"

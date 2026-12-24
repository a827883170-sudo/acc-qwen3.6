#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-6}"
export HF_HUB_OFFLINE=1
if [[ "${1:-}" == expand ]]; then
    shift
    exec "${PYTHON_BIN:-python}" -u scripts/lvbench_expand.py "$@"
fi
if [[ "${1:-}" == prune ]]; then
    shift
    exec "${PYTHON_BIN:-python}" -u scripts/lvbench_prune.py "$@"
fi
exec "${PYTHON_BIN:-python}" -u scripts/lvbench_p0.py "$@"

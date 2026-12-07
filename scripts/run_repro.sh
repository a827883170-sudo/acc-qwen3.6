#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
python_bin="${PYTHON_BIN:-python}"
if [[ "${1:-}" == --tiny ]]; then
    shift
    exec "$python_bin" -m repro.run "$@"
fi
model="${MODEL_DIR:-/home/huangboran/HERMES/models/Qwen3.5-4B}"
exec "$python_bin" -m repro.run --model "$model" "$@"

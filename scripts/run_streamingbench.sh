#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
exec "${PYTHON_BIN:-python}" -m repro.benchmark \
  --dataset "${DATASET_DIR:-/home/huangboran/jiasu/StreamingBench}" \
  --model "${MODEL_DIR:-/home/huangboran/HERMES/models/Qwen3.5-4B}" "$@"

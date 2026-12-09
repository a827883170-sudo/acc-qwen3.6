#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
if [[ "${1:-}" == --tiny ]]; then
    shift
    exec "${PYTHON_BIN:-python}" -m repro.performance "$@"
fi
exec "${PYTHON_BIN:-python}" -m repro.performance \
    --model "${MODEL_DIR:-/home/huangboran/HERMES/models/Qwen3.5-4B}" \
    --video "${VIDEO_PATH:-/home/huangboran/jiasu/StreamingBench/Real_Time_Visual_Understanding/sample_1/video.mp4}" "$@"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-6}"
out="${RESULT_DIR:-results/full-stream-pairs}"
mkdir -p "$out"
exec 9>"$out/.lock"
flock -n 9 || { echo "Output already in use: $out" >&2; exit 1; }
"${PYTHON_BIN:-python}" -u -m repro.full_stream \
  --dataset "${DATASET_DIR:-/home/huangboran/jiasu/StreamingBench}" \
  --model "${MODEL_DIR:-/home/huangboran/HERMES/models/Qwen3.5-4B}" \
  --out "$out" "$@" 2>&1 | tee -a "$out/run.log"

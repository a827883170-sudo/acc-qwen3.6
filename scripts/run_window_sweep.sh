#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-6}"
out="${RESULT_DIR:-results/window-sweep}"
mkdir -p "$out"
# Avoid two simultaneous writers or duplicate GPU work on restart.
exec 9>"$out/.lock"
flock -n 9 || { echo "Another sweep is writing to $out" >&2; exit 1; }
"${PYTHON_BIN:-python}" -u -m repro.window_sweep \
  --dataset "${DATASET_DIR:-/home/huangboran/jiasu/StreamingBench}" \
  --model "${MODEL_DIR:-/home/huangboran/HERMES/models/Qwen3.5-4B}" \
  --out "$out" --count "${N_VIDEOS:-10}" --seed "${SEED:-7}" 2>&1 | tee -a "$out/run.log"

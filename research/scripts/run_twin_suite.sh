#!/usr/bin/env bash
# =============================================================================
# Neura Twin Research — amendment-v2 Digital-Twin suite runner.
#
#   bash scripts/run_twin_suite.sh
#
# Runs the personalised twin experiment (main + feature ablations) on the
# real StudentLife corpus. Every GPU stage goes through launch_dgx.sh, so
# the two-GPU cap and the one-experiment lock apply. Idempotent: a result
# file that already exists is skipped, so the script resumes after crashes.
#
# Set CUDA_VISIBLE_DEVICES before calling to pin the GPU:
#   CUDA_VISIBLE_DEVICES=1 bash scripts/run_twin_suite.sh
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON_BIN:-python3}"
OUT_DIR="results/twin_suite"
mkdir -p "$OUT_DIR" logs results/stages
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

run_stage() {  # run_stage MARKER -- command...
  local marker="$1"; shift; shift
  if [[ -f "results/stages/$marker.done" ]]; then
    echo "[skip] $marker (marker present)"
    return 0
  fi
  echo "[run ] $marker"
  if "$@" 2>&1 | tee -a "logs/${marker}.log"; then
    touch "results/stages/$marker.done"
  else
    echo "FATAL: stage $marker failed — see logs/${marker}.log" >&2
    exit 1
  fi
}

[[ -f data/processed/observations.jsonl ]] || {
  echo "FATAL: data/processed/observations.jsonl missing — run scripts/ingest_studentlife.py first" >&2
  exit 2
}

run_stage twin_main bash scripts/launch_dgx.sh --gpus 1 --offline \
  --experiment twin_suite -- \
  "$PYTHON_BIN" -m neura_twin.cli run-twin \
  --observations data/processed/observations.jsonl \
  --out "$OUT_DIR/twin_results.json" \
  --horizons 1,3 --seeds 0,1,2,3,4 --epochs 30 \
  --device auto --root .

for ABLATION in sleep screen_phone_usage social_activity target_lags; do
  run_stage "twin_abl_${ABLATION}" bash scripts/launch_dgx.sh --gpus 1 --offline \
    --experiment "twin_abl_${ABLATION}" -- \
    "$PYTHON_BIN" -m neura_twin.cli run-twin \
    --observations data/processed/observations.jsonl \
    --out "$OUT_DIR/twin_results_abl_${ABLATION}.json" \
    --horizons 1 --seeds 0,1,2,3,4 --epochs 30 \
    --ablations "$ABLATION" \
    --device auto --root .
done

echo "== twin suite complete =="
ls -la "$OUT_DIR"

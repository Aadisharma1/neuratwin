#!/usr/bin/env bash
# =============================================================================
# Neura Twin Research — run everything, start to finish.
#
#   bash scripts/run_everything.sh
#
# Run this ON THE GPU MACHINE after cloning the repository. It is the only
# command needed: it installs the pinned environment, fetches what may be
# fetched (asking for tokens when something gated is needed), ingests the
# StudentLife corpus, verifies the test suite, runs the CPU smoke pipeline,
# then the primary real-data forecasting suite and (when a base model was
# authorised) the Engine II QLoRA fine-tune, verifies every artefact, and
# pushes the results back to GitHub.
#
# Every stage is idempotent: a stage that already completed is skipped, so
# the script can be interrupted and re-run. Use --force to redo stages.
#
# Flags:
#   --cpu          run the real-data suite on CPU (slow; for dry inspection)
#   --gpus N       GPUs for the forecasting run (default 1, hard max 2)
#   --seeds LIST   comma-separated seeds (default 0,1,2,3,4)
#   --epochs N     forecasting epochs (default 30)
#   --no-push      do not push results to GitHub at the end
#   --no-engine2   skip the Engine II QLoRA fine-tune even with a token
#   --force        redo every stage even if its marker exists
#   --yes          non-interactive: never prompt; skip anything needing input
# =============================================================================
set -euo pipefail

REPO_URL="${NEURATWIN_REPO:-https://github.com/Aadisharma1/neuratwin.git}"
SEEDS="0,1,2,3,4"
EPOCHS=30
GPUS=1
DEVICE="cuda"
FORCE=0
ASSUME_YES=0
PUSH=1
RUN_ENGINE2=1

usage() { sed -n '2,26p' "$0"; exit "${1:-0}"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cpu) DEVICE="cpu"; shift;;
    --gpus) GPUS="$2"; shift 2;;
    --seeds) SEEDS="$2"; shift 2;;
    --epochs) EPOCHS="$2"; shift 2;;
    --no-push) PUSH=0; shift;;
    --no-engine2) RUN_ENGINE2=0; shift;;
    --force) FORCE=1; shift;;
    --yes) ASSUME_YES=1; shift;;
    -h|--help) usage 0;;
    *) echo "unknown argument: $1" >&2; usage 2;;
  esac
done

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
mkdir -p logs results/stages data/manifests
# Full determinism on CUDA >= 10.2: torch.use_deterministic_algorithms
# cannot cover cuBLAS GEMMs without this workspace config.
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="logs/run_everything_${RUN_STAMP}.log"

log()  { printf '\n\033[1;36m==> %s\033[0m\n' "$*" | tee -a "$LOG_FILE"; }
info() { printf '    %s\n' "$*" | tee -a "$LOG_FILE"; }
warn() { printf '\033[1;33m    WARNING:\033[0m %s\n' "$*" | tee -a "$LOG_FILE"; }
die()  { printf '\033[1;31mFATAL:\033[0m %s\n' "$*" | tee -a "$LOG_FILE" >&2; exit 1; }

stage_done() { [[ -f "results/stages/$1.done" ]]; }
mark_done()  { touch "results/stages/$1.done"; }
run_stage() {  # run_stage NAME -- command...
  local name="$1"; shift
  if stage_done "$name" && [[ "$FORCE" != 1 ]]; then
    log "[skip] $name (marker present; use --force to redo)"
    return 0
  fi
  log "[run ] $name"
  if "$@" 2>&1 | tee -a "$LOG_FILE"; then
    mark_done "$name"
  else
    die "stage $name failed — see ${LOG_FILE}. Fix the problem and re-run; completed stages are skipped."
  fi
}

ask() {  # ask VARNAME "prompt" — honours an already-set variable, honours --yes
  local var="$1" prompt="$2"
  if [[ -n "${!var:-}" ]]; then info "$var is already set; using it"; return 0; fi
  if [[ "$ASSUME_YES" == 1 ]]; then
    warn "$var is not set and --yes forbids prompting; affected stages are skipped"
    return 1
  fi
  read -r -p "$prompt" "$var" </dev/tty || return 1
  [[ -n "${!var:-}" ]]
}

{
  echo "=============================================================="
  echo " Neura Twin Research — one-script orchestration"
  echo " project root : ${PROJECT_ROOT}"
  echo " started      : ${RUN_STAMP}"
  echo " log          : ${LOG_FILE}"
  echo "=============================================================="
} | tee -a "$LOG_FILE"

# -----------------------------------------------------------------------------
log "S0/9 — environment sanity"
PYTHON_BIN="${PYTHON_BIN:-python3}"
command -v "$PYTHON_BIN" >/dev/null || die "python3 not found; export PYTHON_BIN=/path/to/python"
[[ -f pyproject.toml ]] || die "not in the repository root (${PROJECT_ROOT})"
if command -v nvidia-smi >/dev/null 2>&1; then
  info "GPU(s) visible: $(nvidia-smi --query-gpu=name --format=csv,noheader | tr '\n' ';')"
else
  warn "nvidia-smi not found — continuing with device=${DEVICE}"
  if [[ "$DEVICE" == "cuda" ]]; then
    DEVICE="cpu"
    warn "falling back to CPU"
  fi
fi

# -----------------------------------------------------------------------------
log "S1/9 — tokens (asked once, used everywhere)"
HF_TOKEN="${HF_TOKEN:-}"
if ask HF_TOKEN "Hugging Face token for the gated Llama-3-8B weights (https://huggingface.co/meta-llama/Meta-Llama-3-8B) [Enter to skip Engine II]: "; then
  export HF_TOKEN
  info "HF_TOKEN accepted (length ${#HF_TOKEN})"
else
  RUN_ENGINE2=0
  warn "no HF_TOKEN — the forecasting suite runs in full; Engine II is skipped"
fi

# -----------------------------------------------------------------------------
log "S2/9 — pinned environment (wheels)"
run_stage S2_wheels bash scripts/setup_cluster.sh --stage wheels

# -----------------------------------------------------------------------------
log "S3/9 — datasets (StudentLife is public; downloads only what is missing)"
run_stage S3_studentlife "$PYTHON_BIN" scripts/ingest_studentlife.py
[[ -f data/manifests/dataset_fingerprint.txt ]] \
  || die "the StudentLife fingerprint is missing; the ingestion stage did not complete"
DATASET_FINGERPRINT="$(tr -d '[:space:]' < data/manifests/dataset_fingerprint.txt)"
info "dataset fingerprint: ${DATASET_FINGERPRINT}"
if [[ "$RUN_ENGINE2" == 1 ]]; then
  log "S3b/9 — ESConv corpus (Engine II's data; downloaded separately)"
  run_stage S3_esconv bash scripts/setup_cluster.sh --stage dataset
else
  info "ESConv skipped (Engine II is not running)"
fi

# -----------------------------------------------------------------------------
log "S4/9 — test suite (must be green before any experiment runs)"
run_stage S4_tests "$PYTHON_BIN" -m pytest tests/ -q

# -----------------------------------------------------------------------------
log "S5/9 — CPU smoke pipeline (synthetic; proves the code paths)"
run_stage S5_smoke "$PYTHON_BIN" scripts/run_cpu_smoke.py

# -----------------------------------------------------------------------------
log "S6/9 — base model for Engine II"
if [[ "$RUN_ENGINE2" == 1 ]]; then
  run_stage S6_model bash scripts/setup_cluster.sh --stage model
else
  info "skipped (no HF_TOKEN or --no-engine2)"
fi

# -----------------------------------------------------------------------------
log "S6b/9 — GPU preflight (non-fatal: a CPU box continues with --cpu)"
if stage_done S6b_gpupreflight && [[ "$FORCE" != 1 ]]; then
  log "[skip] S6b_gpupreflight (marker present)"
else
  if "$PYTHON_BIN" scripts/preflight.py --gpu --gpus "$GPUS" 2>&1 | tee -a "$LOG_FILE"; then
    mark_done S6b_gpupreflight
  else
    warn "GPU preflight reported problems; continuing — the runs will fail loudly if the environment is truly unusable"
  fi
fi

# -----------------------------------------------------------------------------
# From here on, every GPU stage goes through scripts/launch_dgx.sh: that is
# where the two-GPU cap, the one-experiment process lock, and the
# scheduler-aware device masking live. Calling the experiment CLIs directly
# would bypass the project's hard limits.

# -----------------------------------------------------------------------------
log "S7/9 — primary real-data forecasting suite (StudentLife, gate-checked)"
run_stage S7_forecast bash scripts/launch_dgx.sh \
  --gpus "$GPUS" \
  --offline \
  --experiment "forecast_studentlife" \
  -- "$PYTHON_BIN" -m neura_twin.cli run-forecasting \
  --schema studentlife \
  --mode primary_real_data \
  --manifest data/manifests/provenance.json \
  --split-manifest data/processed/split_manifest.json \
  --expected-fingerprint "$DATASET_FINGERPRINT" \
  --seeds "$SEEDS" \
  --epochs "$EPOCHS" \
  --device "$DEVICE" \
  --root . \
  --out results/forecast_summary.json

# -----------------------------------------------------------------------------
log "S8/9 — Engine II QLoRA fine-tune (conditional generator)"
if [[ "$RUN_ENGINE2" == 1 ]] && stage_done S6_model; then
  run_stage S8_engine2 bash scripts/launch_dgx.sh \
    --gpus "$GPUS" \
    --offline \
    --experiment "engine2_qlora" \
    -- "$PYTHON_BIN" -m neura_twin.cli train-engine-ii \
    --esconv data/esconv \
    --model models/llama3-8b-base \
    --adapter artifacts/adapters/aura \
    --out results/engine2 \
    --device auto \
    --seed 20261022
else
  info "skipped (Engine II needs the gated base model and a Hugging Face token)"
fi

# -----------------------------------------------------------------------------
log "S8b/9 — coupling + safety evaluation (the five conditioning arms)"
if [[ "$RUN_ENGINE2" == 1 ]] && stage_done S8_engine2; then
  run_stage S8b_coupling bash scripts/launch_dgx.sh \
    --gpus "$GPUS" \
    --offline \
    --experiment "coupling_eval" \
    -- "$PYTHON_BIN" scripts/run_generation_eval.py \
    --model models/llama3-8b-base \
    --adapter artifacts/adapters/aura \
    --out results/coupling/coupling_eval.json \
    --device auto \
    --full-responses
else
  info "skipped (the coupling evaluation needs the fine-tuned adapter from S8)"
fi

# -----------------------------------------------------------------------------
log "S9/9 — verify artefacts and push results to GitHub"
VERIFY_OK=1
# The launcher stages runs under results/<experiment>_<timestamp>_<pid>/;
# the verifiable training artefacts live in the per-seed suite directories.
for run_dir in results/forecast_tst_s*; do
  [[ -d "$run_dir" ]] || continue
  if ! "$PYTHON_BIN" -m neura_twin.cli verify "$run_dir" 2>&1 | tee -a "$LOG_FILE"; then
    VERIFY_OK=0
    warn "artefact verification failed for ${run_dir}"
  fi
done
[[ "$VERIFY_OK" == 1 ]] \
  || warn "some artefacts did not verify; the push below still contains the raw evidence"

if [[ "$PUSH" == 1 ]]; then
  git remote get-url origin >/dev/null 2>&1 || git remote add origin "$REPO_URL"
  if ! git config user.name >/dev/null 2>&1 || ! git config user.email >/dev/null 2>&1; then
    warn "git user.name/user.email is unset; configure git before pushing"
    PUSH=0
  fi
fi
if [[ "$PUSH" == 1 ]]; then
  git add -A
  git commit -m "run: orchestration results (${RUN_STAMP})" 2>&1 | tee -a "$LOG_FILE" \
    || info "nothing new to commit"
  if git push -u origin HEAD 2>&1 | tee -a "$LOG_FILE"; then
    info "results pushed to $(git remote get-url origin)"
  else
    warn "git push failed — authenticate this machine (gh auth login, or a personal access token) and run: git push -u origin HEAD"
  fi
fi

{
  echo ""
  echo "=============================================================="
  echo " Done. Artefacts:"
  echo "   results/forecast_summary.json        primary forecasting aggregate"
  echo "   results/forecast_<seed>/             per-seed metrics + predictions"
  echo "   results/smoke/                       synthetic CPU pipeline evidence"
  echo "   results/ingest_studentlife.json      corpus inventory + fingerprint"
  echo "   data/manifests/provenance.json       the manifest the gate enforced"
  echo "   results/engine2/                     Engine II (only when it ran)"
  echo "   ${LOG_FILE}"
  echo "=============================================================="
} | tee -a "$LOG_FILE"

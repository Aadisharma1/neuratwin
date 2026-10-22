#!/usr/bin/env bash
# =============================================================================
# Neura Twin Research — canonical DGX A100 launcher.
#
#   bash scripts/launch_dgx.sh --gpus 2 --resume --offline
#
# The launcher enforces the project's hard limits:
#   * never more than two GPUs;
#   * never more than one active project GPU experiment (process lock);
#   * never overrides a scheduler-assigned device mapping;
#   * never reaches the network when --offline is passed.
#
# It does NOT submit jobs to a scheduler. If the cluster uses one, submit
# scripts/launch_dgx.slurm and run this script inside the allocation.
# =============================================================================
set -euo pipefail

GPUS=1
RESUME=0
OFFLINE=0
DRY_RUN=0
EXPERIMENT=""
SEED=""
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage: bash scripts/launch_dgx.sh [options] -- <command>

Options:
  --gpus N        Number of GPUs to use (1 or 2). Default 1.
  --resume        Resume from the most recent valid checkpoint.
  --offline       Force offline mode (no network, local model paths only).
  --dry-run       Print the resolved plan and exit without running.
  --experiment E  Experiment name to record in the run manifest.
  --seed S        Seed to record in the run manifest.
  -h, --help      Show this message.

Examples:
  bash scripts/launch_dgx.sh --gpus 2 --resume --offline -- \
      python -m neura_twin.cli preflight --gpu --gpus 2
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus) GPUS="$2"; shift 2;;
    --resume) RESUME=1; shift;;
    --offline) OFFLINE=1; shift;;
    --dry-run) DRY_RUN=1; shift;;
    --experiment) EXPERIMENT="$2"; shift 2;;
    --seed) SEED="$2"; shift 2;;
    -h|--help) usage; exit 0;;
    --) shift; EXTRA_ARGS=("$@"); break;;
    *) echo "unknown argument: $1" >&2; usage; exit 2;;
  esac
done

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# --- Hard limit: never more than two GPUs -----------------------------------
if ! [[ "$GPUS" =~ ^[0-9]+$ ]] || [[ "$GPUS" -lt 1 ]] || [[ "$GPUS" -gt 2 ]]; then
  cat >&2 <<EOF
ERROR: --gpus must be 1 or 2 (got "${GPUS}").

This project is permitted to use at most two GPUs. If you need more than
two devices, that is a different experiment and a different authorisation.

Next command:  bash scripts/launch_dgx.sh --gpus 2 --dry-run -- <command>
EOF
  exit 2
fi

# --- Offline mode -----------------------------------------------------------
if [[ "$OFFLINE" -eq 1 ]]; then
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  export HF_DATASETS_OFFLINE=1
  export HF_HUB_DISABLE_TELEMETRY=1
  export NO_PROXY='*'
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
  export TOKENIZERS_PARALLELISM=false
fi

# --- Scheduler awareness ----------------------------------------------------
# If a scheduler assigned devices, CUDA_VISIBLE_DEVICES already reflects the
# allocation. It is NEVER widened. It may be NARROWED: the project is
# permitted to use at most two devices, so an allocation of four must be
# masked down to two rather than left visible to the child.
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  VISIBLE="${CUDA_VISIBLE_DEVICES}"
  COMMA_COUNT=$(awk -F',' '{print NF}' <<< "$VISIBLE")
  echo "[launcher] scheduler allocation detected: CUDA_VISIBLE_DEVICES=${VISIBLE}"
  if [[ "$COMMA_COUNT" -lt "$GPUS" ]]; then
    cat >&2 <<EOF
ERROR: the allocation exposes ${COMMA_COUNT} GPU(s) but ${GPUS} were requested.

The scheduler's assignment is authoritative and is not overridden. Request a
larger allocation, or lower --gpus.

Next command:  bash scripts/launch_dgx.sh --gpus ${COMMA_COUNT} -- <command>
EOF
    exit 3
  fi
  if [[ "$COMMA_COUNT" -gt 2 ]]; then
    # Narrow to the first two *assigned* devices. The scheduler's mapping is
    # preserved; only the count is reduced to what the project may use.
    NARROWED=$(awk -F',' '{print $1","$2}' <<< "$VISIBLE")
    echo "[launcher] allocation exposes ${COMMA_COUNT} GPUs; narrowing the" \
         "process to ${NARROWED} (project limit: 2)"
    export CUDA_VISIBLE_DEVICES="$NARROWED"
  fi
else
  if [[ "$GPUS" -gt 1 ]]; then
    echo "[launcher] no scheduler allocation detected; using local device 0..$((GPUS-1))."
    export CUDA_VISIBLE_DEVICES="0,$((GPUS-1))"
  else
    export CUDA_VISIBLE_DEVICES="0"
  fi
fi

# --- One active project GPU experiment --------------------------------------
# The lock is a DIRECTORY: mkdir is atomic, so two simultaneous launches
# cannot both observe an absent lock and both proceed. A lock FILE written
# with `>` is not atomic and loses that race.
LOCK_DIR="${NEURA_LOCK_FILE:-$PROJECT_ROOT/results/.gpu_experiment.lock}"
LOCK_DIR="${LOCK_DIR%.lock}.lock.d"
mkdir -p "$(dirname "$LOCK_DIR")"
if ! mkdir "$LOCK_DIR" 2>/dev/null; then
  OWNER_PID="$(cat "$LOCK_DIR/pid" 2>/dev/null || echo '?')"
  OWNER_RUN="$(cat "$LOCK_DIR/run" 2>/dev/null || echo '?')"
  if [[ "$OWNER_PID" =~ ^[0-9]+$ ]] && kill -0 "$OWNER_PID" 2>/dev/null; then
    cat >&2 <<EOF
ERROR: another GPU experiment is running (pid ${OWNER_PID}, run ${OWNER_RUN}).

Only one project GPU experiment may run at a time. Wait for it to finish.

Next command:  wait, then re-run this command
EOF
    exit 4
  fi
  echo "[launcher] removing stale lock from pid ${OWNER_PID} (process is not running)"
  rm -rf "$LOCK_DIR"
  mkdir "$LOCK_DIR" || { echo "ERROR: could not acquire the lock at ${LOCK_DIR}" >&2; exit 4; }
fi
echo $$ > "$LOCK_DIR/pid"

cleanup() {
  # Release only the lock this process owns.
  if [[ -f "$LOCK_DIR/pid" ]] && [[ "$(cat "$LOCK_DIR/pid" 2>/dev/null)" == "$$" ]]; then
    rm -rf "$LOCK_DIR"
  fi
}
trap cleanup EXIT

# --- Run identity -----------------------------------------------------------
RUN_ID="${EXPERIMENT:-adhoc}_$(date +%Y%m%dT%H%M%S)_$$"
RESULTS_DIR="$PROJECT_ROOT/results/$RUN_ID"
mkdir -p "$RESULTS_DIR" "$PROJECT_ROOT/logs"

{
  echo "run_id=$RUN_ID"
  echo "gpus=$GPUS"
  echo "resume=$RESUME"
  echo "offline=$OFFLINE"
  echo "experiment=${EXPERIMENT:-adhoc}"
  echo "seed=${SEED:-unset}"
  echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-unset}"
  echo "started_at=$(date -Is)"
  echo "command=${EXTRA_ARGS[*]:-<none>}"
} > "$RESULTS_DIR/run_context.env"

echo "[launcher] run id      : $RUN_ID"
echo "[launcher] gpus        : $GPUS (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset})"
echo "[launcher] offline     : $OFFLINE"
echo "[launcher] results dir : $RESULTS_DIR"
echo "[launcher] log file    : $PROJECT_ROOT/logs/${RUN_ID}.log"

if [[ "${#EXTRA_ARGS[@]}" -eq 0 ]]; then
  echo "[launcher] no command supplied; nothing to run."
  echo "[launcher] example: bash scripts/launch_dgx.sh --gpus $GPUS -- python -m neura_twin.cli preflight --gpu --gpus $GPUS"
  exit 0
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[launcher] dry run; command was: ${EXTRA_ARGS[*]}"
  exit 0
fi

# --- Execute ----------------------------------------------------------------
set +e
"${EXTRA_ARGS[@]}" 2>&1 | tee "$PROJECT_ROOT/logs/${RUN_ID}.log"
STATUS=${PIPESTATUS[0]}
set -e

{
  echo "ended_at=$(date -Is)"
  echo "exit_status=$STATUS"
} >> "$RESULTS_DIR/run_context.env"

if [[ "$STATUS" -ne 0 ]]; then
  cat >&2 <<EOF
The command failed with exit status ${STATUS}.

Diagnostic tail : $PROJECT_ROOT/logs/${RUN_ID}.log
Run context     : $RESULTS_DIR/run_context.env

Next command: inspect the log tail, then re-run with --resume if the run
had already started training.
EOF
  exit "$STATUS"
fi

echo "[launcher] completed successfully. Verify with:"
echo "  python scripts/verify_results.py $RESULTS_DIR"

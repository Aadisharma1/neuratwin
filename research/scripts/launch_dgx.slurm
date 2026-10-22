#!/usr/bin/env bash
# =============================================================================
# Neura Twin Research — Slurm submission script.
#
# The partition, account, and queue are deliberately NOT hard-coded: they
# must be set by whoever administers the cluster. Override them on the
# command line, e.g.
#
#   sbatch --partition=research --account=my-lab \
#          scripts/launch_dgx.slurm --gpus 2 -- python -m neura_twin.cli preflight --gpu --gpus 2
#
# The script requests exactly the number of GPUs asked for, and the
# launcher (launch_dgx.sh) independently refuses to use more than two.
# =============================================================================
#SBATCH --job-name=neura-twin
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm-%j.out
#SBATCH --error=logs/slurm-%j.err
# --partition / --account / --qos are intentionally unset.

set -euo pipefail

GPUS=1
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus) GPUS="$2"; shift 2;;
    --) shift; EXTRA_ARGS=("$@"); break;;
    *) EXTRA_ARGS+=("$1"); shift;;
  esac
done

if ! [[ "$GPUS" =~ ^[0-9]+$ ]] || [[ "$GPUS" -lt 1 ]] || [[ "$GPUS" -gt 2 ]]; then
  echo "ERROR: --gpus must be 1 or 2 (got '${GPUS}')." >&2
  echo "The project is limited to two GPUs; submit a separate request for more." >&2
  exit 2
fi

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$PROJECT_ROOT"
mkdir -p logs results

echo "[slurm] job ${SLURM_JOB_ID:-unknown} on $(hostname)"
echo "[slurm] allocated GPUs: ${SLURM_JOB_GPUS:-unknown} (${SLURM_GPUS:-unset})"

# Do not request more devices than the job was granted.
if [[ -n "${SLURM_JOB_GPUS:-}" && "$SLURM_JOB_GPUS" != "null" ]]; then
  ALLOCATED_GPUS="${SLURM_JOB_GPUS%%,*}"
  if [[ "$ALLOCATED_GPUS" -lt "$GPUS" ]]; then
    echo "[slurm] WARNING: the allocation grants ${ALLOCATED_GPUS} GPU(s) but ${GPUS} were requested." >&2
    echo "[slurm] the launcher will refuse to start in this case." >&2
  fi
fi

bash scripts/launch_dgx.sh --gpus "$GPUS" --offline -- "${EXTRA_ARGS[@]:-true}"

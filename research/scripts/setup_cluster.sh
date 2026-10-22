#!/usr/bin/env bash
# =============================================================================
# Neura Twin Research — cluster setup.
#
# Run this ON THE GPU MACHINE, after cloning the repository:
#
#   git clone <your-repo> neura_twin_research && cd neura_twin_research
#   bash scripts/setup_cluster.sh --stage all
#
# This is the only script in the project that downloads anything, and it is
# explicit: nothing in `src/` fetches a model, a dataset, or a wheel at
# import or during a run. The development machine stays offline; the
# cluster fetches once, deliberately, and records what it fetched.
#
# Stages
#   wheels   the pinned Python packages (CUDA 12.1 build of torch)
#   model    the base language model, into models/llama3-8b-base
#   dataset  the public ESConv corpus, into data/esconv
#   all      every stage above, in order
#
# What CANNOT be downloaded: the GLOBEM corpus is under a registered
# data-use agreement. Place it at data/raw/ yourself; the setup script will
# tell you what it expects and will refuse to pretend it fetched it.
# =============================================================================
set -euo pipefail

STAGE="all"
BASE_MODEL_REPO="meta-llama/Meta-Llama-3-8B"
MODEL_DIR="models/llama3-8b-base"
DATASET_DIR="data/esconv"
TORCH_INDEX="https://download.pytorch.org/whl/cu121"
PYTHON_BIN="${PYTHON_BIN:-python3}"

usage() {
  sed -n '2,30p' "$0"
  exit "${1:-0}"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage) STAGE="$2"; shift 2;;
    --model-dir) MODEL_DIR="$2"; shift 2;;
    --dataset-dir) DATASET_DIR="$2"; shift 2;;
    --base-model) BASE_MODEL_REPO="$2"; shift 2;;
    -h|--help) usage 0;;
    *) echo "unknown argument: $1" >&2; usage 2;;
  esac
done

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
mkdir -p models data results logs

echo "=============================================================="
echo " Neura Twin Research — cluster setup (stage: ${STAGE})"
echo " project root: ${PROJECT_ROOT}"
echo "=============================================================="

# -----------------------------------------------------------------------------
install_wheels() {
  echo "==> [wheels] installing the pinned Python packages"
  echo "    torch comes from the CUDA 12.1 index: ${TORCH_INDEX}"
  "${PYTHON_BIN}" -m pip install --upgrade pip
  # The core (CPU-light) dependencies first, so a failure here is legible.
  "${PYTHON_BIN}" -m pip install -r requirements/core.txt
  # The CUDA build of torch, explicitly.
  "${PYTHON_BIN}" -m pip install --index-url "${TORCH_INDEX}" \
      -r requirements/gpu.txt
  # Engine II's stack.
  "${PYTHON_BIN}" -m pip install -r requirements/optional_llm.txt
  # bitsandbytes needs the matching CUDA build; it is optional and its
  # absence only disables the 4-bit path.
  if ! "${PYTHON_BIN}" -c "import bitsandbytes" >/dev/null 2>&1; then
    echo "    bitsandbytes is not installed; the 4-bit NF4 path will be"
    echo "    unavailable and the backend will say so. To enable it:"
    echo "      pip install bitsandbytes --index-url ${TORCH_INDEX}"
  fi
  "${PYTHON_BIN}" -m pip install -e . --no-deps
  echo "    [wheels] done"
}

# -----------------------------------------------------------------------------
download_model() {
  echo "==> [model] downloading ${BASE_MODEL_REPO} into ${MODEL_DIR}"
  if [[ -z "${HF_TOKEN:-}" ]]; then
    cat >&2 <<EOF
ERROR: HF_TOKEN is not set.

${BASE_MODEL_REPO} is a gated repository. Request access at
  https://huggingface.co/${BASE_MODEL_REPO}
then export a token that carries that access:
  export HF_TOKEN=hf_xxx
and re-run this stage.

The licence of the weights is separate from the licences of the libraries
in requirements/. Confirm that your intended use satisfies the model
licence before continuing; see docs/OFFLINE_AND_LICENSE_AUDIT.md.
EOF
    exit 3
  fi
  "${PYTHON_BIN}" -m pip install --quiet "huggingface_hub[cli]"
  "${PYTHON_BIN}" -c "
from huggingface_hub import snapshot_download
path = snapshot_download(
    repo_id='${BASE_MODEL_REPO}',
    local_dir='${MODEL_DIR}',
    token='${HF_TOKEN}',
)
print('    model staged at', path)
"
  echo "    [model] done"
}

# -----------------------------------------------------------------------------
download_dataset() {
  echo "==> [dataset] downloading the public ESConv corpus into ${DATASET_DIR}"
  "${PYTHON_BIN}" -c "
from datasets import load_dataset
ds = load_dataset('thu-coai/ESConv')
ds.save_to_disk('${DATASET_DIR}')
print('    ESConv splits:', {k: len(v) for k, v in ds.items()})
"
  echo "    [dataset] done"
}

# -----------------------------------------------------------------------------
report() {
  echo
  echo "==> [report] what is now present"
  for path in models data/esconv data/raw; do
    if [[ -e "$path" ]]; then
      echo "    present: $path"
    else
      echo "    absent : $path"
    fi
  done
  cat <<'EOF'

    GLOBEM is not downloaded: it is under a registered data-use agreement.
    Place the authorised files under data/raw/ yourself, preserving their
    original structure, then audit them:

      python scripts/audit_data.py data/raw --out results/data_audit.json

    Record the resulting manifest under data/manifests/provenance.json.
    The provenance gate refuses a primary_real_data run without one.

    Next:
      python scripts/preflight.py --gpu --gpus 2
      bash scripts/launch_dgx.sh --gpus 2 --offline -- python -m neura_twin.cli preflight --gpu --gpus 2
EOF
}

case "$STAGE" in
  wheels)  install_wheels; report;;
  model)   download_model; report;;
  dataset) download_dataset; report;;
  all)     install_wheels; download_model; download_dataset; report;;
  *) echo "unknown stage: $STAGE (expected wheels|model|dataset|all)" >&2; exit 2;;
esac

# GPU Runbook — DGX A100 (2 × 40 GB)

**Audience:** the project owner, who executes cluster commands.
**Constraint:** you are the only bridge between this codebase and the
cluster. Nothing here assumes the agent can see the machine.

**Hardware reality.** The cluster's A100s have **40 GB** each, not the 80 GB
the original manuscript assumed. Every memory budget below targets 40 GB.
The original's "13.8 GB = 17.3 % of one A100" figure is void; on a 40 GB
device the same allocation is 34.5 %.

**Hard limits.** At most two GPUs, used simultaneously, by one experiment. At
most one project GPU experiment at a time. These are enforced by
`utils/resources.py` and `scripts/launch_dgx.sh`.

---

## 0. Deployment: clone, then run one setup script

The project is deployed by cloning the repository onto the GPU machine.
The **only** script that downloads anything is
`scripts/setup_cluster.sh`, and it is explicit and staged:

```bash
git clone <your-repo> neura_twin_research
cd neura_twin_research
bash scripts/setup_cluster.sh --stage all
```

The stages are, in order:

| Stage | What it fetches | Notes |
|---|---|---|
| `wheels` | the pinned Python packages, with the CUDA 12.1 build of torch | `pip install -r requirements/{core,gpu,optional_llm}.txt` |
| `model` | the base language model into `models/llama3-8b-base` | **gated**: needs `HF_TOKEN` with granted access |
| `dataset` | the public ESConv corpus into `data/esconv` | |

**GLOBEM is not downloaded by any script.** It is under a registered
data-use agreement, so an authorised human places it at `data/raw/`. The
setup script states this and then audits what it fetched.

Nothing inside `src/` downloads a model, a dataset, or a wheel at import
time or during a run, so a training run is hermetic and its inputs are
exactly the bytes the manifest records (decision D-21).

### 1.1 Alternative: staging the wheels on an internet-connected host

```bash
python -m venv staging-env && source staging-env/bin/activate
pip download -r requirements/gpu.txt -d wheels/          # CUDA 12.1 wheels
pip download -r requirements/optional_llm.txt -d wheels/ # Engine II stack
pip download -r requirements/core.txt -d wheels/          # numpy
```

Place the base model in a local directory and confirm its licence permits
your intended use:

```bash
huggingface-cli download meta-llama/Meta-Llama-3-8B \
    --local-dir models/llama3-8b-base --local-dir-use-symlinks False
```

Copy the authorised dataset into `data/raw/` and keep the original
structure. **Do not** commit it.

Transfer `wheels/`, `models/`, and `data/raw/` to the cluster.

### 1.2 On the cluster

```bash
python -m venv .venv && source .venv/bin/activate
pip install --no-index --find-links=wheels -r requirements/gpu.txt
pip install --no-index --find-links=wheels -r requirements/optional_llm.txt
pip install --no-index --find-links=wheels -r requirements/core.txt
pip install -e . --no-deps
```

Verify the offline posture: `HF_HUB_OFFLINE=1`,
`TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1` are set by the launcher.

---

## 2. Preflight (run this first)

After `setup_cluster.sh --stage all`, the preflight is the gate on everything
that follows. Run it **inside** the allocation, never on a login node:

```bash
bash scripts/launch_dgx.sh --gpus 2 --offline --     python scripts/preflight.py --gpu --gpus 2 --out results/preflight_gpu.json
```

```bash
bash scripts/launch_dgx.sh --gpus 2 --offline -- \
    python scripts/preflight.py --gpu --gpus 2 --out results/preflight_gpu.json
```

**Return to me:** the full stdout of the preflight, plus
`results/preflight_gpu.json`.

The preflight reports: visible device count and names, VRAM per device,
CUDA/PyTorch versions, per-device tensor operations, the resolved device
plan, dependency versions, free disk space, and the availability of the
required local data and model weights.

**Success condition:** every check is `ok` and the device plan shows exactly
two devices.

**If it fails:** send the failing check's name and detail. Do not
work around an allocation failure by exporting devices manually.

---

## 3. Data audit (before any training)

```bash
python scripts/audit_data.py data/raw --out results/data_audit.json \
    --observations data/raw/observations.jsonl
```

**Return to me:** `results/data_audit.json` and the printed
`verified features` / `unverified features` lists.

**Success condition:** the seven channels are reported as verified with
matching columns in the supplied files. If any channel is unverified, the
primary analysis must reduce to the verified subset — that is a scientific
decision, and I will tell you which subset to use.

---

## 4. Forecast baseline suite (Priority 1)

Once the target question (D-01) is resolved and the data are in place:

```bash
bash scripts/launch_dgx.sh --gpus 1 --offline -- \
    python -m neura_twin.cli run-forecasting \
        --experiment forecast_tst --seeds 0,1,2,3,4 --gpus 1
```

**Return to me:** `results/<run_id>/run_context.env`, the tail of
`logs/<run_id>.log` (200 lines), and `results/<run_id>/predictions.json`.

**Success condition:** the run registry shows the run as `completed`, the
checkpoint exists, and the predictions file has one row per evaluation
window.

**Failure procedure:** if the run fails, send the last 200 log lines and
`results/<run_id>/run_context.env`. The launcher prints the next command.

**Stop condition:** the epoch budget, the early-stopping patience, or the
12-hour wall-clock budget — whichever fires first. The suite never extends a
run to chase a metric.

---

## 5. Memory budgeting for a 40 GB A100

Before the first Engine II run, measure rather than assume:

| Component | 8B model, 4-bit NF4 | Notes |
|---|---|---|
| Quantised base | ~4.2 GB | 4.127 bits/param, double-quantised scales |
| LoRA adapters (r=16) | ~27 MB | FP16, q/k/v/o projections |
| Optimiser state | ~109 MB | 32-bit AdamW on 13.63 M params |
| Gradients | ~27 MB | FP16 |
| Activations | batch × seq × layers | the dominant term; mitigated by checkpointing |
| CUDA workspace + load spike | 2–6 GB | transient during `from_pretrained` |

**Starting configuration (to be confirmed by measurement):** micro-batch 2,
sequence length 1024, gradient accumulation 8 (effective batch 16),
gradient checkpointing on, FP16 compute. If BF16 is preferred, pass
`--use-bf16`; A100s support it natively.

**Escalation ladder** (one step at a time, each recorded in the manifest):
1. confirm no competing project job and no unexpected reservation;
2. inspect the traceback and the allocated/reserved memory;
3. halve the micro-batch;
4. raise gradient accumulation to hold the effective batch;
5. enable activation checkpointing;
6. shorten the sequence **only if** scientifically permissible, and record
   it as a different configuration;
7. change precision or quantisation, as a **separate experiment identity**.

If none works, stop and report the blocker. Do not change the objective or
the evaluation protocol to fit memory.

---

## 6. Run cards

Each card states: purpose, preconditions, resource request, exact command,
output contract, success test, failure procedure, stop condition.

### Card A — GPU preflight
* **Purpose:** confirm the allocation, devices, versions, and data.
* **Preconditions:** environment installed; `data/raw/` present; base model
  present under `models/`.
* **Resource request:** 2 GPUs (or 1 for a smoke run).
* **Command:** §2 above.
* **Outputs:** `results/preflight_gpu.json`; stdout.
* **Success test:** all checks `ok`; device plan shows the expected count.
* **Failure:** send the failing check and its detail.
* **Stop:** a failed check ends the card.

### Card B — Data audit
* **Purpose:** establish feature provenance (Gate G1).
* **Preconditions:** `data/raw/` present.
* **Resource request:** CPU only.
* **Command:** §3 above.
* **Outputs:** `results/data_audit.json`.
* **Success test:** a provenance report naming the verified channels.
* **Failure:** send the report; unverified channels are handled by reducing
  the schema, not by fabricating.
* **Stop:** the audit completes.

### Card C — Forecasting suite
* **Purpose:** the Q1/Q2 comparison.
* **Preconditions:** Cards A and B passed; the target question answered.
* **Resource request:** 1 GPU (the TST is 0.6 M parameters and does not need
  two).
* **Command:** §4 above.
* **Outputs:** registry, manifests, predictions, metrics.
* **Success test:** `python scripts/verify_results.py results/<run_id>`
  reports `ok` and the recomputed metrics match the reported ones.
* **Failure:** send the log tail and the manifest.
* **Stop:** 30 epochs, patience 6, or 12 h.

### Card D — Engine II conditioning variants
* **Purpose:** the Q4/Q5 comparison.
* **Preconditions:** Cards A–C passed; ESConv present and authorised; base
  model present and licensed; **at least two** GPUs available if the run is
  to use DDP (otherwise a single-GPU run is used and recorded as a distinct
  configuration).
* **Resource request:** 2 GPUs maximum.
* **Command:** prepared per variant; the exact command is issued after
  Card C completes, because the memory configuration depends on the measured
  budget.
* **Outputs:** adapters, per-variant metrics, the safety harness report.
* **Success test:** every variant's metrics file exists and the collision
  audit shows no reply replication under conflicting conditionings.
* **Failure:** send the log tail.
* **Stop:** 3 epochs, or the recovery budget.

---

## 7. Recovery procedures

| Situation | Action |
|---|---|
| Interrupted run | Re-run the same command with `--resume`; the runner reloads the last valid checkpoint and keeps the same run ID. |
| Corrupted checkpoint | The integrity check rejects it; `find_latest_valid_checkpoint` locates the previous valid one. If none exists, the run is restarted and **recorded as a new run**. |
| OOM | Apply the escalation ladder; log the changed configuration; retry a bounded number of times (3), then stop. |
| Stalled training | The watchdog fires after `stall_timeout_seconds`; the process stops, checkpoints where possible, and terminates. It does not relaunch itself. |
| Failed seed | It is preserved with its error and appears in the report. A rerun uses a new seed slot and does not overwrite the failed record. |
| Lock held by a dead process | `neura-twin` lock --reclaim, after confirming the owning PID is gone. |
| Cluster allocation lost | The launcher exits with status 3 and prints the exact next command. It never manufactures devices. |

---

## 8. What must never be done

* Do not export `CUDA_VISIBLE_DEVICES` manually to bypass an allocation.
* Do not kill unrelated cluster jobs to free resources.
* Do not run two project GPU experiments concurrently.
* Do not download data or weights during a cluster run.
* Do not use a paid or hosted API in any measured run.
* Do not change the test partition or the target after seeing test results.
* Do not report a run as complete without the verifier passing.

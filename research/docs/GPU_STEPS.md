# GPU Steps — exact commands, in order

**Target:** the DGX A100 (2 × 40 GB). **You** run these; the agent cannot.

Every step states the command, what a good result looks like, and what to
send back. Copy the commands verbatim.

---

## Step 0 — Prerequisites (check, don't install)

```bash
nvidia-smi                                   # 2 GPUs, ~40 GB each
python3 --version                             # 3.10 – 3.13
df -h .                                       # > 20 GB free
echo "${CUDA_VISIBLE_DEVICES:-<unset>}"       # note it
```

If the cluster uses Slurm, get an allocation **first** and run every
remaining step *inside* it:

```bash
srun --gres=gpu:2 --cpus-per-task=16 --mem=64G \
     --time=24:00:00 --job-name=neura-twin --pty bash
```

Do not run training on a login node.

---

## Step 1 — Clone the repository

```bash
git clone https://github.com/Aadisharma1/neuratwin.git
cd neuratwin/research
ls                             # you should see README.md, src/, tests/, scripts/
```

**Good result:** the directory listing above. **If it is empty**, the repo
does not have the `research/` folder — stop and tell me.

---

## Step 2 — Install the Python environment

This fetches the pinned packages, including the **CUDA 12.1** build of
torch. It is the only step that installs anything.

```bash
bash scripts/setup_cluster.sh --stage wheels
```

**Good result:** the stage prints `[wheels] done` and finishes with a
report listing what is present. **Check:**

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
```

**Expected:** `2.4.1 True 2`.

> If `torch.cuda.is_available()` is `False`, the CPU wheel was installed.
> Re-run: `pip install --index-url https://download.pytorch.org/whl/cu121 -r requirements/gpu.txt`

---

## Step 3 — Get access to the base model, then download it

`meta-llama/Meta-Llama-3-8B` is **gated**. Do this once, in a browser:

1. Sign in at https://huggingface.co/meta-llama/Meta-Llama-3-8B
2. Accept the licence and request access.
3. Wait for the approval email (usually minutes).
4. Create a token at https://huggingface.co/settings/tokens (read is enough).

Then, on the cluster:

```bash
export HF_TOKEN=hf_xxxxxxxxxxxxxxxx
bash scripts/setup_cluster.sh --stage model
```

**Good result:** `model staged at .../models/llama3-8b-base` and roughly
**16 GB** on disk.

```bash
du -sh models/llama3-8b-base
```

---

## Step 4 — Download the public dialogue corpus

```bash
bash scripts/setup_cluster.sh --stage dataset
```

**Good result:** `ESConv splits: {'train': 1330, 'validation': 110, 'test': 195}`
and `data/esconv/` exists.

---

## Step 5 — Place the licensed behavioural dataset (manual)

**GLOBEM cannot be downloaded by any script** — it is under a registered
data-use agreement. You must supply it.

1. Obtain it from https://globem.org with your agreement.
2. Copy the files into `research/data/raw/`, preserving their original
   structure (year folders, CSVs, and any assessment/label files).
3. Make sure each record has, at minimum:
   `participant_id`, `timestamp`, the seven channels, and — where the
   outcome lives in a separate file — `outcome_value` and
   `outcome_timestamp`.

---

## Step 6 — Audit the data and write the provenance manifest

```bash
python scripts/audit_data.py data/raw \
    --observations data/raw/observations.jsonl \
    --manifest data/manifests/provenance.json \
    --dataset-id globem-local --dataset-version <the version you have> \
    --kind real \
    --out results/data_audit.json
```

**Good result:** the audit reports the participants, the columns, the
missingness, and then either

- `provenance manifest written to data/manifests/provenance.json` with **no**
  `WARNING: unverified features`, or
- a `WARNING: unverified features (...)` line.

**If features are unverified, send me the audit report.** It means the
column names in your files differ from the schema, and the mapping has to be
fixed before a primary run is legitimate. Do not work around it by inventing
values.

If your outcome is in a separate file, first convert it into
`data/raw/observations.jsonl` (one JSON object per participant-day).

---

## Step 7 — Verify the environment (inside the allocation)

```bash
python scripts/preflight.py --cpu --out results/preflight_cpu.json
```

**Good result:** every line `[ok ...]` and `preflight PASSED`.

Then the GPU checks, through the launcher (which enforces the 2-GPU limit and
the one-experiment-at-a-time lock):

```bash
bash scripts/launch_dgx.sh --gpus 2 --offline -- \
    python scripts/preflight.py --gpu --gpus 2 --out results/preflight_gpu.json
```

**Good result:** `preflight PASSED`, and the JSON shows
`"gpu_count": 2` with your device names.

**Send me:** `results/preflight_gpu.json` and the last 20 lines of
`logs/<run_id>.log`.

---

## Step 8 — Run the test suite

```bash
python -m pytest tests/ -q
```

**Expected:** `289 passed, 1 skipped` (the skip is a fixture-size guard, not
a failure). **Send me the final summary line.**

```bash
python scripts/run_cpu_smoke.py --out results/smoke
```

**Expected:** `SMOKE GATE PASSED`, exit code 0.

---

## Step 9 — Reconcile the counts (do this before trusting any number)

```bash
python scripts/reconcile_counts.py \
    --observations data/raw/observations.jsonl \
    --json results/counts.json
```

**Good result:** `all_invariants_hold ok` and, under
`SLIDING-WINDOW BOUND`, `verdict: HOLDS`.

**Send me:** `results/counts.json`. This is the step that tells you whether
your dataset can support the number of windows you expect — and it is the
check that the original manuscript would have failed.

---

## Step 10 — Write the split manifest

```bash
python -m neura_twin.cli split \
    data/raw/participant_ids.txt \
    --kind participant \
    --out data/manifests/split_manifest.json
```

Create `data/raw/participant_ids.txt` with one participant id per line
(the `participant_id` column of your observations).

**Good result:** a JSON summary with `train` / `validation` / `test`
counts and a `fingerprint`.

---

## Step 11 — Run the forecasting suite (the main experiment)

```bash
bash scripts/launch_dgx.sh --gpus 1 --offline -- \
    python -m neura_twin.cli run-forecasting \
        --experiment forecast_tst \
        --model tst \
        --seeds 0,1,2,3,4 \
        --epochs 30 \
        --device cuda \
        --mode primary_real_data \
        --manifest data/manifests/provenance.json \
        --split-manifest data/manifests/split_manifest.json \
        --observations data/raw/observations.jsonl \
        --out results/forecast_tst.json
```

**One GPU is enough** for the 0.6M-parameter forecaster; two are for
Engine II.

**Good result:** the JSON summary has `"status": "completed"` for all five
seeds, and `results/forecast_tst/` holds one manifest, one `predictions.json`
and one `metrics.json` per seed.

**If it refuses with "the provenance gate refused this run"**, read the
`required_actions` it prints — it will say which condition failed (missing
manifest, unverified feature, missing split, wrong dataset fingerprint).
**Send me that message.**

Then the baseline arms (each is a pre-registered comparison):

```bash
for MODEL in mean_baseline persistence_baseline ridge_baseline tree_baseline \
             autoregressive_baseline gru lstm dlinear; do
  bash scripts/launch_dgx.sh --gpus 1 --offline -- \
      python -m neura_twin.cli run-forecasting \
          --experiment "forecast_${MODEL}" --model "$MODEL" \
          --seeds 0,1,2,3,4 --epochs 30 --device cuda \
          --mode primary_real_data \
          --manifest data/manifests/provenance.json \
          --split-manifest data/manifests/split_manifest.json \
          --observations data/raw/observations.jsonl \
          --out "results/forecast_${MODEL}.json"
done
```

**Send me:** every `results/forecast_*.json`.

---

## Step 12 — Train the generator (Engine II, QLoRA)

This is the two-GPU run.

```bash
bash scripts/launch_dgx.sh --gpus 2 --offline -- \
    python -m neura_twin.cli train-engine-ii \
        --esconv data/esconv \
        --model models/llama3-8b-base \
        --adapter artifacts/adapters/aura \
        --variant state_and_risk \
        --epochs 3 --batch-size 2 --grad-accum 8 --max-len 1024 \
        --precision bf16 \
        --out results/engine2
```

**Use `--precision bf16`** on A100s: it is numerically more stable than
fp16 for a 4-bit base.

**Good result:** `adapter written to: .../adapter_model.safetensors` and a
best-epoch line.

**If it fails with a bitsandbytes error**, install the CUDA build:

```bash
pip install bitsandbytes --index-url https://download.pytorch.org/whl/cu121
```

and re-run. If you would rather not use 4-bit, add `--no-4bit` (more
VRAM: ~16 GB for the weights alone).

**Send me:** the last 40 lines of `logs/<run_id>.log` and
`results/engine2/engine2_result.json`.

---

## Step 13 — Verify and report

```bash
# each run is independently re-verified from its saved predictions
python scripts/verify_results.py results/forecast_tst_s0
# ...
```

**Good result:** every check `[ok ...]` and `verification PASSED`.

Then the aggregate report:

```bash
python -m neura_twin.cli report \
    --registry results/run_registry.json \
    --out results/experiment_report.json
```

**Send me:** `results/experiment_report.json` and
`results/experiment_report.md`.

---

## Step 14 — What to send back (all at once)

1. `results/preflight_gpu.json`
2. the `pytest` summary line
3. `results/counts.json`
4. every `results/forecast_*.json`
5. `results/engine2/engine2_result.json`
6. `results/experiment_report.json` / `.md`
7. any error output, **in full** — a truncated error hides the cause

---

## If something fails

| Symptom | Do this | Send me |
|---|---|---|
| "provenance gate refused this run" | Read `required_actions` in the message | The message |
| OOM | Lower `--batch-size`, raise `--grad-accum` to hold the effective batch | The traceback |
| `FileExistsError` on a checkpoint | Another run holds the lock | `bash scripts/launch_dgx.sh` output; check `results/.gpu_experiment.lock` |
| "another GPU experiment is running" | Wait, or `python -m neura_twin.cli lock --reclaim` **only after confirming the owning PID is dead** | The lock contents |
| "no outcome measured at or after cutoff+Nd" | The assessment cadence is sparser than the horizon; lower it in `configs/base.yaml` (`data.horizon_days`) and re-run the audit | The audit report |
| bitsandbytes import error | Install the CUDA build (Step 12) | The error |
| A test fails | Do not patch around it | The full failure output |

**Never** work around a gate by inventing a feature, by relabelling a
synthetic run as real, or by editing a manifest. Every one of those is
exactly the failure this rebuild exists to prevent.

---

## Reference: the two hard limits

* **At most two GPUs**, and only one experiment at a time. Both are enforced
  by `scripts/launch_dgx.sh` and `utils/resources.py`; a third device is
  refused, and the lock file is atomic.
* **No download inside a training run.** The training path is hermetic: the
  model is loaded from `models/llama3-8b-base` with `local_files_only=True`,
  and a remote identifier is refused.

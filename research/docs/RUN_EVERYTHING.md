# RUN_EVERYTHING — the one-script run, start to finish

`scripts/run_everything.sh` is the single command that takes a freshly
cloned repository on the GPU machine to pushed, verified results. This
document is the operator's runbook for it: prerequisites, what it asks you,
what it runs, what lands where, and what to do when something fails.

---

## 0. Before you start (one-time, off the cluster)

| What | Where | Why |
| --- | --- | --- |
| Request access to **Meta-Llama-3-8B** | <https://huggingface.co/meta-llama/Meta-Llama-3-8B> | The weights are gated. Access approval is a Hugging Face account action and can take hours — do it *before* booking GPU time. Engine II is skipped without it; the forecasting suite is not affected. |
| Create a Hugging Face **read token** | <https://huggingface.co/settings/tokens> | The script asks for it interactively (`hf_...`). |
| Make sure the GitHub repo is reachable | <https://github.com/Aadisharma1/neuratwin> | The push at the end uses your machine's stored git credentials. Run `gh auth login` once, or use an HTTPS personal-access token, or an SSH remote. |

## 1. On the GPU machine — the whole run

```bash
git clone https://github.com/Aadisharma1/neuratwin.git
cd neuratwin/research          # the research project lives in the repo's research/ folder
bash scripts/run_everything.sh
```

That is the entire run. The script:

1. **S0 — sanity**: finds Python, lists the visible GPUs. If no GPU is
   visible it falls back to CPU (slow but valid) with a warning.
2. **S1 — tokens**: asks for your `HF_TOKEN` (press Enter to skip Engine II;
   the forecasting suite still runs in full). The token is used only for the
   gated model download and is never written to disk or logged.
3. **S2 — environment**: installs the pinned wheels, including the CUDA 12.1
   build of torch (`scripts/setup_cluster.sh --stage wheels`).
4. **S3 — datasets**: downloads and ingests the public StudentLife corpus
   (Wang et al., UbiComp 2014) into `data/processed/observations.jsonl`, plus
   the provenance manifest and corpus content fingerprint that the gate
   enforces. StudentLife is always fetched; ESConv — Engine II's data — is
   downloaded in S3b only when you have a Hugging Face token and Engine II is
   running.
5. **S3b — ESConv corpus**: Hugging Face `datasets` stages ESConv into
   `data/esconv`. This stage needs NumPy >= 2.0 (pyarrow dependency) and is
   only attempted when Engine II is running; without a token it's skipped.
6. **S4 — tests**: runs the full pytest suite. The run stops here if any
   test fails — a red suite never trains a model.
7. **S5 — CPU smoke**: the synthetic end-to-end pipeline check
   (`scripts/run_cpu_smoke.py`), proving every code path on this machine
   before spending GPU time.
8. **S6 — base model**: downloads Llama-3-8B into `models/llama3-8b-base`
   (only if a token was given).
9. **S6b — GPU preflight**: a deeper environment check
   (`scripts/preflight.py --gpu`). Advisory only — warnings do not stop the
   run, the experiments themselves fail loudly if the environment is truly
   unusable.
10. **S7 — primary experiment**: the real-data forecasting suite on
    StudentLife, `primary_real_data` mode. The provenance gate runs first and
    refuses the run unless the manifest, the eight verified features, the
    valid future outcome, and the fingerprint all check out. Five seeds.
11. **S8 — Engine II**: QLoRA fine-tune of the conditional generator on
    ESConv (only if the base model is present).
12. **S8b — coupling + safety evaluation**: the five conditioning arms
    (scripted, text_only, state_only, risk_only, full) over the paired
    scenario set, plus the deterministic safety harness —
    `scripts/run_generation_eval.py` (only if S8 ran).
13. **S9 — verify + push**: verifies every forecast artefact against its
    hashed run manifest (`neura_twin.cli verify`), commits, and pushes
    everything to GitHub.

S7, S8, and S8b do not call the experiment CLIs directly: they go through
`scripts/launch_dgx.sh`, which is where the project's hard limits live —
the two-GPU cap, the one-experiment-at-a-time process lock, and
scheduler-aware device masking. `run_everything.sh --gpus 2` therefore
means exactly two devices, no more, and two simultaneous orchestrations
cannot both grab the GPU.

Every stage leaves a marker in `results/stages/`, so an interrupted run
resumes where it stopped: just re-run `bash scripts/run_everything.sh`.
Completed stages are skipped; pass `--force` to redo everything.

### Useful flags

```bash
bash scripts/run_everything.sh --gpus 2            # two-GPU run (hard max 2)
bash scripts/run_everything.sh --yes --no-push     # non-interactive, local only
bash scripts/run_everything.sh --cpu               # no GPU needed (slow)
bash scripts/run_everything.sh --epochs 5 --seeds 0,1   # a short pilot
export HF_TOKEN=hf_xxx                             # pre-set the token instead of prompting
```

## 2. What lands where

| Artefact | Path |
| --- | --- |
| Forecasting aggregate (all seeds) | `results/forecast_summary.json` |
| Per-seed metrics, predictions, run manifests | `results/forecast_tst_s<seed>/` |
| Launcher run contexts | `results/<experiment>_<timestamp>_<pid>/` |
| Coupling arms + safety harness | `results/coupling/coupling_eval.json` |
| Stage markers | `results/stages/*.done` |
| Corpus inventory + fingerprint | `results/ingest_studentlife.json`, `data/manifests/dataset_fingerprint.txt` |
| Provenance manifest (the gate's input) | `data/manifests/provenance.json` |
| Split manifest | `data/processed/split_manifest.json` |
| Smoke-test evidence | `results/smoke/` |
| Engine II adapter + result | `results/engine2/` (when it ran) |
| Full transcript | `logs/run_everything_<timestamp>.log` |

The push sends results, manifests, and docs. Raw CSVs, model weights, and
checkpoints are gitignored by design; the manifests record their
fingerprints instead, which is what a third party needs to reproduce them.

## 3. If something fails

- **A stage fails**: the script stops with the failing stage's name and the
  log path. Fix the cause and re-run — finished stages are skipped.
- **`git push` fails**: the machine's git is not authenticated. Run
  `gh auth login` (or set up a token / SSH key) and then
  `git push -u origin HEAD`. Everything is already committed.
- **The gate refuses the run** ("provenance"): the manifest and the data on
  disk disagree — usually the dataset changed between download and run. The
  fingerprint in `data/manifests/dataset_fingerprint.txt` is the arbiter.
- **No GPU visible**: `nvidia-smi` fails or CUDA is missing. The script
  falls back to CPU; to force CPU explicitly use `--cpu`. Fixing CUDA
  usually means installing the CUDA 12.1 driver stack.
- **Engine II was skipped but you have a token now**: run
  `bash scripts/run_everything.sh --force` — or just the two stages:
  `bash scripts/setup_cluster.sh --stage model` and
  `python -m neura_twin.cli train-engine-ii --esconv data/esconv --model models/llama3-8b-base --out results/engine2`.

## 4. Manual equivalent (for scheduler submissions, or when you want control)

The one script is exactly this sequence; run any piece by hand:

```bash
# environment
bash scripts/setup_cluster.sh --stage all

# data: ingest StudentLife (downloads what is missing)
python scripts/ingest_studentlife.py

# prove the suite is green, then the code paths
python -m pytest tests/ -q
python scripts/run_cpu_smoke.py

# the primary experiment (the gate is inside the suite; the fingerprint
# binds the run to the audited bytes)
python -m neura_twin.cli run-forecasting \
  --schema studentlife --mode primary_real_data \
  --manifest data/manifests/provenance.json \
  --split-manifest data/processed/split_manifest.json \
  --expected-fingerprint "$(cat data/manifests/dataset_fingerprint.txt)" \
  --seeds 0,1,2,3,4 --epochs 30 --device cuda \
  --out results/forecast_summary.json

# Engine II (optional; needs the gated model)
python -m neura_twin.cli train-engine-ii \
  --esconv data/esconv --model models/llama3-8b-base \
  --adapter artifacts/adapters/aura \
  --out results/engine2 --seed 20261022

# coupling + safety evaluation (needs the trained adapter)
python scripts/run_generation_eval.py \
  --model models/llama3-8b-base --adapter artifacts/adapters/aura \
  --out results/coupling/coupling_eval.json --full-responses

# verify + publish (verify checks each run against its hashed manifest)
python -m neura_twin.cli verify results/forecast_tst_s0
git add -A && git commit -m "run: results" && git push -u origin HEAD
```

On a SLURM cluster, wrap stages 6–8 in `scripts/launch_dgx.slurm` and run
the rest on the login node; `scripts/launch_dgx.sh` enforces the two-GPU
cap and the single-experiment process lock inside the allocation.

## 5. What "success" looks like

- `results/stages/` contains a marker for every stage.
- `results/forecast_summary.json` exists, and its `gate.n_errors` is `0`
  with `provenance: "real"`.
- Every `results/forecast_tst_s<seed>/` passes `neura_twin.cli verify`
  (manifest hash, prediction count, test-partition membership, metric
  reproduction, checkpoint presence).
- `results/coupling/coupling_eval.json` exists with all five arms and
  `human_ratings_present: false` — the honest state until raters exist.
- The repo on GitHub shows the run commit with the results tree.

Interpreting the numbers is a separate question — see
[`docs/EXPERIMENT_PROTOCOL.md`](EXPERIMENT_PROTOCOL.md) for the pre-registered
analysis and [`docs/CLAIMS_LEDGER.md`](CLAIMS_LEDGER.md) for which claims the
executed evidence is allowed to support. No manuscript is written from these
results until the protocol's acceptance gates pass and the FINAL PAPER GO
decision is recorded in `docs/WORK_PLAN.md`.

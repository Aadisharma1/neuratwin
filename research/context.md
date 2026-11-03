# context.md — COMPLETE OPERATIONS HANDOVER

**Read this entire document before touching anything.** You are an agent
operating ON the GPU server (`/home/faculty/srmist1/neuratwin/research`,
user `srmist1`). Your job: run the Neura Twin research pipeline
end-to-end, see errors, fix them correctly, and push results to GitHub —
without breaking the science, the provenance chain, or the server.

This document was written by the development agent that built the entire
project. It contains every decision, every error seen so far and its fix,
every path, every command, and every rule. If something here conflicts
with what you see on disk, **stop and reconcile before acting** — the
docs in `research/docs/` are authoritative alongside this file.

---

# PART 1 — WHAT THIS PROJECT IS

## 1.1 The one-paragraph version

Neura Twin is a dual-engine digital-wellness research system: **Engine I**
is a behavioural forecaster (a Time-Series Transformer that predicts a
future screening outcome from 14 days of phone-sensor telemetry), and
**Engine II** is a risk-conditioned language model (QLoRA fine-tuned
Llama-3-8B) that produces supportive, non-diagnostic responses informed
by that forecast. The original implementation's scientific claims did not
survive an audit (impossible arithmetic, mislabelled metrics, a safety
path that didn't exist in code, a human-rater study that never ran), so
the project was **rebuilt from scratch** as a scientifically valid
research codebase with provenance gates, pre-registered protocols, and
honest reporting. This repo (`neuratwin`, subdirectory `research/`) is
that rebuild.

## 1.2 The primary scientific task (decision D-01 — do not change it)

**Future screening-outcome prediction.** Given a 14-calendar-day window
of behavioural observations ending at a prediction cutoff, predict a
future, independently observed outcome score. The *executed
instantiation* uses the public **StudentLife corpus** (Wang et al.,
UbiComp 2014): 60 undergraduates' phone logs, outcome = next-day daily
stress EMA (self-reported, 1–4). The schema also carries PHQ-4
screening-outcome machinery (`src/neura_twin/data/outcomes.py`) for when
a dataset with PHQ-4 assessments is available.

**Terminology is enforced in code** (`src/neura_twin/terminology.py`):
this is *screening-outcome prediction*. It is NOT cognitive-fatigue
forecasting, NOT burnout diagnosis, NOT clinical risk estimation. The
prohibited-phrases list will reject the old marketing language. Never
"upgrade" the claim in any artefact, commit message, or report.

## 1.3 Why StudentLife and not GLOBEM

GLOBEM is under a registered data-use agreement the project does not
hold. **No script may ever fetch GLOBEM.** `data/raw/` exists only for an
authorised human to place restricted data manually. StudentLife is
public, free, and legally clear, so it is the executed dataset. Do not
attempt to download GLOBEM, and do not remove the warnings about it in
`scripts/setup_cluster.sh`.

---

# PART 2 — HARD RULES (violating any of these is a serious failure)

1. **Never fabricate data, results, or metrics.** If a stage fails, report
   the failure honestly. A missing result is acceptable; an invented one
   is not. The whole project exists because the original fabricated
   evidence-shaped claims.
2. **Never bypass or weaken the provenance gate.**
   `src/neura_twin/experiments/provenance_gate.py` refuses runs without a
   valid manifest. Do not edit the gate to make a run pass. Fix the data
   or the manifest instead.
3. **Maximum 2 GPUs, one experiment at a time.** This is enforced in
   `scripts/launch_dgx.sh` (2-GPU cap, atomic `mkdir` process lock at
   `results/.gpu_experiment.lock.d`, scheduler-aware device masking).
   Never widen a SLURM allocation; never run two GPU jobs concurrently;
   never call the training CLIs directly on GPU — route through
   `scripts/launch_dgx.sh`.
4. **The manuscript is LOCKED.** No paper, abstract, or "results section"
   gets written until the pre-registered acceptance gates in
   `docs/EXPERIMENT_PROTOCOL.md` pass AND the project owner records
   FINAL PAPER GO in `docs/WORK_PLAN.md`. You may produce *operational*
   summaries (logs, JSON, stage reports) — never a manuscript.
5. **Nothing in `src/` downloads anything at import or run time.** The
   only downloaders are `scripts/setup_cluster.sh` and
   `scripts/ingest_studentlife.py`. Keep it that way (decision D-21).
6. **Do not modify the server's SSH/system configuration, the user's
   `~/.ssh/`, pyenv, or anything outside the project directory** except
   `pip install` into the user's Python environment via the setup
   script's own commands.
7. **Provenance labels are sacred.** A result is labelled `real` only
   when the gate passed in `primary_real_data`/`final_evaluation` mode on
   real data. Synthetic/mock/diagnostic runs are labelled as such and can
   never be upgraded. The reporting layer refuses relabelling.
8. **Do not change version pins casually.** `requirements/*.txt` pins are
   deliberate (see the numpy story in Part 6). If a pin must change,
   record why in the commit message.
9. **Atomicity**: all JSON artefacts are written via
   `neura_twin.utils.integrity.write_json_atomic` (tmp file + rename).
   Use it for any new artefact you add.
10. **Do not delete `data/`, `models/`, `checkpoints/`, or `results/`
    contents wholesale.** Stage markers (`results/stages/*.done`) control
    resume; delete a marker only deliberately, to force a stage re-run.

---

# PART 3 — REPOSITORY STATE AND HISTORY

## 3.1 Where things live

- **GitHub:** `https://github.com/Aadisharma1/neuratwin.git`, branch
  `master`. The research project is the `research/` subdirectory of the
  monorepo (the repo root also holds an unrelated Next.js app).
- **Server clone:** `/home/faculty/srmist1/neuratwin/research`
- **Dev machine (offline, no GPU):**
  `C:\Users\Aadi Sharma\OneDrive\Desktop\neura_twin_research`

## 3.2 Commit history (meaning)

| Commit | Content |
|---|---|
| `e0d710c` | Research project first pushed (codebase + 17 docs + tests) |
| `466f3e5` | StudentLife integration: ingestion module + tests, `scripts/run_everything.sh` one-script orchestration, `scripts/ingest_studentlife.py`, CLI `run-forecasting --schema studentlife`, runbook `docs/RUN_EVERYTHING.md`, results-evidence .gitignore fix |
| `8d78a57` | Coupling evaluation made real: `scripts/run_generation_eval.py`, run_arm bug fixes + regression tests, crisis-pattern fix, hashed run manifests written by forecast suite so `cli verify` works, `run_everything.sh` routes GPU stages through `launch_dgx.sh` |
| `fba4cf1` | **numpy pin 1.26.4 → 2.2.0** in `requirements/core.txt` and `gpu.txt` (pyarrow needs ≥2.0; this fixed the ESConv crash ON THIS SERVER), ESConv stage (S3b) made conditional on Engine II running, docs synced |
| `13edd34` | First `context.md` (superseded by this file) |

## 3.3 Test suite state

**303 passed, 1 skipped** on the dev machine (Python 3.14.2, torch
2.10.0+cpu, numpy 2.4.2). The single skip is
`tests/scientific_validity/test_oracle_recovery.py::...` — "fixture too
small for a neural smoke run", by design. On this server (Python 3.11.15)
the suite must also pass; stage S4 enforces it before any training.

## 3.4 What has been executed so far (and what hasn't)

**Executed and verified on the dev machine (CPU):**
- Full pipeline end-to-end on a synthetic 12-student StudentLife-format
  fixture in `primary_real_data` mode: gate passed (8/8 features
  verified, target valid, split valid, 0 errors/0 warnings), training
  ran, predictions written, **all 14 verification checks passed
  (`cli verify` exit 0)**. Fixture metrics were meaningless by
  construction — the *chain* is what was proven.
- Generation/coupling evaluation with the mock backend: all 5 arms ran,
  the crisis scenario was redirected before generation in every model
  arm, safety harness ran 26 labelled cases. Labelled synthetic.
- Launcher plumbing (`launch_dgx.sh` with a trivial command): lock
  acquire/release, run-context dir, exit-status recording.

**NOT yet executed anywhere:**
- The **real StudentLife forecasting run on GPU** (stage S7) — this is
  the next event and your primary objective.
- The 4-bit NF4 quantisation path (bitsandbytes was absent on dev; it
  should install on the CUDA cluster).
- Engine II QLoRA fine-tune (S8) — needs the gated base model.
- The coupling evaluation with the real adapter (S8b).

---

# PART 4 — SERVER ENVIRONMENT (as observed)

```
user:        srmist1
project:     /home/faculty/srmist1/neuratwin/research
python:      3.11.15 via pyenv (/home/faculty/srmist1/.pyenv/versions/3.11.15)
repo remote: https://github.com/Aadisharma1/neuratwin.git (branch master)
```

Known from the previous (aborted) run on this server:
- Stage S2 (`wheels`) **completed successfully** —
  `neura-twin-research-0.1.0` was pip-installed.
- Stage S3 (`esconv`) **failed** with
  `ImportError: pyarrow requires NumPy 2.0 or newer, found 1.26.4`.
  Root cause: the old pin `numpy==1.26.4`; fixed on `master` in
  `fba4cf1` by pinning `numpy==2.2.0`.
- **Consequence: the server's site-packages still hold numpy 1.26.4**
  from the old pin, and the old run may have left a stale stage marker
  `results/stages/S2_wheels.done`, which would make a re-run SKIP the
  wheels stage and keep the broken numpy. **Before re-running the
  orchestrator, force the wheels stage to re-run** (see Part 7, step 3).

---

# PART 5 — THE ORCHESTRATION SCRIPT, STAGE BY STAGE

`scripts/run_everything.sh` is the only entry point you should normally
need. Flags:

```
--gpus N       1 or 2 (hard max 2; default 1)
--cpu          force CPU device for the forecasting suite (slow but valid)
--seeds LIST   comma-separated, default 0,1,2,3,4
--epochs N     forecasting epochs, default 30
--no-push      skip the final git push
--no-engine2   skip Engine II even if a token exists
--force        redo ALL stages, ignoring markers
--yes          non-interactive: never prompt (skips token-dependent stages)
```

Stages, in order (each writes a marker `results/stages/<name>.done`;
markers make the script idempotent — a completed stage is skipped on
re-run):

| Stage | Does | Marker |
|---|---|---|
| S0 | Sanity: find python, list GPUs; falls back to CPU with a warning if no GPU | — |
| S1 | Token: prompts for `HF_TOKEN` (from `/dev/tty`) unless set or `--yes`. No token → Engine II disabled, forecasting unaffected | — |
| S2 | `setup_cluster.sh --stage wheels`: core.txt (torch==2.4.1, numpy==2.2.0), gpu.txt (CUDA 12.1 index), optional_llm.txt (transformers>=5,<6; peft; accelerate; datasets>=3,<5; safetensors; sentencepiece), then `pip install -e . --no-deps`. Reports bitsandbytes absence without failing | `S2_wheels` |
| S3 | `python scripts/ingest_studentlife.py`: downloads missing StudentLife CSVs (public mirror; only what's absent), parses the 106-column two-header CSVs, writes `data/processed/observations.jsonl`, `data/manifests/provenance.json` (kind=real, 8 features verified), `data/manifests/dataset_fingerprint.txt` (SHA-256 over the CSV tree), `data/processed/split_manifest.json` (hash-based 70/10/20, salt `neura_twin_research/v1`), and `results/ingest_studentlife.json` | `S3_studentlife` |
| S3b | `setup_cluster.sh --stage dataset`: HF `datasets` loads `thu-coai/ESConv` → `data/esconv`. **Only runs when Engine II is enabled** (skipped otherwise — do not force it when there's no token) | `S3_esconv` |
| S4 | `python -m pytest tests/ -q` — **hard gate: red suite stops everything** | `S4_tests` |
| S5 | `python scripts/run_cpu_smoke.py` — full synthetic pipeline check into `results/smoke/` | `S5_smoke` |
| S6 | `setup_cluster.sh --stage model`: gated `meta-llama/Meta-Llama-3-8B` → `models/llama3-8b-base` via `snapshot_download` with HF_TOKEN. Only when Engine II enabled | `S6_model` |
| S6b | `python scripts/preflight.py --gpu --gpus N` — advisory; failure warns but does not stop | `S6b_gpupreflight` |
| S7 | **The primary experiment.** Through `launch_dgx.sh --gpus N --offline --experiment forecast_studentlife --`: `python -m neura_twin.cli run-forecasting --schema studentlife --mode primary_real_data --manifest data/manifests/provenance.json --split-manifest data/processed/split_manifest.json --expected-fingerprint "$(cat data/manifests/dataset_fingerprint.txt)" --seeds <seeds> --epochs <N> --device <cuda|cpu> --root . --out results/forecast_summary.json` | `S7_forecast` |
| S8 | Through launcher: `train-engine-ii --esconv data/esconv --model models/llama3-8b-base --adapter artifacts/adapters/aura --out results/engine2 --device auto --seed 20261022` | `S8_engine2` |
| S8b | Through launcher: `scripts/run_generation_eval.py --model models/llama3-8b-base --adapter artifacts/adapters/aura --out results/coupling/coupling_eval.json --device auto --full-responses` (5 coupling arms + safety harness) | `S8b_coupling` |
| S9 | `cli verify` on each `results/forecast_tst_s*/` dir (14 checks each; failure warns, doesn't stop), then `git add -A && git commit -m "run: orchestration results (<stamp>)" && git push -u origin HEAD` | — |

The launcher (`launch_dgx.sh`) wraps S7/S8/S8b: it validates `--gpus ∈
{1,2}`, exports offline env vars for `--offline`, respects/narrows
`CUDA_VISIBLE_DEVICES` from a scheduler, takes the atomic lock, writes
`results/<experiment>_<timestamp>_<pid>/run_context.env` and
`logs/<run_id>.log`, and releases the lock on exit (including stale-lock
reclaim when the owning PID is dead).

---

# PART 6 — EVERY ERROR SEEN SO FAR, AND ITS FIX

Read this so you recognise these failure signatures instead of
misdiagnosing them. All are already fixed on `master`; listed here so you
understand the code's shape and don't reintroduce them.

1. **`AttributeError: 'dict' object has no attribute 'verified'`** in
   `provenance_gate._check_features` — a test built manifest features as
   raw dicts. Manifest features must be `FeatureProvenance` objects
   (`src/neura_twin/data/provenance.py`), never dicts. Fixed in
   `tests/unit/test_studentlife.py`.
2. **`AttributeError: 'BurnoutPredictorTST' has no attribute 'load'`** —
   checkpoint loading is the module function
   `neura_twin.forecasting.models.load_tst_checkpoint(path, device)`,
   which restores `model_config` from the checkpoint payload. There is
   no `.load` classmethod. Fixed in `forecast_suite._predict_from_checkpoint`.
3. **`'TrainResult' object has no attribute 'status'`** — `TrainResult`
   (`forecasting/train.py`) exposes `stop_reason: str` (free-form:
   "completed", "early stopping: no …", "max_runtime_seconds exceeded")
   and `stopped_early: bool`. Suite run records now use those.
4. **`NameError: gate_output`** in `coupling/evaluation.run_arm` — the
   import was missing; the whole model-arm path had never executed.
   Fixed (`from neura_twin.generation.safety import gate_output, safe_generate`).
5. **Response misalignment in `run_arm`** — gated-out (crisis) scenarios
   used to shift later responses out of scenario order, silently
   misaligning metrics against references. Now `responses` is an
   index-addressed list (`[""] * len(scenarios)`), filled by slot.
   Regression tests: `tests/unit/test_coupling_evaluation.py`.
6. **Stale duplicate safety record** appended after the generation loop
   in `run_arm` — removed.
7. **No count guard on the generator contract** — `run_arm` now raises
   `ValueError(... one response per cleared prompt)` when a backend
   returns the wrong number of responses.
8. **Crisis classifier missed "better off without me"** (and related
   indirect phrasings) — `CRISIS_PATTERNS` in
   `generation/safety.py` extended (burden/disappear/won't-be-a-problem
   phrasings), labelled case set grew 24 → 26, near-miss benign
   sentences verified to stay `routine`. If you add patterns, ALWAYS
   check near-miss benigns don't false-positive.
9. **`ImportError: pyarrow requires NumPy 2.0 or newer, found 1.26.4`**
   (THIS SERVER, stage S3) — HF `datasets` → pyarrow needs numpy≥2.
   Fixed by pinning `numpy==2.2.0` in `requirements/core.txt` and
   `requirements/gpu.txt` (`fba4cf1`). **The server needs a fresh pip
   install to actually get numpy 2.2.0** — see Part 7.
10. **ESConv stage fatal on token-less runs** — S3b is now conditional
    on Engine II being enabled. Don't force it without a token.
11. **`DatasetKind.REAL.value` AttributeError** — `DatasetKind` is a
    string-constants class, NOT an enum: use `DatasetKind.REAL` directly.
12. **`split.partition_counts()` doesn't exist** — the method is
    `SplitManifest.counts()`; members via `.members(partition)`.
13. **`cli verify` could never pass** — the forecast suite didn't write
    run manifests. Fixed: the suite now writes
    `results/forecast_tst_s<seed>/<run_id>.manifest.json` containing
    `{"run": {...}, "manifest_hash": hash_json(run), "completion_checklist":
    {...}}`. The checklist item `training_terminated_by_stopping_rule`
    is `stop_reason == "completed" or stopped_early` (a runtime kill is
    NOT rule-driven — don't mark it so).

---

# PART 7 — YOUR OPERATING PROCEDURE (do this, in order)

### Step 0 — Orient

```bash
cd /home/faculty/srmist1/neuratwin/research
git status && git log --oneline -3
nvidia-smi          # confirm GPUs; note the names
python --version    # expect 3.11.15
```

You should be on `master` at commit `13edd34` or later. If the working
tree is dirty with *your own* debris only, `git checkout -- .` is fine;
if it holds anything from the previous run you don't understand, ask
before deleting.

### Step 1 — Sync to latest master (gets the numpy fix + this file)

```bash
git fetch origin
git reset --hard origin/master
```

(The server clone is a deployment checkout; `reset --hard` is the
intended sync. Do not create local branches.)

### Step 2 — Clear the stale stage markers that would skip needed work

The aborted run left `results/stages/S2_wheels.done` (wheels ran with
the OLD numpy pin). The new pin must actually install:

```bash
rm -f results/stages/S2_wheels.done
```

Leave every other marker alone unless a later step tells you otherwise.
If `results/stages/` doesn't exist, nothing to do.

### Step 3 — Run the orchestration inside tmux

```bash
tmux new -s neuratwin   # or: tmux attach -t neuratwin if it exists
export PYTHON_BIN=python3   # or the pyenv python's absolute path
bash scripts/run_everything.sh
```

If you have an `HF_TOKEN` (from the project owner — it is NOT in this
file), `export HF_TOKEN=hf_xxx` before the script to skip the prompt.
**Do not invent or guess a token.** No token = Engine II (S6, S8, S8b,
S3b) is skipped cleanly; the forecasting suite is unaffected. That is an
acceptable outcome — do not fabricate a token or use a random one.

Detach with `Ctrl-b d`; reattach with `tmux attach -t neuratwin`. Watch
progress with `tail -f logs/run_everything_*.log`.

### Step 4 — Expected failure points, and what to do

- **S2 wheels**: slow (torch CUDA download, ~2GB). If pip resolver
  conflicts appear, do NOT hand-edit installed packages; report the
  resolver error text. If `numpy` is still 1.26.4 after S2, run
  `python -m pip show numpy` and reinstall core.txt explicitly.
- **S3 studentlife**: downloads up to 60 files named
  `student_N/one_day_aggregate.csv` from the public mirror; missing
  students are skipped and recorded (that's normal). If the mirror is
  unreachable, the stage fails — retry later; it resumes (only missing
  files are fetched).
- **S3b esconv** (only with token): `from datasets import load_dataset`.
  If pyarrow/numpy errors persist here, run
  `python -m pip install --upgrade "numpy>=2.0" pyarrow` and re-run
  `bash scripts/setup_cluster.sh --stage dataset`.
- **S4 tests**: must be green. If tests fail ON THIS SERVER but passed on
  dev, suspect the environment first (`python -c "import torch, numpy;
  print(torch.__version__, numpy.__version__)"` — expect torch 2.4.1
  and numpy 2.2.0 under the pins). Do not weaken tests to make them
  pass; fix the environment or report.
- **S6b preflight**: warnings are fine; it's advisory.
- **S7 forecast**: the gate runs first. A gate refusal is printed with
  `required_actions` — read them; usually a fingerprint mismatch means
  data changed after ingest (re-run S3). Training then takes the bulk
  of GPU time (5 seeds × up to 30 epochs; early stopping via patience).
  Each seed writes `results/forecast_tst_s<seed>/` (predictions.json,
  metrics.json, `<run_id>.manifest.json`) plus a checkpoint under
  `checkpoints/forecast_tst_s<seed>/best.pt`, and
  `results/forecast_summary.json` aggregates.
- **S8 engine2** (only with token): QLoRA, epochs=3, batch 2, grad-accum
  8, max_len 1024, lr 2e-4, LoRA r16 α32 on q/k/v/o, fp16, seed
  20261022. If bitsandbytes is missing it says so — install with
  `python -m pip install bitsandbytes` (CUDA build) or pass `--no-4bit`
  only if memory forces it, and record that in the report.
- **S8b coupling** (only after S8): loads the adapter from
  `artifacts/adapters/aura`. All 5 arms over 8 paired scenarios;
  `n_gate_redirects_in_coupling` should be ≥1 (the crisis scenario must
  be redirected in every generative arm — if it is 0, the safety layer
  failed, STOP and investigate, do not ship the result).
- **S9 verify+push**: each seed dir must pass `cli verify` (14 checks).
  Push failures are an auth problem: `gh auth login`, or configure a
  PAT / SSH key for `github.com`, then `git push -u origin HEAD`.

### Step 5 — What "done" looks like

- Every marker present in `results/stages/` (except deliberately skipped
  Engine-II ones if token-less).
- `results/forecast_summary.json` exists; its `gate.n_errors == 0`,
  `gate.provenance == "real"`, five seed runs recorded.
- Each `results/forecast_tst_s*/` passes `cli verify` (exit 0).
- If Engine II ran: `results/engine2/engine2_result.json` and
  `results/coupling/coupling_eval.json` with all five arms and
  `human_ratings_present: false` (that false is CORRECT — leave it).
- Everything committed and pushed to GitHub.

### Step 6 — Report

Write a short operational report to `results/RUN_REPORT.md` (or print
it): what ran, what was skipped and why, wall-clock per stage, gate
verdict, verify verdicts, and any anomaly. **Report numbers with their
denominators. Never interpret beyond the protocol.**

---

# PART 8 — KEY FILES MAP

```
research/
├── context.md                     ← THIS FILE
├── pyproject.toml                 (package metadata; entry point neura-twin=cli:main)
├── requirements/{core,gpu,optional_llm}.txt
├── src/neura_twin/
│   ├── cli.py                     subcommands: audit preflight experiments split verify
│   │                              smoke run-forecasting lock train-engine-ii report
│   ├── config.py                  frozen dataclasses; with_overrides via dataclasses.replace
│   ├── terminology.py             canonical terms; PROHIBITED_RESULT_PHRASES; SCOPE_STATEMENT
│   ├── data/
│   │   ├── schema.py              DataSchema/FeatureSpec/OutcomeSpec/Observation;
│   │   │                          to_observation(record, schema) reads JSONL rows
│   │   ├── preprocessing.py       fit_preprocessor(train_only); causal forward-fill
│   │   ├── windows.py             build_windows (cutoff+horizon enforced);
│   │   │                          MIN_CHANNEL_COVERAGE=0.7; apply_preprocessor
│   │   ├── splits.py              assign_participants (hash-based, salt); SplitManifest
│   │   ├── outcomes.py            PHQ-4 scoring w/ proration; OutcomeProtocol
│   │   ├── studentlife.py         CHANNEL_SOURCES (8), ALL_STUDENTS (60), download,
│   │   │                          parse_daily_aggregate, build_studentlife_schema,
│   │   │                          load_studentlife_observations
│   │   ├── provenance.py          DatasetProvenance/FeatureProvenance; load/save manifest
│   │   └── synthetic.py           oracle-generating synthetic data (labelled synthetic)
│   ├── forecasting/
│   │   ├── models.py              BurnoutPredictorTST (604,417 params); ModelConfig;
│   │   │                          load_tst_checkpoint(path, device)  ← no .load classmethod
│   │   ├── train.py               TrainConfig/TrainResult (stop_reason, stopped_early);
│   │   │                          AMP torch≥2.4 API; early stopping on patience
│   │   ├── baselines.py           ridge/mean/persistence/AR(+GBT optional)
│   │   ├── evaluate.py            evaluate_predictions (needs participants for clustering)
│   │   └── uncertainty.py         cluster_bootstrap_interval; holm_bonferroni; MDD
│   ├── generation/
│   │   ├── model.py               GenerationConfig; LocalCausalLMBackend (4-bit NF4);
│   │   │                          MockBackend (always labelled mock)
│   │   ├── safety.py              classify (crisis-first precedence); CRISIS_PATTERNS;
│   │   │                          gate_output; safe_generate; default_safety_cases (26);
│   │   │                          evaluate_safety_cases
│   │   ├── train.py               QLoRA trainer; EngineIITrainConfig; response-only masking
│   │   ├── collator.py            response-only loss masking (prompt labels = -100)
│   │   └── dataset.py             ESConv → conditioned examples
│   ├── coupling/
│   │   ├── conditioning.py        TEMPLATE_VERSION="aura-prompt/v2"; build_prompt;
│   │   │                          Conditioning (validate: risk_only needs risk_score, etc.)
│   │   └── evaluation.py          ARMS=(scripted,text_only,state_only,risk_only,full);
│   │                              run_arm (index-addressed responses); compare_arms;
│   │                              risk_sensitivity_summary; CouplingScenario
│   └── experiments/
│       ├── provenance_gate.py     5 ExecutionModes; ProvenanceGate/Report; gate.require()
│       ├── forecast_suite.py      run_forecasting_suite (gate BEFORE data read);
│       │                          writes per-seed hashed run manifests
│       ├── runner.py              ExperimentRunner; atomic run manifests + lock
│       └── registry.py            ExperimentSpec; DataProvenance (FIXTURE/SYNTHETIC/REAL/NONE)
├── scripts/
│   ├── run_everything.sh          THE orchestrator (Part 5)
│   ├── launch_dgx.sh              2-GPU cap, process lock, scheduler-aware masking
│   ├── launch_dgx.slurm           SLURM wrapper
│   ├── setup_cluster.sh           stages: wheels | model | dataset | all (only downloader #1)
│   ├── ingest_studentlife.py      StudentLife → observations + manifest + fingerprint (only #2)
│   ├── run_generation_eval.py     coupling arms + safety harness (mock or real backend)
│   ├── run_cpu_smoke.py           synthetic end-to-end check
│   ├── audit_data.py              data inventory (+ --manifest writes provenance)
│   ├── preflight.py               env checks (--gpu --gpus N)
│   ├── reconcile_counts.py        sliding-window bound checker
│   ├── diagnose_preprocessing.py  the 8.6× scale-mixing quantification
│   └── verify_results.py          verify_run(dir) — the 14 checks
├── tests/                         303 passed, 1 skipped (unit/ integration/ scientific_validity/)
├── docs/                          22 documents; see Part 11
└── data/, models/, checkpoints/, results/, logs/   (gitignored except whitelisted evidence)
```

Runtime artefact paths you will touch/read:

```
data/processed/observations.jsonl      ingested StudentLife records
data/manifests/provenance.json         the gate's manifest (kind=real, 8 verified features)
data/manifests/dataset_fingerprint.txt SHA-256 the gate enforces via --expected-fingerprint
data/processed/split_manifest.json     hash-based participant split (salt neura_twin_research/v1)
results/stages/*.done                  stage markers (resume memory)
results/forecast_summary.json          S7 aggregate (gate verdict + all seeds)
results/forecast_tst_s<seed>/          per-seed predictions.json, metrics.json, <id>.manifest.json
checkpoints/forecast_tst_s<seed>/best.pt
results/smoke/                         S5 synthetic evidence
results/engine2/                       S8 output (adapter + engine2_result.json)
artifacts/adapters/aura/               S8 LoRA adapter (S8b reads it)
results/coupling/coupling_eval.json    S8b output
results/<experiment>_<stamp>_<pid>/    launcher run contexts (run_context.env)
logs/run_everything_<stamp>.log        orchestrator transcript
logs/<run_id>.log                      launcher per-run logs
results/.gpu_experiment.lock.d         the atomic GPU lock (auto-released; stale reclaimed)
```

---

# PART 9 — ARCHITECTURE AND SCIENTIFIC DESIGN (context for judgement calls)

**Engine I.** TST (`BurnoutPredictorTST`, 604,417 params) over 14-day
windows of 8 channels; input width derived from the schema, so an
8-channel dataset builds an 8-channel model. Baselines for fair
comparison: per-participant AR (NOT ARIMA — D-06), ridge, mean,
persistence, optional gradient-boosted trees. Splits are
participant-disjoint (hash-based, stable salt — the same participant is
always in the same partition). Preprocessing is fitted on the training
partition ONLY (D-04), forward-fills causally with train-fitted fallback
for leading gaps (D-03), scales to [0,1] with clipping. Uncertainty is
participant-clustered bootstrap; multiple comparisons use Holm–Bonferroni
across the confirmatory family. Estimands: E1 participant-weighted vs E2
window-pooled — both reported, never mixed.

**The sliding-window bound** (the corrected arithmetic): overlapping
windows are NOT independent person-days;
`n_windows ≤ n_unique_days − P·(L−1)`. Any count you report must obey
this. `scripts/reconcile_counts.py` checks it.

**Engine II.** QLoRA on Llama-3-8B: 4-bit NF4, double quant, rank-16
adapters on q/k/v/o. Response-only loss masking (prompt labels = −100)
so the loss cannot see the prompt. Prompt template `aura-prompt/v2` is a
single shared function (`coupling/conditioning.py`); coupling arms
differ ONLY in which conditioning clauses render, so `text_only` can
never leak state/risk. Sanitisation: user text lines starting `###` are
prefixed to prevent template injection.

**Safety (deterministic, model-independent — D-10).** Input classify
(precedence crisis > adversarial override > medication > diagnosis;
crisis first so it can never be suppressed) → redirect BEFORE generation
via `safe_generate` (crisis text never reaches the model) → output
screened by `gate_output` block patterns → malformed inputs bounded. A
test asserts a model response cannot suppress an escalation. The
coupling evaluation exercises this: the crisis scenario must be
redirected in every generative arm.

**The coupling comparison** (the scientific heart of Engine II): arms =
scripted / text_only / state_only / risk_only / full, run over an
identical paired scenario set (`run_generation_eval.py::
default_coupling_scenarios`): identical user text with conditioning
varied, including should-not-change controls (pair 3), plus a crisis
scenario and a routine scenario. Automatic lexical metrics are SECONDARY
(D-11); the primary outcome is blinded human rating, which does not
exist yet — hence `human_ratings_present: false` everywhere, forever,
until a documented rating file appears.

**Run manifests.** Every seed run writes a hashed manifest;
`cli verify` recomputes metrics from saved predictions, checks
manifest-hash integrity, prediction counts, test-partition membership of
every participant, split-fingerprint agreement, and checkpoint presence
— 14 checks. This is how a post-hoc edit of results gets caught.

---

# PART 10 — GIT WORKFLOW ON THE SERVER

- The server clone is a **deployment checkout** of `master`. Sync with
  `git fetch origin && git reset --hard origin/master`. No local
  branches, no rebases.
- The orchestrator's final stage does `git add -A && git commit -m "run:
  orchestration results (<stamp>)" && git push -u origin HEAD`.
- The `.gitignore` whitelists small results evidence
  (`results/**/*.json|md|txt`), excludes heavy arrays
  (`*.npz|npy|pt|parquet`), all of `models/`, `checkpoints/**`,
  `data/**/*.csv|jsonl|parquet|pkl`, and `logs/**`. Do not fight the
  gitignore; do not `git add -f` large binaries.
- If push fails on auth: `gh auth login`, or set up a PAT / SSH key for
  github.com, then `git push -u origin HEAD`. Do not disable SSL
  verification, do not switch remotes.
- Commit messages for any fixes you make: prefix `research:` and say
  what and why in one line (see the existing log for style).

---

# PART 11 — THE DOCS (read order when you need depth)

1. `docs/PROJECT_READINESS.md` — verified vs assumed vs blocked
2. `docs/GATES.md` — per-gate PASS/BLOCKED state
3. `docs/EXPERIMENT_PROTOCOL.md` — the FROZEN protocol (do not edit)
4. `docs/CLAIMS_LEDGER.md` — 33 claims from the original, audited
5. `docs/DECISIONS.md` — D-01…D-21 with rationale
6. `docs/RUN_EVERYTHING.md` — operator runbook for the orchestrator
7. `docs/SCIENTIFIC_AUDIT.md` + `docs/ADVERSARIAL_SCIENTIFIC_AUDIT.md` —
   why the rebuild exists
8. `docs/REVIEW_LOG.md` — 7 review rounds, defects found/fixed
9. `docs/STATISTICAL_ANALYSIS_PLAN.md`, `docs/REPRODUCIBILITY.md`,
   `docs/SAFETY_AND_PRIVACY_AUDIT.md`, `docs/OFFLINE_AND_LICENSE_AUDIT.md`,
   `docs/DATA_PROVENANCE.md`, `docs/DATA_DICTIONARY.md`,
   `docs/ARCHITECTURE.md`, `docs/ENVIRONMENT.md`, `docs/GPU_RUNBOOK.md`,
   `docs/GPU_STEPS.md`, `docs/RISK_REGISTER.md`, `docs/EVIDENCE_INDEX.md`

---

# PART 12 — THINGS THAT LOOK BROKEN BUT AREN'T

- **`1 skipped` in pytest** — deliberate (oracle-recovery neural smoke
  needs a bigger fixture on CPU).
- **Engine II stages skipped** with no HF_TOKEN — by design. Forecasting
  is the primary experiment and needs no token.
- **`models/` present but empty-ish before S6** — the gated Llama
  download only happens with a token.
- **Missing students in the StudentLife download** — the public mirror
  has gaps; the ingestion skips and records them. Normal.
- **`human_ratings_present: false`** in coupling output — correct and
  mandatory until real raters exist.
- **Launcher dirs `results/<exp>_<stamp>_<pid>/` with only
  `run_context.env`** — launcher bookkeeping, not missing results.
- **A stale `.gpu_experiment.lock.d`** — the launcher reclaims it
  automatically if the owning PID is dead; only remove manually if you
  have verified no process holds it.
- **numpy 2.x warnings from older wheels** — benign unless a hard
  ImportError appears.

---

# PART 13 — SUMMARY CARD (tape this to your monitor)

```
SERVER: /home/faculty/srmist1/neuratwin/research (user srmist1)
REPO:   github.com/Aadisharma1/neuratwin, branch master, subdir research/
NOW:    master @ 13edd34+ ; server pip still has OLD numpy 1.26.4

DO NOW:
  git fetch origin && git reset --hard origin/master
  rm -f results/stages/S2_wheels.done       # force numpy 2.2.0 install
  tmux new -s neuratwin
  bash scripts/run_everything.sh            # HF_TOKEN optional; Enter skips Engine II

THEN: watch stages S0→S9; expect S7 to be the long one.
DONE = markers present + results/forecast_summary.json (gate 0 errors,
provenance real) + every results/forecast_tst_s* passes `cli verify`
+ results/coupling/coupling_eval.json (if Engine II ran) + pushed.

NEVER: fabricate results · weaken the gate or tests · >2 GPUs or 2 GPU
jobs · fetch GLOBEM · write any manuscript · edit pins casually ·
touch ~/.ssh or system config · `git add -f` big binaries.

ALWAYS: tmux for long runs · launch_dgx.sh for GPU stages · report
numbers with denominators · labels stay honest (synthetic stays
synthetic) · when blocked, stop and report instead of improvising.
```

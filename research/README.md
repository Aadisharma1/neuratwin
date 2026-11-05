# Neura Twin Research

A research rebuild of a dual-engine digital wellness system: a **temporal
forecaster** that predicts a future behavioural-psychology outcome from
fourteen days of self-reported telemetry, and a **risk-conditioned language
model** that produces a supportive, non-diagnostic response informed by that
forecast.

This repository is a rebuild, not a continuation. It exists because an audit
of the original implementation found that its central scientific claims were
not supported by executed evidence. The audit is preserved here in full, and
every number in this project is traceable to an artefact.

> **Status:** the code, protocols, and test suites are complete and the
> suite is green (**299 passed, 1 skipped**). The executed dataset is the
> public **StudentLife** corpus (Wang et al., UbiComp 2014) — GLOBEM is
> under a registered data-use agreement this project does not hold, so the
> screening-outcome task runs on StudentLife's daily stress EMA. The suite
> has not been run on a GPU yet. See [`docs/GATES.md`](docs/GATES.md) for
> the per-gate state and [`docs/RISK_REGISTER.md`](docs/RISK_REGISTER.md)
> for the open blockers.

## Running everything, start to finish

One command takes a fresh clone to pushed, verified results:

```bash
git clone https://github.com/Aadisharma1/neuratwin.git
cd neuratwin/research
bash scripts/run_everything.sh
```

The script installs the pinned environment, asks for your Hugging Face
token when the gated Llama-3-8B weights are needed (press Enter to skip
Engine II; the forecasting suite is unaffected), downloads the public
StudentLife and ESConv corpora, runs the test suite and the CPU smoke
pipeline, runs the primary real-data forecasting suite behind the
provenance gate, runs the Engine II QLoRA fine-tune when the base model is
authorised, verifies every artefact, and pushes the results back to GitHub.
Interrupted runs resume where they stopped: every stage leaves a marker
under `results/stages/`, so just re-run the script.

The operator's runbook — prerequisites, stage list, troubleshooting, and
the manual stage-by-stage equivalent — is in
**[`docs/RUN_EVERYTHING.md`](docs/RUN_EVERYTHING.md)**.

`scripts/setup_cluster.sh` and `scripts/run_everything.sh` are the **only**
scripts that download anything, and they are explicit and staged. Nothing
in `src/` fetches a model, a dataset, or a wheel at import time or during a
run, so a training run is hermetic and its inputs are exactly the bytes the
provenance manifest records.

The two hard limits are enforced in code, not by convention: **at most two
GPUs** and **one experiment at a time**.

---

## What the audit found

The original manuscript's architecture is sound and reproducible. Its
*results* are not. Six claims are refuted on internal-consistency or
code-inspection grounds, and one describes research that was never performed:

| Finding | Detail |
|---|---|
| The target was a function of the model's own inputs | The forecasting target `C(X)` is a recency-weighted linear functional of the seven input channels — it is defined by the *synthetic surrogate* equation, so training against it measures reconstruction, not prediction. |
| The dataset size was arithmetically impossible | 15,842 windows × 14 days needs 221,788 person-days; the manuscript reports 17,720. |
| The test split did not follow from the stated policy | 20 % of 15,842 is 3,168; the manuscript reports 1,929. |
| The ablation and the main table used different quantities | The ablation figure labels its bars *validation* RMSE; the table reports *test* RMSE; both show 0.104. |
| A "supra-additive" interaction was exactly additive | 0.58 + 0.55 − 0.42 = 0.71, and the observed value is 0.71. |
| A hard-coded safety control did not exist | The manuscript claims crisis escalation "without generative mediation"; no such code was present. |
| A human-annotation study was reported that never happened | "Twelve-annotator study, Krippendorff's α = 0.74" — no raters, no rubric, no ratings. |
| The generative learning signal was degenerate | Every (context, reply) pair was replicated under twelve conflicting conditionings with the *same* reference reply, which penalises the very behaviour the work claimed. |

Full analysis: [`docs/SCIENTIFIC_AUDIT.md`](docs/SCIENTIFIC_AUDIT.md),
[`docs/ADVERSARIAL_SCIENTIFIC_AUDIT.md`](docs/ADVERSARIAL_SCIENTIFIC_AUDIT.md),
[`docs/CLAIMS_LEDGER.md`](docs/CLAIMS_LEDGER.md) (33 claims with
per-claim status and evidence).

---

## Layout

```
neura_twin_research/
├── src/neura_twin/
│   ├── config.py              canonical run configuration (validating)
│   ├── cli.py                 audit | preflight | experiments | split | verify | smoke
│   ├── data/                  schema, causal preprocessing, windows, splits, audit, oracle
│   ├── forecasting/           TST + baselines + losses + training + evaluation + uncertainty
│   ├── generation/            dataset lineage, backends, metrics, safety harness
│   ├── coupling/              prompt conditioning + the coupling experiment
│   ├── experiments/           registry, runner, reporting
│   └── utils/                 logging, reproducibility, integrity, checkpoints, resources
├── scripts/                   audit_data, preflight, run_cpu_smoke, launch_dgx.{sh,slurm}, verify_results
├── tests/                     unit · integration · scientific_validity
├── configs/                   base, forecasting, generation, dgx_a100_40gb
├── docs/                      audits, ledger, protocols, gates, runbook, reviews
└── results/ checkpoints/ logs/ data/   (artefact directories; empty is acceptable)
```

---

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements/core.txt                 # torch + numpy only
pip install -e .                                     # optional extras: baselines plots config llm dev
```

Everything runs **offline**. No paid API, no hosted inference, no telemetry,
no automatic downloads. `docs/OFFLINE_AND_LICENSE_AUDIT.md` inventories every
dependency with its licence and fallback.

Engine II is optional: without `transformers`/`peft`/`bitsandbytes` the
project still imports, Engine I still runs, and the generation tests use a
mock backend that is tagged so it can never be reported as a trained model.

---

## Running the checks

```bash
# unit + integration + scientific-validity suite
python -m pytest tests/ -q

# lint and type-check
ruff check src tests scripts
mypy src/neura_twin

# end-to-end pipeline on synthetic fixtures (writes results/smoke/)
python scripts/run_cpu_smoke.py

# environment preflight (run --gpu on the cluster)
python scripts/preflight.py --cpu
```

The suite covers the audit's requirements directly: hand-computed target
equations, temporal-leakage tests against the *production* preprocessing,
permutation diagnostics, oracle recovery, metamorphic invariants, split
disjointness, checkpoint integrity, GPU-count enforcement, and the safety
harness.

---

## Cluster execution

The project may use **at most two GPUs**, and only one GPU experiment at a
time. Both are enforced in code (`utils/resources.py`) and in the launcher
(`scripts/launch_dgx.sh`), which also refuses to override a scheduler's
device assignment.

```bash
# inside an allocation
bash scripts/launch_dgx.sh --gpus 2 --resume --offline -- \
    python scripts/preflight.py --gpu --gpus 2

# or via Slurm
sbatch --partition=<your-partition> scripts/launch_dgx.slurm --gpus 2 -- \
    python -m neura_twin.cli preflight --gpu --gpus 2
```

The cluster's GPUs are **40 GB** A100s, not the 80 GB devices the original
manuscript assumed; all memory budgeting targets 40 GB. The full procedure,
the run cards, and the failure playbook are in
[`docs/GPU_RUNBOOK.md`](docs/GPU_RUNBOOK.md).

---

## Ground rules this codebase enforces

1. **No claim without an artefact.** Every result links to a run ID, a
   configuration hash, a split fingerprint, saved predictions, and a metric
   file that `scripts/verify_results.py` recomputes.
2. **No synthetic result as a real one.** Every run carries a provenance
   label, and the reporter refuses to relabel it.
3. **No window-level statistics over dependent windows.** Uncertainty is
   clustered by participant, and the sampling unit is printed with every
   interval.
4. **No failed run hidden.** The registry keeps failures and interruptions
   visible, and the report lists them.
5. **No silent metric substitution.** An unavailable metric is reported as
   `not_evaluated` with a reason.
6. **No model-based safety control.** Crisis and diagnosis handling is
   deterministic, testable, and independent of the model's output.

---

## Documentation index

| Document | Purpose |
|---|---|
| [CLAIMS_LEDGER.md](docs/CLAIMS_LEDGER.md) | Every inherited claim, with status and evidence |
| [SCIENTIFIC_AUDIT.md](docs/SCIENTIFIC_AUDIT.md) | Target validity, feature provenance, statistics |
| [ADVERSARIAL_SCIENTIFIC_AUDIT.md](docs/ADVERSARIAL_SCIENTIFIC_AUDIT.md) | Attempted falsification, numerical coherence audit |
| [EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md) | The frozen experiment matrix and protocol |
| [STATISTICAL_ANALYSIS_PLAN.md](docs/STATISTICAL_ANALYSIS_PLAN.md) | Estimand, clustering, multiplicity, power |
| [DECISIONS.md](docs/DECISIONS.md) | 20 recorded decisions with rationale |
| [GATES.md](docs/GATES.md) | G0–G8 acceptance state |
| [RISK_REGISTER.md](docs/RISK_REGISTER.md) | Scientific risks and mitigations |
| [DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md) | Per-feature source status |
| [GPU_RUNBOOK.md](docs/GPU_RUNBOOK.md) | Cluster procedure and run cards |
| [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) | Exact commands, determinism, what to return |
| [REVIEW_LOG.md](docs/REVIEW_LOG.md) | Independent review findings and resolutions |
| [EVIDENCE_INDEX.md](docs/EVIDENCE_INDEX.md) | Claim → artefact index |
| [OFFLINE_AND_LICENSE_AUDIT.md](docs/OFFLINE_AND_LICENSE_AUDIT.md) | Dependency licences and offline procedure |
| [SAFETY_AND_PRIVACY_AUDIT.md](docs/SAFETY_AND_PRIVACY_AUDIT.md) | Data minimisation, safety policy |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | Module design and interfaces |
| [DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md) | Field definitions and units |
| [ENVIRONMENT.md](docs/ENVIRONMENT.md) | What this machine can and cannot do |

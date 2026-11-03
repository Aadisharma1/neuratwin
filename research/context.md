# Context — Neura Twin Research Rebuild

**One-document summary of everything done, everything decided, and what is
running right now.** Written 2026-11-03. If you only read one file, read
this.

---

## Page 1 — What this project is, in one paragraph

Neura Twin started life as a dual-engine digital-wellness platform: a
**behavioural forecaster** (predict a future psychological outcome from
self-reported phone telemetry) and a **risk-conditioned language model**
that produces a supportive, non-diagnostic reply informed by that forecast.
The original implementation lived at `D:\projects\urop\neura-twin`
(Next.js + Firebase frontend, PyTorch/Hugging Face backend, targeting
NVIDIA DGX A100 GPUs) and came with a 35-page manuscript.

An audit of that original work found its **central scientific claims were
not supported by executed evidence** — impossible arithmetic, mislabelled
metrics, a hard-coded safety path that did not exist in code, and a
human-rater study that never ran. Rather than patch it, the project was
**rebuilt from scratch** in a new directory,
`C:\Users\Aadi Sharma\OneDrive\Desktop\neura_twin_research`, with the
original kept read-only as an audited artefact (decision D-20).

The rebuild is a **scientifically valid research codebase**, not a product:
every number must trace to an artefact, every dataset must pass a
provenance gate, and no manuscript is written until the pre-registered
acceptance gates pass. It is published at
<https://github.com/Aadisharma1/neuratwin> under `research/`.

---

## Page 2 — Phase 1: the original platform and its manuscript

The original project (in the monorepo root, alongside the Next.js app)
implemented six phases: data ingestion, feature engineering, the
Time-Series Transformer forecaster (604,417 parameters), the QLoRA
fine-tuned generator (4-bit NF4, double quantisation, rank-16 LoRA), a
coupling layer that injects the forecast into the prompt, and a Firebase
deployment with Firestore security rules.

A 35-page manuscript was drafted in Elsevier format, then converted to
Springer/LNCS format after the Elsevier version "looked like a poem book."

**What the audit found in the manuscript and code:**

| Finding | Verdict |
|---|---|
| "221,788 person-days" claimed from 15,842 windows × 14 days | **Refuted** — sliding windows overlap; the correct bound is `n_windows ≤ n_unique_days − P·(L−1)` = 11,298 < 15,842 |
| Test split of 3,168 vs a stated 1,929 (20% of 15,842) | **Refuted** — neither number is producible by any stage of the pipeline |
| A figure and a table both reporting RMSE 0.104 | **Refuted** — one is validation RMSE, the other test RMSE; a labelling/copy error |
| "Supra-additive" engine interaction (0.58 + 0.55 − 0.42 = 0.71) | **Refuted** — the reported values are *exactly* additive, not supra-additive |
| A hard-coded crisis-escalation path | **Refuted by code inspection** — the path does not exist |
| A 12-annotator human-rater study | **Unsupported** — never executed |

All of this is preserved in full in `docs/SCIENTIFIC_AUDIT.md`,
`docs/ADVERSARIAL_SCIENTIFIC_AUDIT.md`, and `docs/CLAIMS_LEDGER.md`
(33 claims with statuses). The audit is not an accusation — it is the
reason the rebuild exists.

---

## Page 3 — Phase 2: the master directives (research rebuild)

The rebuild was driven by two master directives and one continuation:

**Master Directive Part I** — rebuild the research codebase with 18
sections: data contract, causal preprocessing, leakage-resistant splits,
provenance, baselines, forecasting, generation, coupling, safety,
experiments, reporting, verification, cluster deployment, docs, tests.
Hard rule: **no manuscript until FINAL PAPER GO**; never fabricate data;
at most 2 GPUs; offline operation; no paid APIs.

**Master Directive Part II** — adversarial validation, acceptance gates,
DGX hardening: the two-GPU cap and single-experiment lock moved into
code (`scripts/launch_dgx.sh`), not convention.

**Master Continuation** — five objectives, all `PASS` or honestly
`BLOCKED`:

1. **D-01 resolved**: the primary task became **future PHQ-4
   screening-outcome prediction** — predict a future, independently
   observed PHQ-4 total (0–12) from a 14-day window of behavioural
   channels ending at a prediction cutoff. This is *screening-outcome
   prediction*, not fatigue forecasting or diagnosis; the terminology
   layer (`src/neura_twin/terminology.py`) enforces that wording
   everywhere.
2. **Arithmetic corrected** with the sliding-window bound and a
   reproducible reconciliation tool (`scripts/reconcile_counts.py`).
3. **Provenance gate O-01 enforced**: five execution modes
   (`unit_test`, `synthetic_diagnostic`, `exploratory`,
   `primary_real_data`, `final_evaluation`); a run without a valid
   manifest is refused *before* data is read.
4. **Preprocessing fixed end-to-end**: causal forward-fill, train-only
   fitting, train-fitted fallback for leading gaps, 70% channel-coverage
   threshold, and a quantified 8.6× scale-mixing correction.
5. **Engine II trainer completed**: response-only loss masking
   (prompt tokens = −100), QLoRA config, atomic checkpoints.

Baseline after the continuation: **289 passed, 1 skipped**.

---

## Page 4 — Phase 3: dataset reality and the StudentLife substitution

The planned dataset, **GLOBEM**, is under a registered data-use agreement.
The project owner is not on the institute's authorised list and will not
pay for independent access. Decision: **no script will ever fetch
GLOBEM**; an authorised human must place it at `data/raw/` (D-21).

As the executed instantiation of the D-01 screening-outcome task, the
public **StudentLife corpus** (Wang et al., UbiComp 2014) was adopted:
60 undergraduates' phone logs with daily self-reported stress EMAs
(1–4). It is public, free, and legally clear. The ingestion module
(`src/neura_twin/data/studentlife.py`) parses the real 106-column
mirror CSVs, exposes **eight verified channels** (sleep, physical
activity, screen time, conversation, audio, phone charge, SMS, dark) —
not seven, because inventing a missing channel to satisfy a shape is
exactly what the audit forbids — and uses the daily stress EMA as the
outcome. `scripts/ingest_studentlife.py` downloads it, validates it,
writes `data/processed/observations.jsonl`, and emits the provenance
manifest plus a SHA-256 content fingerprint that the gate enforces.

Note the honest scope: StudentLife's stress EMA is a **self-reported
daily stress level, not a clinical instrument**. The study is a
screening-outcome study, and the schema says so in its own notes.

---

## Page 5 — Phase 4: the one-script orchestration and GPU deployment

The deployment model (D-21): the owner clones the repo on the GPU
machine and runs **one script** — nothing is downloaded on the dev
machine, nothing in `src/` fetches anything at import or run time.

`scripts/run_everything.sh` is that script. Stages:

| Stage | What it does | Idempotent? |
|---|---|---|
| S0 | Sanity: Python, visible GPUs (falls back to CPU) | — |
| S1 | Asks for `HF_TOKEN` once (only for the gated Llama-3-8B weights; Enter skips Engine II) | — |
| S2 | Installs pinned wheels (CUDA 12.1 torch) | marker |
| S3 | Downloads + ingests StudentLife → observations, manifest, fingerprint | marker |
| S3b | Downloads ESConv (only if Engine II will run) | marker |
| S4 | Full pytest suite — red suite never trains | marker |
| S5 | CPU smoke pipeline (synthetic, proves code paths) | marker |
| S6 | Downloads Llama-3-8B (only if token) | marker |
| S6b | GPU preflight (advisory) | marker |
| S7 | **Primary forecasting suite**, `primary_real_data`, gate-checked, 5 seeds, via `launch_dgx.sh` | marker |
| S8 | Engine II QLoRA fine-tune (only if model present), via `launch_dgx.sh` | marker |
| S8b | Coupling + safety evaluation (5 arms + deterministic safety harness) | marker |
| S9 | Verifies every artefact against its hashed run manifest, commits, pushes to GitHub | — |

Every GPU stage routes through `scripts/launch_dgx.sh`, which enforces
the **two-GPU hard cap**, the **one-experiment-at-a-time process lock**
(atomic `mkdir`), and **scheduler-aware device masking** (never widens a
SLURM allocation, may narrow it to 2). Interrupted runs resume where they
stopped. Run it inside **tmux** so SSH disconnects don't kill it.

---

## Page 6 — What was broken and fixed along the way (this session)

Pushing the orchestration exposed that several code paths had **never
actually been executed**:

- `run_arm` (the coupling arm runner) crashed on any model arm —
  missing `gate_output` import; responses slid out of scenario order
  past a mid-list safety redirect (silently misaligning metrics against
  references); a stale duplicate safety record; no count guard on the
  generator contract. All fixed, with 4 regression tests.
- The deterministic crisis classifier missed **"better off without
  me"** — one of the most common indirect crisis phrasings — and would
  have let it reach the model. Patterns added, labelled case set grew
  from 24 to 26, near-miss benign sentences verified to stay routine.
- `run_forecasting_suite` never wrote the run manifest that
  `neura_twin.cli verify` checks, so verification could never pass. It
  now writes a hashed `<run>.manifest.json` per seed; all 14
  verification checks pass (exit 0) on the fixture chain.
- `numpy==1.26.4` conflicted with pyarrow (needs NumPy ≥ 2.0) and killed
  the ESConv stage with an ImportError on the cluster. Pinned to
  `numpy==2.2.0` in `core.txt`/`gpu.txt`.
- ESConv download is now conditional on Engine II actually running, so
  a no-token run no longer dies on a dataset it doesn't need.

Test count over the project: 140 → 289 → **303 passed, 1 skipped**.

---

## Page 7 — Current state of the repository

**GitHub:** <https://github.com/Aadisharma1/neuratwin>, branch `master`,
research code under `research/`. Commits:

| Commit | What |
|---|---|
| `e0d710c` | Research project first pushed (research/) |
| `466f3e5` | StudentLife integration + one-script orchestration + runbook |
| `8d78a57` | Coupling evaluation made real; verification manifests; launcher-enforced GPU limits; crisis-pattern fix |
| `fba4cf1` | NumPy 2.2.0 pin (pyarrow conflict); conditional ESConv stage; docs sync |

**Local:** `C:\Users\Aadi Sharma\OneDrive\Desktop\neura_twin_research` —
303 tests passing, all scripts syntax-clean, working tree clean.

**Key artefacts a reader should know:**

- `docs/EXPERIMENT_PROTOCOL.md` — the frozen prediction protocol
  (window, cutoff, minimum history, features, outcome, horizon, split,
  metrics, uncertainty, seeds, stopping rule)
- `docs/GATES.md` — per-gate PASS/BLOCKED state
- `docs/CLAIMS_LEDGER.md` — 33 audited claims with statuses
- `docs/DECISIONS.md` — 21 decisions (D-01 … D-21)
- `docs/RUN_EVERYTHING.md` — the operator runbook for the GPU machine
- `docs/REVIEW_LOG.md` — 7 review rounds
- `scripts/run_everything.sh`, `scripts/ingest_studentlife.py`,
  `scripts/run_generation_eval.py`, `scripts/launch_dgx.sh`,
  `scripts/setup_cluster.sh`

---

## Page 8 — What is running / happening right now

The project is in **pre-GPU execution state**:

- The full pipeline (ingest → gate → windows → split → preprocess →
  train → evaluate → verify) has been executed end-to-end on a
  synthetic 12-student fixture in `primary_real_data` mode — the gate
  passed with all 8 features verified, training completed, and the
  verifier passed all 14 checks. The *metrics on that fixture are
  meaningless*; the chain is what was proven.
- The generation/coupling evaluation has been executed with a mock
  backend (labelled synthetic): all 5 arms run, the crisis scenario is
  correctly redirected before generation in every model arm, and the
  safety harness runs 26 labelled cases.
- The owner is about to run `bash scripts/run_everything.sh` on the
  SSH GPU server inside tmux, which will execute the real StudentLife
  forecasting suite on GPU and push the results back to GitHub.

Nothing is currently in flight on a GPU from this side — there is no
GPU here. The next event is the owner's cluster run.

---

## Page 9 — Exact commands for the GPU server (current)

```bash
ssh your-user@your-gpu-server
tmux new -s neuratwin
git clone https://github.com/Aadisharma1/neuratwin.git   # or: git fetch origin && git reset --hard origin/master
cd neuratwin/research
export HF_TOKEN=hf_xxx        # optional; only for Engine II (Llama-3-8B)
bash scripts/run_everything.sh
# detach: Ctrl-b d   |   reattach: tmux attach -t neuratwin
```

Variants: `--gpus 2`, `--cpu` (no GPU), `--epochs 5 --seeds 0,1` (pilot),
`--yes --no-push` (non-interactive, local only). If the push fails: `gh
auth login`, then `git push -u origin HEAD`. If anything dies, just
re-run the script — completed stages are skipped via `results/stages/`.

Before booking GPU time: request access to
<https://huggingface.co/meta-llama/Meta-Llama-3-8B> and create a read
token at <https://huggingface.co/settings/tokens> — approval can take
hours and is only needed for Engine II.

---

## Page 10 — What is deliberately NOT done, and why

| Item | State | Why |
|---|---|---|
| Manuscript | **Locked** | No writing until the pre-registered acceptance gates pass and FINAL PAPER GO is recorded in `docs/WORK_PLAN.md` |
| Real GPU results | Pending owner's cluster run | No GPU on the dev machine by design |
| 4-bit NF4 quantisation path | Unexecuted | bitsandbytes absent locally; activates on the CUDA cluster |
| Human raters for the generative outcome | Absent | Outputs carry `human_ratings_present: false` until a documented rating file exists; no human study is claimed |
| GLOBEM | Never fetched | Registered data-use agreement; placed manually at `data/raw/` by an authorised person if ever obtained |
| Test suite under the pinned venv | Not re-run | Dev env (Python 3.14, torch 2.10 CPU, numpy 2.4.2) ≠ pinned env (torch 2.4.1, numpy 2.2.0); the S4 stage re-runs it on the cluster before anything trains |

---

## Appendix A — Architecture at a glance

**Engine I — the forecaster.** A Time-Series Transformer
(`BurnoutPredictorTST`, 604,417 parameters) reads a 14-day window of
eight behavioural channels and predicts the future screening outcome.
Baselines for the fair comparison: per-participant autoregression (not
ARIMA — D-06), ridge, mean, persistence, and a gradient-boosted tree.
Training uses AMP with the torch ≥ 2.4 API, train-only-fitted
preprocessing, participant-disjoint hash-based splits (stable SHA-256
partition assignment), and participant-clustered bootstrap uncertainty
with Holm–Bonferroni correction across the confirmatory family.

**Engine II — the conditional generator.** A QLoRA fine-tune of
Llama-3-8B (4-bit NF4, double quantisation, rank-16 LoRA adapters on
q/k/v/o projections) trained on ESConv conversations with
**response-only loss masking** — prompt tokens are labelled −100, so the
loss cannot see the prompt. The prompt template (`aura-prompt/v2`) is a
single shared function; the coupling arms differ only in which
conditioning clauses are rendered, so a `text_only` prompt can never
leak state or risk.

**The safety layer is deterministic and model-independent** (D-10):
classify the user message (crisis > adversarial override > medication >
diagnosis, crisis first by design), redirect before generation via
`safe_generate`, then screen the output with `gate_output` against
blocking patterns. A model response can never suppress an escalation —
there is a test asserting exactly that. The classifier's crisis patterns
were extended after the coupling scenario set exposed that "better off
without me" was being missed.

**Data flow:** raw CSVs → validated `Observation` records → causal
windows (cutoff + horizon enforced) → train-fitted preprocessor →
participant-disjoint split → train → checkpoint → predict on test →
evaluate with denominators → hashed run manifest → verify → report.

---

## Appendix B — The statistical analysis plan, briefly

- **Estimands:** E1 participant-weighted vs E2 window-pooled; both are
  reported, never mixed.
- **Uncertainty:** participant-clustered bootstrap CIs
  (`cluster_bootstrap_interval`, with a minimum-cluster guard), paired
  cluster bootstrap for differences with finite-sample p-values.
- **Multiplicity:** Holm–Bonferroni across the confirmatory baseline
  family; minimum detectable difference computed from the clustered
  variance.
- **Metrics:** MAE, RMSE, R², Spearman; automatic lexical metrics
  (BLEU-4, ROUGE-L, embedding cosine) are **secondary** — the primary
  generative outcome is blinded human rating (D-11), and every rate
  carries its numerator and denominator (a rate on < 20 events is
  reported with the numerator alongside).
- **Reproducibility:** fixed seeds, `seed_everything`, atomic JSON
  writes, content fingerprints for every dataset, and a run manifest
  whose hash detects post-hoc edits.

---

## Appendix C — Risks and open blockers (from docs/RISK_REGISTER.md)

1. **No authorised real dataset on the dev machine** — the primary
   real-data experiment is gated until StudentLife is ingested on the
   cluster (this happens automatically in S3).
2. **GLOBEM unavailable** — substitution with StudentLife is
   deliberate and documented; it narrows the claim to a screening
   outcome on a public corpus, not the original clinical target.
3. **No human raters** — the generative primary outcome cannot be
   computed; `human_ratings_present` stays false.
4. **4-bit quantisation unexercised** — bitsandbytes absent locally;
   the backend raises an actionable error if requested without it.
5. **Pinned env ≠ dev env** — the S4 test stage re-runs the suite under
   the pinned wheels on the cluster before any training.
6. **GPU execution pending** — everything above is CPU-verified; the
   GPU run is the next event.

---

## Appendix D — How to read the docs

Start with `docs/PROJECT_READINESS.md` (verified vs assumed vs blocked),
then `docs/GATES.md` (per-gate state), then `docs/EXPERIMENT_PROTOCOL.md`
(the frozen protocol), then `docs/CLAIMS_LEDGER.md` (what the original
claimed vs what is now supported). For running things:
`docs/RUN_EVERYTHING.md`. For the original project's failures:
`docs/SCIENTIFIC_AUDIT.md` + `docs/ADVERSARIAL_SCIENTIFIC_AUDIT.md`.
Decisions live in `docs/DECISIONS.md`; reviews in `docs/REVIEW_LOG.md`;
the full claim-by-claim ledger in `docs/CLAIMS_LEDGER.md`.

**The one-sentence summary:** the original Neura Twin's claims did not
survive audit, so the project was rebuilt as a provenance-gated research
codebase around PHQ-4 screening-outcome prediction on the public
StudentLife corpus; 303 tests pass, everything is pushed to GitHub
(`fba4cf1`), and the next step is running `bash scripts/run_everything.sh`
inside tmux on the GPU server.


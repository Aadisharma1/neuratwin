# Work Plan — Master Continuation

**Date:** 2026-10-22
**Scope:** the five objectives of the master continuation, executed against the
repository as it actually exists.
**Baseline established before any edit:** `python -m pytest tests/ -q` →
**140 passed, 1 skipped, 0 failed**, exit code 0 (Python 3.14.2, torch
2.10.0+cpu, numpy 2.4.2, scikit-learn 1.8.0). The previous report of "140
passed" was therefore reproduced, not taken on trust. After this
continuation: **289 passed, 1 skipped, 0 failed**.

Status vocabulary: `NOT_STARTED` · `IN_PROGRESS` · `PASS` · `BLOCKED` · `FAIL`.

---

## Objective 1 — Resolve D-01

| # | Task | Status | Evidence |
|---|---|---|---|
| 1.1 | Adopt future PHQ-4 screening-outcome prediction as the primary task | `PASS` | `docs/DECISIONS.md` D-01 (resolved); `docs/EXPERIMENT_PROTOCOL.md` §2 |
| 1.2 | Implement PHQ-4 scoring, validity, and eligibility against labelled fixtures | `PASS` | `src/neura_twin/data/outcomes.py`; `tests/unit/test_outcomes.py` |
| 1.3 | Verify feasibility against the authorised dataset | `BLOCKED` | No authorised dataset exists in this environment (confirmed by a full-tree search). The outcome-processing code is implemented and tested against tiny labelled fixtures instead, and the primary real-data experiment is marked `BLOCKED` in `docs/GATES.md` G1/G2. **No assessment was fabricated.** |
| 1.4 | Freeze an explicit prediction protocol | `PASS` | `docs/EXPERIMENT_PROTOCOL.md` §2 (window, cutoff, minimum history, features, outcome, horizon, score range, missing-item rule, inclusion/exclusion, multi-assessment policy, split, metrics, uncertainty, seeds, baselines, selection, stopping rule) |
| 1.5 | Honest terminology, with an explicit compatibility layer | `PASS` | `src/neura_twin/terminology.py` (canonical terms, legacy aliases, prohibited phrases, scope statement); the conditioning prompt now says "predicted screening-outcome estimate (PHQ-4)" and the template version was bumped to `aura-prompt/v2`; `tests/unit/test_terminology.py` |
| 1.6 | Keep the synthetic target as a labelled diagnostic | `PASS` | `src/neura_twin/data/synthetic.py`; every synthetic run is labelled `synthetic` by the provenance gate and the reporting layer |

## Objective 2 — Correct the dataset-arithmetic reasoning

| # | Task | Status | Evidence |
|---|---|---|---|
| 2.1 | Replace the "15,842 × 14 person-days" argument with the correct sliding-window bound | `PASS` | `docs/SCIENTIFIC_AUDIT.md` §2 and `docs/ADVERSARIAL_SCIENTIFIC_AUDIT.md` §2.3 now use the exact inequality `n_windows ≤ n_unique_days − P·(L−1)`, state the contiguity assumption, and no longer claim that window-day instances equal unique person-days. The claim's *status* was softened to `QUALIFIED` rather than `REFUTED`, because the inconsistency is real but the original reasoning was not sound. |
| 2.2 | Build a reproducible count-reconciliation tool | `PASS` | `scripts/reconcile_counts.py`; `tests/unit/test_count_reconciliation.py` |
| 2.3 | Audit the 3,168 vs 1,929 test-count discrepancy separately | `PASS` | `docs/CLAIMS_LEDGER.md` C-12 now records the investigation: 1,929 is not 20 % of 15,842, and no stage of the implemented pipeline produces 3,168 either; the discrepancy is a genuine reporting inconsistency whose cause cannot be determined without the original code, so it remains `QUALIFIED` rather than resolved. |
| 2.4 | Audit the ablation-figure / forecasting-table overlap | `PASS` | `docs/CLAIMS_LEDGER.md` C-17: the figure reports *validation* RMSE and the table *test* RMSE, and the original code retains a single `best.pt` selection on validation MAE, so the identical 0.104 can arise from a labelling error or from a copied value; the original code was not available to discriminate, so the entry remains `QUALIFIED` and the new pipeline records validation and test metrics separately. |
| 2.5 | Verify the additivity claim | `PASS` | `docs/ADVERSARIAL_SCIENTIFIC_AUDIT.md` §2.3 N-06: the reported values reproduce the additive expectation exactly (0.42 + 0.16 + 0.13 = 0.71), so the claim of supra-additivity is unsupported; `tests/unit/test_claim_arithmetic.py` asserts the arithmetic and the interpretation |

## Objective 3 — Enforce the provenance gate

| # | Task | Status | Evidence |
|---|---|---|---|
| 3.1 | One authoritative gate returning structured results | `PASS` | `src/neura_twin/experiments/provenance_gate.py` → `ProvenanceReport` with `passed`, `dataset_id`, `dataset_version`, `schema_version`, `feature_provenance_status`, `target_validity_status`, `split_manifest_status`, `issues`, `required_actions` |
| 3.2 | Five execution modes, with the mode unable to lower the bar | `PASS` | `ExecutionMode`; a synthetic fixture is refused for `primary_real_data` and `final_evaluation` |
| 3.3 | A manifest model that distinguishes "absent" from "verified" | `PASS` | `src/neura_twin/data/provenance.py`; `load_provenance_manifest` raises `FileNotFoundError` when the manifest is absent |
| 3.4 | Negative tests (unknown source, missing file, missing target, bad target timestamp, inconsistent split, synthetic fixture in a primary run, fingerprint mismatch, final evaluation under a mutable configuration) | `PASS` | `tests/unit/test_provenance_gate.py` — 10 negative tests, all passing |
| 3.5 | Positive tests (unit-test and synthetic-diagnostic paths remain runnable) | `PASS` | `tests/unit/test_provenance_gate.py` — 9 positive tests, all passing |
| 3.6 | Enforcement before expensive allocation, in the real paths | `PASS` | `src/neura_twin/experiments/forecast_suite.py` evaluates the gate before the data is read; `src/neura_twin/experiments/runner.py` refuses a failed gate and records the verdict in the run manifest; `scripts/run_cpu_smoke.py` runs in `synthetic_diagnostic` mode |

## Objective 4 — Preprocessing end to end

| # | Task | Status | Evidence |
|---|---|---|---|
| 4.1 | Review the full preprocessing lifecycle | `PASS` | `docs/ARCHITECTURE.md` §preprocessing; explicit raw-vs-scaled separation, fit/transform separation, frozen transform for inference |
| 4.2 | Fix the causal forward-fill path in production | `PASS` | `src/neura_twin/data/windows.py::apply_preprocessor` now forward-fills causally within the window, uses the train-fitted median only for leading gaps, and scales every cell identically; `tests/scientific_validity/test_no_leakage.py::TestProductionPathLeakage` |
| 4.3 | Replace the fully-observed-day rule with a configurable coverage threshold | `PASS` | `MIN_CHANNEL_COVERAGE = 0.7` in `data/windows.py`, documented with its rationale and tested across cell-level missingness patterns |
| 4.4 | Preprocessing regression tests, including a scale-mixing test | `PASS` | `tests/unit/test_preprocessing_lifecycle.py` (13 tests) |
| 4.5 | Quantify the correction as a labelled diagnostic | `PASS` | `scripts/diagnose_preprocessing.py`; the before/after numbers are recorded in `docs/REVIEW_LOG.md` §3d and labelled as a fixture diagnostic, not prospective performance |

## Objective 5 — Baselines

| # | Task | Status | Evidence |
|---|---|---|---|
| 5.1 | Fix the AR baseline, or document it as inapplicable | `PASS` | `src/neura_twin/forecasting/baselines.py::AutoregressiveBaseline` now fits on each participant's chronological pre-cutoff series, never on concatenated prefixes, and never on a scalar per window; `tests/unit/test_baseline_integrity.py` |
| 5.2 | Baseline integrity tests (fit completes, partition use, prediction count, non-finite rejection, artefact saving, independent metric verification) | `PASS` | `tests/unit/test_baseline_integrity.py` (9 tests) |
| 5.3 | Fair comparison and compute discipline | `PASS` | `docs/EXPERIMENT_PROTOCOL.md` §4 records the shared input contract, the per-model tuning budget, and that CPU execution is appropriate for the baseline scale |

## Objective 6 — Engine II

| # | Task | Status | Evidence |
|---|---|---|---|
| 6.1 | Dataset interface preserving conversation identity | `PASS` | `src/neura_twin/generation/dataset.py` (pre-existing): `Conversation`, `extract_pairs`, lineage manifest |
| 6.2 | Collator with response-only loss masking | `PASS` | `src/neura_twin/generation/collator.py`; `tests/unit/test_engine2_training.py` |
| 6.3 | QLoRA trainer that is testable without weights | `PASS` | `src/neura_twin/generation/train.py`; the trainer is exercised with a tiny fake model and tokenizer |
| 6.4 | No automatic model or dataset download inside the project | `PASS` | The base model is loaded from a local path with `local_files_only=True`; a bare remote identifier is refused. The cluster's one-time fetch is an explicit, staged script: `scripts/setup_cluster.sh` (decision D-21) |
| 6.5 | Masking is verified to affect the loss | `PASS` | `tests/unit/test_engine2_training.py` asserts that (a) the prompt positions carry no label, and (b) with a position-wise model, changing a prompt token does not change the loss, while changing the response does. **Precise invariant:** the prompt is never a *training target*; it remains the *context*, so the loss may legitimately depend on the prompt through the causal position that predicts the first response token. The claim "the loss is independent of the prompt" would be false, and is not made. |

## Cluster deployment (per the project owner's instruction)

| # | Task | Status | Evidence |
|---|---|---|---|
| C-1 | The project is deployed by cloning a repository and running one setup command on the GPU machine | `PASS` | `scripts/setup_cluster.sh --stage all`: wheels (CUDA 12.1 torch) → gated base model (requires `HF_TOKEN`) → public ESConv → a report of what is present |
| C-2 | The training path itself remains hermetic | `PASS` | `src/` never downloads; `local_files_only=True`; remote identifiers are refused by `resolve_local_model_path` |
| C-3 | GLOBEM is not auto-downloaded | `PASS` | It is under a registered data-use agreement; the setup script states that a human must place it at `data/raw/` and then run `scripts/audit_data.py` |

## Environment and dependency work

| # | Task | Status | Evidence |
|---|---|---|---|
| E-1 | Record the real environment | `PASS` | `docs/ENVIRONMENT.md` (updated with the actual installed versions) |
| E-2 | Fix transformers-5 compatibility | `PASS` | `src/neura_twin/generation/model.py::_accepts_dtype_kwarg` selects `dtype=` on v5 and `torch_dtype=` on v4 |
| E-3 | Pins that match what is actually installed and tested | `PASS` | `requirements/optional_llm.txt` now pins the 5.x generation, with a comment recording the tested versions |
| E-4 | Optional dependencies absent | `PARTIAL` | `bitsandbytes`, `pytest-cov` and `mypy` are absent in this environment. The code degrades cleanly: the 4-bit path raises an actionable error, and coverage/type-checking gates are reported as not runnable rather than silently skipped. |

## Explicitly out of scope for this continuation

* GPU execution, cluster access, dataset or weight download — forbidden, and
  not attempted.
* Any research manuscript — forbidden, and none was written. The pre-existing
  manuscript in the audited original project is untouched.

---

## FINAL PAPER GO — 2026-11-05 (owner decision)

Decision D-23 lifts the manuscript block; decision D-22 adopts the
amendment-v2 estimand. The 2026-10-22 continuation's "out of scope" note
above excluded manuscript work **for that continuation**; it is
superseded from this date by the owner's FINAL PAPER GO.

| # | Item | Status | Evidence / numbers |
|---|---|---|---|
| GO-1 | Amendment v2 adopted: the primary estimand is the personalized Digital Twin | `PASS` | `docs/EXPERIMENT_PROTOCOL_AMENDMENT_V2.md` (v2.0.0, 2026-11-05); `docs/DECISIONS.md` D-22 |
| GO-2 | v1 real-data run complete: the cold-start estimand executed on the real StudentLife corpus | `PASS` (result: null) | 29 students (public mirror), 1447 observations, 784 windows; provenance gate 0 errors, provenance `real`; 5 seeds: MAE ≈ 1.088–1.096, R² ≈ −0.05..−0.07, Spearman ≈ 0 ± 0.09; pushed to branch `dgx-run`, commit `3c26bda`. Retained as a labelled comparison estimand (`cold_start_v1`) — never pooled or averaged with v2 numbers. |
| GO-3 | v2 twin suite implemented and being executed | `IN_PROGRESS` | `src/neura_twin/data/twin_targets.py`, `src/neura_twin/data/twin_windows.py`, `src/neura_twin/forecasting/twin_model.py`, `src/neura_twin/experiments/twin_suite.py`; CLI `python -m neura_twin.cli run-twin` (horizons 1,3; seeds 0–4; ablations `sleep,screen_phone_usage,social_activity,target_lags`); outputs to `results/twin_suite/` |
| GO-4 | Engine II (QLoRA fine-tune of the conditional generator) | `BLOCKED` | Pending `HF_TOKEN` with access to the gated `meta-llama/Meta-Llama-3-8B`. Scripts prepared: `scripts/setup_cluster.sh --stage model\|dataset`, `python -m neura_twin.cli train-engine-ii`, `scripts/run_generation_eval.py`, `scripts/run_engine2_arms.sh`. Exact commands: `docs/ENGINE_II_RUNBOOK.md`. Nothing in `src/` downloads anything (D-21). |

Reporting rules under FINAL PAPER GO (per D-23, D-12, D-14): the paper
reports real executed numbers only, **including the v1 null result**,
which is reported as a finding about the cold-start estimand; Engine II
and the coupling/safety evaluation are reported as blocked, with their
blocking condition, until they execute — never imputed, estimated, or
substituted with a mock-backend output.

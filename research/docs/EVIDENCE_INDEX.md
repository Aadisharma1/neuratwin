# Evidence Index

An index of **actual evidence**, not a narrative. Each row links a claim to
the artefact that supports it, and states explicitly when no artefact
exists.

| Claim | Statement | Status | Evidence artefact | Verified by |
|---|---|---|---|---|
| C-02 | The TST has 604,417 trainable parameters | `REPRODUCED` (in the original project) | `D:\projects\urop\neura-twin\backend\runs\tst_smoke\train_log.txt`; `backend/ml/tst_model.py` | The parameter count is re-derived by hand in `docs/CLAIMS_LEDGER.md` C-02 and asserted in `tests/unit/test_models_baselines_metrics.py::TestModels::test_tst_parameter_count_matches_the_audited_value` (written, **not executed**) |
| C-03 | The architecture matches the stated specification | `REPRODUCED` (code) | `backend/ml/tst_model.py`; `backend/tests/test_tst_model.py` | Executed in the original project (41 passed) |
| C-08 | The synthetic surrogate matches its documented parameters | `REPRODUCED` | `backend/ml/synthetic_data.py`; executed output in the original session | Executed: label mean 0.514, s.d. 0.177, p5–p95 [0.218, 0.810] |
| C-11 | 15,842 windows is compatible with 17,720 person-days | `QUALIFIED` | `docs/ADVERSARIAL_SCIENTIFIC_AUDIT.md` §2.3 (N-01); `scripts/reconcile_counts.py` | The sound test is the sliding-window bound `n_windows ≤ n_unique_days − P·(L−1)`: 17,720 − 494×13 = **11,298** < 15,842, a 40 % excess. The earlier "221,788 person-days" argument was unsound (windows overlap) and has been withdrawn |
| C-12 | The test split follows from the stated policy | `REFUTED` | Arithmetic N-02 | 20 % of 15,842 = 3,168 ≠ 1,929 |
| C-17 | The ablation figure and the forecasting table measure the same thing | `REFUTED` | OM labels | One is validation RMSE, the other test RMSE; both show 0.104 |
| C-19 | The observed interaction is supra-additive | `REFUTED` | Arithmetic N-06 | 0.58 + 0.55 − 0.42 = 0.71 = observed 0.71 (exactly additive) |
| C-21 | 89,784 examples represent 89,784 independent signals | `REFUTED` | `backend/ml/llm_trainer.py` `build_conditioned_examples`; `docs/ADVERSARIAL_SCIENTIFIC_AUDIT.md` §2.5 | 7,482 distinct reference replies; the objective asks for identical text from conflicting prefixes |
| C-29 | A twelve-annotator study was conducted | `UNSUPPORTED` | Absence of any rating file, rubric, or rater record in either project | No artefact exists; the claim must be deleted |
| C-31 | Crisis escalation is hard-coded | `REFUTED` | `backend/ml/llm_trainer.py`, `backend/ml/inference_pipeline.py` | No crisis-detection or escalation code exists in the original implementation |
| C-22, C-23 | NF4 storage cost 4.127 bits/param; LoRA parameters 13.63 M | `ARITHMETIC_VERIFIED` | Recomputation in `docs/CLAIMS_LEDGER.md` | Independent recomputation from the architecture |
| Q-1 | The pipeline recovers a known generating function | **PARTLY VERIFIED** | `tests/scientific_validity/test_oracle_recovery.py` | The oracle generator and its label alignment were **both defective** when first executed (crash on missing channels; a label window misaligned with the input window, giving R² = −0.33). Both are fixed, the alignment invariant is now **enforced** (a sparse outcome schedule raises), and a **live** test asserts `target == oracle(window ending at the cutoff)`. The recovery test itself is still skipped because the fixture is too small for a neural run |
| Q-2 | The train/test split does not leak | **VERIFIED (by execution)** | `tests/scientific_validity/test_no_leakage.py`; `tests/scientific_validity/test_metamorphic.py` | A reviewer executed the suite and found six critical data-integrity defects (unnormalised participant IDs, duplicate rows overwriting labels, cross-participant imputation leakage, a typo'd split key, out-of-range values flattening a channel, a vacuous metamorphic test). All are fixed and the suite now passes |
| Q-3 | Permuting training labels destroys predictive skill | **NOT YET VERIFIED** | `tests/scientific_validity/test_permutation_diagnostics.py` | Written; never executed |
| Q-6 | The safety harness classifies its labelled cases correctly | **NOT YET VERIFIED** | `tests/unit/test_generation_safety_conditioning.py`; `src/neura_twin/generation/safety.py` | Written; never executed. The reviewer found the safety layer had **zero call sites** and that the near-miss set was too small; both are fixed, and an output-side gate and a false-redirect counter were added |
| G-0 | The project enforces a two-GPU maximum | **NOT YET VERIFIED** | `src/neura_twin/utils/resources.py`; `scripts/launch_dgx.sh`; `tests/unit/test_config_integrity_resources.py` | Written; never executed. The launcher now narrows an oversized allocation to two devices and uses an atomic `mkdir` lock; the in-process guard is still advisory (O-05) |
| E-15 | The rebuild's oracle label distribution differs from the original's | `src/neura_twin/data/synthetic.py`, measured on 40 participants x 120 days | mean 0.461, s.d. 0.164, p5-p95 [0.173, 0.723] (the original's figures are 0.514 / 0.177 / [0.218, 0.810]) — recorded, and the ledger attributes each to its own project |
| A-1 | The original implementation's defects are real | **VERIFIED (by execution)** | `docs/REVIEW_LOG.md`; three reviewer agents executed the suite and reported **21 failed, 100 passed, 4 errors** against the pre-fix code, and independently reproduced the unimportable module, the generator crash, the label misalignment (R² = −0.33), and the manifest/verifier gaps | After the fixes the suite reports **289 passed, 1 skipped**; the second round found 6 fix-induced regressions, all corrected |
| — | Any real-data forecasting result | **DOES NOT EXIST** | — | No authorised data; no run |
| — | Any language-model generation result | **DOES NOT EXIST** | — | No weights, no corpus, no run; the trainer itself is not implemented (O-10) |
| — | Any human-evaluation result | **DOES NOT EXIST** | — | No raters, no rubric, no ratings |
| E-16 | The provenance gate refuses a primary run without a verified manifest, a valid future outcome, and a consistent split | `src/neura_twin/experiments/provenance_gate.py`; `tests/unit/test_provenance_gate.py` (19 tests) | 10 negative and 9 positive cases pass |
| E-17 | The PHQ-4 outcome code: scoring, proration, validity, eligibility, lead times | `src/neura_twin/data/outcomes.py`; `tests/unit/test_outcomes.py` | 20 tests pass against hand-computed values |
| E-18 | The preprocessing correction, quantified against a defective reference | `scripts/diagnose_preprocessing.py` | corrected RMSE 0.016711 vs defective 0.142971 (8.6x), 0 vs 3,560 cells outside [0,1] — a fixture diagnostic, not a performance result |
| E-19 | The count reconciliation, including the sliding-window bound | `scripts/reconcile_counts.py`; `tests/unit/test_count_reconciliation.py` | the bound holds on the fixture; the manuscript's own triple fails it (bound 11,298 < 15,842) |
| E-20 | Engine II's response-only objective | `src/neura_twin/generation/collator.py`, `train.py`; `tests/unit/test_engine2_training.py` | 40 tests pass; the prompt positions are never supervised |
| — | Any GPU measurement | **DOES NOT EXIST** | — | No cluster access; the preflight has never been executed |

## Artefact conventions

| Artefact | Path | Notes |
|---|---|---|
| Run manifest | `results/<run_id>.manifest.json` | Contains the content hash and the completion checklist |
| Run context | `results/<run_id>/run_context.env` | GPUs, offline flag, command, exit status |
| Predictions | `results/<run_id>/predictions.json` | The input to metric recomputation |
| Metrics | `results/<run_id>/metrics.json` | Independently recomputable by `scripts/verify_results.py` |
| Split manifest | `data/manifests/split_manifest.json` | Fingerprinted; recorded in every run |
| Checkpoint | `checkpoints/best.pt` | Atomic, integrity-hashed, resumable state |
| Environment | `results/preflight.json` | Full environment capture for a run |
| Report | `results/<experiment>_report.json` + `.md` | Carries provenance labels and every seed |

## How to use this index

A claim may be cited only if its row names an artefact that exists and a
verification procedure that has been executed. Rows marked "written; never
executed" describe *intent*, not evidence, and must be reported as such.

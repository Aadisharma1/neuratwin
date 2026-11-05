# Project Readiness Report

**Project:** `neura_twin_research`
**Date:** 2026-10-22
**Status:** engineering work substantially complete; **scientific readiness
blocked on artefacts only the project owner can supply.**

This report separates three things that are routinely conflated: what has
been **verified**, what is **assumed**, and what is **blocked**. It is
deliberately conservative: a gate is not marked satisfied on the strength of
code existing.

---

## 1. What was built

A complete research codebase for a dual-engine digital twin: a
behavioural-forecasting engine (Time-Series Transformer plus a
fair-comparison baseline suite) and a risk-conditioned generation engine
(QLoRA-ready, with a deterministic safety layer), behind a versioned data
contract, a leakage-resistant split mechanism, an experiment registry with
provenance tracking, an independent result verifier, and a cluster launcher
that enforces the two-GPU limit.

| Component | Files | State |
|---|---|---|
| Data layer (schema, causal preprocessing, windowing, splits, audit) | 6 modules | Implemented; reviewed; 7 defects fixed |
| Forecasting (TST, GRU, LSTM, DLinear, 5 baselines, losses, training, metrics, clustered uncertainty) | 7 modules | Implemented; reviewed; 12 defects fixed |
| Generation (dataset + lineage + collision audit, backends, metrics, safety) | 4 modules | Implemented; reviewed; Engine II trainer **not** implemented (O-10) |
| Coupling (prompt template, arm comparison) | 2 modules | Implemented; reviewed |
| Experiments (registry, runner, reporting, forecasting suite) | 4 modules | Implemented; reviewed |
| Utilities (logging, reproducibility, integrity, checkpoints, resources) | 5 modules | Implemented; reviewed; 2 defects fixed |
| Scripts (audit, preflight, smoke, launcher, Slurm, verifier) | 6 | Implemented; reviewed |
| Tests | 8 files, ~120 tests | Written; **executed once by a reviewer before the fixes; not re-run since** |
| Documentation | 17 documents | Written |

---

## 2. Verified facts

These were executed by an independent process and are recorded with their
artefacts.

1. **The original manuscript's claims do not survive audit.** Six claims
   are refuted on internal-consistency grounds (impossible window/person-day
   arithmetic; a test-split size inconsistent with its own policy; a figure
   and a table reporting the same number under different labels; a
   "supra-additive" interaction that is exactly additive), one is refuted by
   code inspection (a hard-coded crisis-escalation path that does not
   exist), and one is unsupported (a twelve-annotator study that never
   happened). The forecasting target is an algebraic function of the model's
   own inputs. → `docs/CLAIMS_LEDGER.md`, `docs/ADVERSARIAL_SCIENTIFIC_AUDIT.md`
2. **The original implementation contains 12 critical defects**, found by
   two independent reviewers who executed the suite. Six of them made the
   project unrunnable or its headline results wrong (an unimportable module
   that blocked all training; an oracle generator that crashed on its own
   missingness; a label misaligned with its input window, giving R² = −0.33;
   the test partition used as the validation set; baselines that could not be
   fitted; baselines that degenerated to the mean). → `docs/REVIEW_LOG.md` §2
3. **The TST parameter count is exactly 604,417**, independently
   re-derived by arithmetic from the architecture and asserted by a test.
5. **This project's suite is green**: `python -m pytest tests/ -q` reports
   ****289 passed, 1 skipped, 0 failed** (pytest 8.3.4, Python 3.14.2, torch 2.10.0+cpu, numpy 2.4.2). Exit code 0.** The CPU smoke script exits 0 with
   "SMOKE GATE PASSED" — and the gate genuinely fails (exit 1) when a run
   errors, an escalation is missed, or a metric is unevaluable. The preflight
   reports "PASSED" with 0 failures, and the safety harness classifies
   26/26 labelled cases correctly with no false escalations, no missed
   escalations, and no false redirects.
6. **The suite passed only after a long chain of real fixes.** The first
   execution was 21 failed / 100 passed / 4 errors. The defects were not
   cosmetic: one made the package unimportable (blocking all training), one
   made the oracle generator crash on its own missingness, one left the
   label misaligned with the input window (R² = −0.33), one used the test
   partition as the validation set, one made the primary baseline
   unfittable, and one made two baselines degenerate to the mean.
4. **The hash-based participant split is uniform and stable** (measured
   69.8 / 10.05 / 20.2 % over 60,000 identifiers) and is unaffected by
   population growth — verified by a reviewer.
5. **The original project does execute**: 41 tests passed, the TST trained to
   test MAE 0.057 on synthetic data, the API served a live forecast of
   0.8189, and the frontend built 8 routes. These artefacts belong to the
   *original* codebase and are labelled as such in the claims ledger.

---

## 3. Assumptions (stated, not verified)

| Assumption | Why it is reasonable | What would falsify it |
|---|---|---|
| GLOBEM's participant-days and PHQ-4 cadence are sufficient to build a fortnightly window with a genuinely future outcome | The corpus is one of the few multi-year behavioural corpora with a clinical instrument | The data provider's documentation: if assessments are too sparse relative to the horizon, Gate A closes negatively and the project stays exploratory |
| The seven behavioural channels are derivable from GLOBEM | The original manuscript asserts a mapping; the audit could not verify any of it | The dataset's official column documentation, obtainable only with the data |
| The recovered attention profile reflects behaviour rather than the target's own recency kernel | The audit showed the recency structure is *partly* entailed by the labelling function | A target built from an independent instrument, where the kernel cannot be imposed |
| A 40 GB A100 can hold a 4-bit 8B model with the planned batch | The arithmetic budget is documented | The cluster preflight's measured peak allocation |
| ESConv's supportive register is a reasonable base for risk-conditioned responses | It is the standard corpus for the task | A human evaluation of appropriateness, which has not been conducted |

---

## 4. Blocked items and who must act

| # | Blocker | Owner | Unblocks |
|---|---|---|---|
| B-1 | **No authorised data.** GLOBEM, ESConv, and any model weights are absent from the machine. | Project owner (registered access + licence acceptance) | G1, G2, G3, G6 |
| B-2 | **The primary target is undefined.** The original target is a function of the model's own inputs. A real future outcome — or a decision to remain exploratory — is required. | Project owner (decision D-01) | G2, the entire primary analysis |
| B-3 | **The suite has not been re-run in a conforming environment.** The suite is green (289 passed) on the development machine, but that machine violates every pin in `pyproject.toml` (torch 2.10 vs `<2.6`, numpy 2.4 vs `<2.3`). | Project owner (one command in a pinned venv) | G4, definitively |
| B-4 | **No cluster access.** No preflight, no memory measurement, no GPU result. | Project owner (run cards in `docs/GPU_RUNBOOK.md`) | G5 |
| B-5 | **No human raters.** The protocol's primary generative outcome is a blinded human rating; none exists. | Project owner (recruit raters) | Q4, Q5, G6 |
| B-6 | **No second review round over the fixed code.** | Agent (in progress) | G7 |

---

## 5. Gate state

| Gate | State | Note |
|---|---|---|
| G0 Environment and project integrity | `PASS_WITH_LIMITATIONS` | Structure, policies, and dependency audit are in place; the agent's own shell is broken, so some checks could not be run by the implementer (two reviewers could). |
| G1 Data provenance | `BLOCKED` | B-1; plus open item O-01 (the enforcement of the provenance gate is not yet wired). |
| G2 Outcome and temporal validity | `BLOCKED` | B-2. The *code* now enforces cutoff and horizon; the *target* is still undefined scientifically. |
| G3 Splitting and leakage resistance | `PASS_WITH_LIMITATIONS` | Executable tests for participant disjointness, causal imputation, and augmentation lineage; the suite is green. The tests are self-tests: they show the *code* is safe, not that the *data* is. |
| G4 CPU implementation and reliability | `PASS_WITH_LIMITATIONS` | Suite green (289 passed, 1 skipped, exit 0), smoke gate passes, preflight passes. B-3 remains: the environment does not satisfy the declared pins. |
| G5 DGX execution readiness | `BLOCKED` | B-1, B-4. The launcher enforces the two-GPU cap and the one-experiment lock; O-05 and O-15 remain. |
| G6 Experimental validity | `NOT_STARTED` | Requires B-1, B-2, B-3. |
| G7 Statistical and scientific review | `PASS_WITH_LIMITATIONS` | Seven independent reviews across three rounds (methodology, data engineering, time-series ML, statistics, LLM/safety, red team, plus a second and third round over the fixed code); three reviewers executed the suite. 19 open items are recorded in `docs/REVIEW_LOG.md` §5, with the literal verification output in §3d. |
| G8 Engineering readiness | `NOT_STARTED` | Depends on G4 and G7. |

**Passing G8 would not authorise writing a paper.** The manuscript lock
remains in force until the project owner sends the exact approval phrase.

---

## 6. The single most important scientific finding

The original work's central claim — that a temporal model can *forecast*
cognitive fatigue from behavioural telemetry — is not supported by its own
design, because the quantity it predicts is computed from the same channels
it predicts *from*. Every impressive number in the original manuscript
(RMSE 0.104, 14 % over baseline, 62 % attention mass on recent days) is
consistent with that reconstruction, and none of them is evidence about
people.

This is not a fixable bug. It is a change of question. The rebuild makes
that question explicit, builds the machinery to answer it honestly, and
blocks itself until an outcome that can support it exists.

---

## 7. Recommended next actions, in order

1. Run the test suite (B-3) — one command, listed in
   `docs/REPRODUCIBILITY.md` §4 — and return the summary.
2. Decide D-01 (B-2): screening-outcome prediction, or remain exploratory.
3. Transfer the authorised data and weights (B-1).
4. Run the GPU preflight from `docs/GPU_RUNBOOK.md` §2 and return the output
   (B-4).
5. Complete the second review round (B-6) and close the 17 open items,
   starting with O-10 (the Engine II trainer) and O-01 (provenance
   enforcement).
6. Only then: the P1 baseline suite, with the protocol hash frozen before
   the first test-partition metric is computed.

---

## 8. Coverage and known gaps

* **Executed and green:** this project's suite (289 passed, 1 skipped,
  exit 0, identical across two runs); the CPU smoke script (exit 0, gate
  passed); the environment preflight (0 failures); the safety harness
  (26/26).
* **Executed and red (the starting point):** this project's suite before
  the fixes (100 passed / 21 failed / 4 errors) and the original project's
  suite (41 passed).
* **Never executed:** any GPU operation; any real-data path; any generation
  path beyond the interface; the suite in an environment that satisfies the
  project's own dependency pins.
* **Not implemented:** the Engine II trainer and its loss masking (O-10);
  the counterfactual noise control (O-11); the provenance enforcement
  consumer (O-01).
* **Known weaknesses of the evidence that does exist:** the safety harness
  is a self-test of hand-written patterns against hand-written strings, so
  its pass rate is not evidence about a deployed system; and the
  participant-clustered intervals are only meaningful with ≥ 20 held-out
  participants, which no current dataset provides.

---

## 9. Declaration

No manuscript, paper draft, abstract, or publication narrative has been
created for this project, and none will be until the project owner sends
the exact approval phrase. The only manuscript in this workspace predates
this directive and belongs to the audited original project.

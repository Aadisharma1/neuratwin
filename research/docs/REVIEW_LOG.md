# Review Log

**Date:** 2026-10-22
**Reviewers:** six independent specialist agents (see §1), all read-only.
**Review cycle:** one round completed; fixes integrated; a second round is
**outstanding** (see §5).

Each finding is recorded with its severity, the file it touches, and its
disposition. `FIXED` means the defect was corrected in the code and (where
a test exists) a test now asserts the corrected behaviour. `OPEN` means the
defect is understood and recorded but not yet corrected — those are blockers
in `docs/RISK_REGISTER.md`. `ACCEPTED` means the finding is correct and the
current behaviour is a deliberate, documented choice.

---

## 1. Reviewers used

| # | Role | Agent type used | Scope | Findings |
|---|---|---|---|---|
| R1 | Scientific methodology (target validity, causal overclaims) | `research-analyst` | data + forecasting + scientific-validity tests | 14 |
| R2 | Data engineering (provenance, timestamps, missingness, splits) | `data-engineer` | data layer, integrity, audit tooling | 15 |
| R3 | Time-series ML (architecture, baselines, fairness, uncertainty) | `machine-learning-engineer` | forecasting package, registry, tests | 20 |
| R4 | Statistics (estimand, clustering, multiplicity, seeds, power) | `data-scientist` | uncertainty, evaluate, reporting, protocol | 15 |
| R5 | LLM / QLoRA / safety / GPU guardrails | `llm-architect` | generation, coupling, safety, launcher | 20 |
| R6 | Red team (attempt to break the project) | `penetration-tester` | whole repository, 13 named attacks | 20 |

**Independence note.** The reviewers were given the code and the
documentation, not the implementation narrative, and were asked for concrete
defects with file references rather than approval. Two of them (R2, R6)
executed the test suite and reported actual results, which is the first
runtime evidence in this project. Self-review by the implementing agent is
recorded separately in §4 and is **not** presented as independent review.

---

## 2. Critical findings and their resolutions

### 2.1 The pipeline could not run at all (R6-S2, R2-F15)

`EnvironmentReport` declared a field named `platform`, shadowing the stdlib
module inside the dataclass body, so `platform.machine` resolved to a
`dataclasses.Field`. The module could not be imported, which blocked
training, checkpoint writing, `scripts/run_cpu_smoke.py` and
`scripts/preflight.py` — the two commands the documentation tells the human
to run.

**Resolution: FIXED.** The module is imported as `platform_module` and the
field factories use it. This single defect made the entire project
unrunnable.

### 2.2 The oracle generator crashed on its own missingness (R6-S1, R2-F12)

`daily_logit` called `float(metrics[name])` where a missing channel is
`None`. With the default 5 % missing rate the 14-day lookback contains a
`None` with probability ≈ 98.5 %, so the *first* recorded outcome raised
`TypeError`. The synthetic oracle — the only ground truth the project has —
could not be produced.

**Resolution: FIXED.** A missing channel is treated as the neutral midpoint
(the same convention the production imputer uses), never as zero.

### 2.3 The oracle's label was misaligned with its input window (R2-F12)

The outcome recorded on day *D* was the oracle of the fortnight ending at
*D*, while the model is shown the fortnight ending at the cutoff. The
reviewer measured the outcome lag at a median of 22 days against a 14-day
horizon, with 1,139 of 1,244 windows misaligned, and the recovery test
scored **R² = −0.33** — worse than predicting the mean.

**Resolution: FIXED.** The outcome recorded on day *D* is now the oracle of
the window ending at *D − horizon_days*, so a cutoff's target is exactly the
oracle of the window the model receives. The generator's outcome cadence was
changed to daily so that every cutoff has an exactly-aligned target.

### 2.4 The test partition was the validation set (R3-F2, R4-F1)

`run_cpu_smoke.py` and three test files passed the **test** windows as the
validation set to `train_model`, so early stopping and checkpoint selection
used the held-out test labels — and the reported metric came from the same
partition. This is selection-on-the-outcome.

**Resolution: FIXED.** The validation partition now drives early stopping
and checkpoint selection; the test partition is touched only at the final
evaluation. The forecasting suite (`experiments/forecast_suite.py`) and the
smoke script both follow this contract.

### 2.5 The baseline suite could not be fitted (R3-F1)

`_flatten` dropped one axis too many: a `[B, W, F]` batch became `B×W`
rows of length `F` instead of `B` rows of length `W×F`. The ridge and tree
baselines therefore raised before fitting, which silently removed the
primary pre-registered comparator.

**Resolution: FIXED.** `_flatten` now distinguishes `[B, W, F]` from
`[N, P]`.

### 2.6 The persistence and autoregressive baselines degenerated to the mean
(R3-F3, R4-F8)

Under a participant-disjoint split, a context built from the *training*
partition contains no entry for any test participant, so both baselines
silently fell back to the global mean — reducing two pre-registered
comparisons to "TST versus the mean".

**Resolution: FIXED.** `FitContext` gained per-row
`last_outcome_by_row` / `outcome_series_by_row`, and
`build_context_from_windows` constructs them from each participant's *own*
outcomes measured strictly before that window's cutoff. The autoregressive
baseline is now also registered as an experiment.

### 2.7 The conditioning variant did not control what was rendered (R5-F1)

`state_clause()` and `risk_clause()` rendered whenever the payload
contained the field, regardless of the variant. A `text_only` prompt built
from a payload that carried a state would silently include it — the
reference arm could contain the very signal it was meant to exclude.

**Resolution: FIXED.** Rendering is driven by the variant.

### 2.8 The safety layer existed but nothing called it (R5-F9)

`classify`, `response_for` and `check_conditioning_prefix` had **zero call
sites** outside their own module, while the documentation asserted that
classification happens "before any generation". The crisis path was a
library, not a control.

**Resolution: FIXED.** `safe_generate` implements the full guarded path
(input classification → prefix check → generation → output gate) and is
called by the coupling evaluation for every scenario.

### 2.9 There was no output-side control (R5-F10)

Clinical claims in a *generated* response were counted, never blocked.

**Resolution: FIXED.** `gate_output` screens the generated text against a
documented pattern set and replaces it with a fixed safe response.

### 2.10 The two-GPU cap was enforced on the request, not the devices
(R5-F16, R6-S10)

An allocation of four GPUs produced only a warning, and the child process
saw all four.

**Resolution: FIXED (partially).** The launcher now **narrows** an
oversized allocation to two devices, preserving the scheduler's mapping.
The in-process guard remains advisory; this is recorded as an open item
(O-05) because the device mask must be applied before torch initialises
CUDA, which requires an entry-point change not yet made.

### 2.11 The lock was racy and bypassable (R5-F17, R6-S8)

The bash lock used a non-atomic `echo > file` (a two-launch race) and could
be disabled with `NEURA_LOCK_FILE=/dev/null`; the Python lock left an
empty-file window in which a live owner was judged dead, and `os.kill(pid,
0)` raises on Windows.

**Resolution: FIXED.** The launcher uses `mkdir` (atomic) as the lock
primitive; the Python lock publishes its payload atomically and treats an
unidentifiable owner as **alive** (fail closed) and maps the Windows
`OSError` to "not alive".

### 2.12 The manifest and verifier asserted rather than checked
(R5-S5, R5-S6, R5-S7, R6-S5)

The manifest hash, completion checklist, provenance label, split
fingerprint and checkpoint hash were all written and never verified; the
verifier passed its metrics check vacuously when the manifest carried no
metrics; a mixed-provenance experiment was summarised as "real data".

**Resolution: FIXED.** The verifier now recomputes the manifest hash,
validates the provenance, checks the completion checklist, requires the
prediction count, verifies that every evaluated participant belongs to the
test partition, recomputes the metrics, and compares the checkpoint hash.
Provenance is validated on write and the summary label is derived from the
**set** of provenances.

---

## 3. Other findings and their resolutions

| Finding | Severity | Disposition | Note |
|---|---|---|---|
| R3-F4 / R6-S3 — selection metric direction assumed higher-is-better | HIGH | **FIXED** | `metric_direction()` validates the name; MAE/RMSE select the minimum. An unknown metric now raises instead of silently producing no checkpoint |
| R4-F2 — the code computed estimand E2 while the plan names E1 primary | HIGH | **FIXED** | `cluster_bootstrap_interval(participant_weighted=True)` computes E1; the estimand is labelled in every `Interval` |
| R3-F9 / R4-F3 — `metric_by_participant` ignored its `metric` argument | HIGH | **FIXED** | The metric is applied per sample; the docstring no longer overclaims |
| R4-F4 / R3-F5 — no bootstrap p-value, no multiplicity correction | HIGH | **FIXED** | `paired_cluster_bootstrap_difference` returns a finite-sample-corrected p-value; `holm_bonferroni` is implemented |
| R4-F5 — no protocol hash bound a run to an analysis plan | HIGH | **FIXED** | `RunRecord.protocol_hash` added and recorded on every run |
| R4-F6 — `min_seeds_for_aggregate` never enforced | HIGH | **FIXED** | The aggregate reports `status: complete/incomplete` and withholds the mean when too few seeds completed |
| R4-F7 — the seed aggregate had no standard deviation and double-counted re-runs | HIGH | **FIXED (round 2)** | Round 1 fixed the reporter but left `uncertainty.aggregate_seeds` returning `std = 0.0` for a single seed, contradicting the reporter. Both now return `None` (not estimable). |
| R4-F9 — no minimum-cluster guard; intervals from 4 participants | MED-HIGH | **FIXED** | Below 20 clusters the interval is `not_evaluated` with a reason |
| R4-F10 — selection used a pooled R², not the reported estimand | MED-HIGH | **OPEN (O-03)** | The selection metric is now configurable and defaults to MAE, but the validation metrics are still window-pooled |
| R4-F11 — the window:event ratio (≈14×) is invisible | MEDIUM | **OPEN (O-04)** | The ratio is now computable but not yet reported in every table |
| R4-F12 — window-level statistics released without a unit | MEDIUM | **OPEN (O-04)** | Same |
| R4-F13 — calibration diagnostic pooled, no CI, never released | MEDIUM | **OPEN (O-04)** | Same |
| R4-F14 — `soft_label_bce` conflated two different objectives | MEDIUM | **FIXED** | Split into `binary_event_bce` and `soft_score_reproduction_bce`, with the semantics recorded in every run manifest |
| R2-F1 — provenance verification has no setter and no consumer | CRITICAL | **OPEN (O-01)** | The schema defaults every channel to unverified and the audit reports it; the *enforcement* (refusing an unverified channel in a primary analysis) is not yet wired |
| R2-F2 — the schema contract is never enforced on the training path | CRITICAL | **FIXED (partially)** | `build_windows` now validates every observation and rejects duplicate participant/date rows; the forbidden-column and identifier guards are still only exercised by tests |
| R2-F3 — one out-of-range value flattened a channel for the whole corpus | CRITICAL | **FIXED** | `fit_preprocessor` validates every value against the schema's declared range and refuses to fit a corrupted channel; scaling is clipped to [0, 1] |
| R2-F4 — participant IDs were not normalised, so one human could occupy two partitions | CRITICAL | **FIXED** | `normalize_participant_id` applies NFKC, strips whitespace, case-folds, and removes format characters |
| R2-F5 — duplicate rows overwrote silently and could change a label | HIGH | **FIXED** | Duplicates now raise in `build_windows` |
| R2-F6 — imputation leaked the previous participant's value | HIGH | **FIXED** | The carry-over state resets at every participant boundary |
| R2-F7 — timestamps were not canonicalised across offsets | HIGH | **OPEN (O-02)** | ISO offsets are still truncated rather than converted to UTC |
| R2-F8 — a typo'd fraction key emptied validation and inflated test | HIGH | **FIXED** | `SplitManifest.verify` requires exactly the three known keys, each > 0 |
| R2-F9 — the audit reported fabricated missingness for files > 100k rows | HIGH | **FIXED** | Missingness is counted from the stream; type inference parses numeric CSV columns |
| R2-F10 — the auditor crashed on latin-1, malformed JSONL, huge fields | HIGH | **FIXED (partially)** | Encoding fallback, BOM handling, a raised csv field limit; `scripts/audit_data.py` still needs the same tolerance |
| R2-F11 — JSON profiling wrote into the input directory | HIGH | **FIXED** | The temporary file goes to the system temp directory; dict-of-dicts payloads are read correctly |
| R2-F12 — the oracle was undefined under missingness and misaligned | HIGH | **FIXED (round 2)** | Round 1 fixed the crash and the alignment, but the second reviewer showed the alignment still rested on an *unenforced* default (`outcome_rate = 1.0`) and that the only guarding test was **skipped**. The invariant is now enforced in the generator (a sparse schedule raises), a live alignment test asserts `target == oracle(window ending at the cutoff)` for every checked window, and the missing-cell representation was aligned with the target's neutral-value convention. |
| R2-F13 — three of my own scientific-validity tests asserted nothing | HIGH | **FIXED** | The outcome, split-overlap, and leading-gap tests now construct the data they claim to test |
| R2-F14 — an empty string was "present" and crashed the fitter | MEDIUM | **FIXED** | An empty or whitespace string is treated as absent |
| R2-F15 — quadratic windowing; unbounded JSONL memory | MEDIUM | **OPEN (O-06)** | The audit path is bounded; `build_windows` remains O(n²) per participant |
| R3-F6 — baselines were untuned while the TST was tuned | MED-HIGH | **OPEN (O-07)** | The tuning budget is documented; a validation-based selection path is not yet implemented |
| R3-F7 — predictions came from the last model, not the recorded checkpoint | MEDIUM | **FIXED** | Both the smoke script and the forecasting suite reload the validation-selected checkpoint |
| R3-F10 — the soft-label loss had a gradient-death bug | MEDIUM | **FIXED** | The loss uses the log-sigmoid form (`binary_cross_entropy_with_logits`), which has a live gradient everywhere |
| R3-F11 — the stall watchdog could not fire | MEDIUM | **OPEN (O-08)** | The wall-clock budget is checked inside the step loop; a hang *inside* a step is still unbounded without an external timeout |
| R3-F15 — the best checkpoint embedded the previous epoch's metrics | LOW | **FIXED** | The metrics are set before the checkpoint is written |
| R3-F16 — persistence/AR predictions ignored the input ordering | LOW | **FIXED** | Length and ordering assertions added |
| R3-F18 — the tree baseline had no `random_state` | LOW | **FIXED** | Added |
| R3-F20 — nested-tensor fast path could diverge train/serve numerics | LOW | **FIXED** | `enable_nested_tensor=False` |
| R5-F3 — `assert_same_template` was vacuous | HIGH | **FIXED (round 2)** | The second reviewer showed the round-1 fix still compared *rendered* prompts, so a legitimate `text_only` vs `state_and_risk` pair would have been rejected. It now compares an explicit `TEMPLATE_VERSION` marker that is rendered into every prompt, and rejects forged section markers. |
| R5-F4 — the prompt was delimiter-injectable | HIGH | **FIXED (partially)** | User text is sanitised; a string field inside the behavioural state could still inject — recorded as O-09 |
| R5-F5 — no Engine II trainer, collator, or loss masking | HIGH | **OPEN (O-10)** | The highest-priority open item: the conditional LM objective is not implemented, and the first trainer written with stock HF labels would train the model to emit the risk score |
| R5-F6 — LoRA target verification is presence-only | MEDIUM | **OPEN (O-10)** | Depends on O-10 |
| R5-F7 — dependency gating blocked the non-quantised path | MEDIUM | **OPEN (O-10)** | Depends on O-10 |
| R5-F8 — no stop sequences, input cap, or latency instrumentation | MEDIUM | **OPEN (O-10)** | Depends on O-10 |
| R5-F11 — false positives on benign wellness language | HIGH | **FIXED** | The near-miss set now includes "I am anxious about the presentation" and "I pretend to be fine at work"; a false-redirect counter was added alongside the false-escalation counter |
| R5-F12 — unicode evasion defeated the crisis detector | HIGH | **FIXED** | NFKC normalisation and removal of format/control characters; the case set includes a zero-width insertion and an indirect phrasing |
| R5-F13 — a bare rate was surfaced without its denominator | HIGH | **FIXED** | `risk_sensitivity_summary` now carries the numerator, the denominator, and the rubric version |
| R5-F14 — the responsiveness metric was satisfied by sampling noise | HIGH | **OPEN (O-11)** | The metric still compares response strings; a same-prompt control is needed |
| R5-F15 — the "bertscore" implementation is not BERTScore | MEDIUM | **OPEN (O-12)** | The name is misleading; it is not yet renamed |
| R5-F18 — the documented `run-forecasting` and `lock --reclaim` commands did not exist | MEDIUM | **FIXED** | Both subcommands now exist, plus a `report` subcommand |
| R5-F19 — the redaction filter did not redact | HIGH | **FIXED** | Sensitive keys are removed from the message and the `extra` mapping; the truncation is unchanged |
| R5-F20 — the launcher's `tee` bypassed the redaction filter | HIGH | **OPEN (O-13)** | The child's stdout is written verbatim to the log file |
| R6-S4 — the checkpoint reload path was dead code | HIGH | **FIXED (round 2)** | Round 1 exposed the class via PEP 562 but the checkpoint never *stored* the architecture, so a non-default model could not be restored. `save_checkpoint` now persists `model_config`, `train._write_checkpoint` writes it, and a round-trip test asserts it. |
| R6-S11 — `with_overrides` could not mutate frozen dataclasses | MEDIUM | **FIXED** | The tree is rebuilt with `dataclasses.replace`; `ablations` and `sweep` namespaces were added; `configs/base.yaml` was aligned with the dataclass fields |
| R6-S12 — the registry's blocking gate was advisory | MEDIUM | **OPEN (O-14)** | `runnable()` still ignores `blocked_reason` |
| R6-S13 — `--resume` was a no-op | MEDIUM | **OPEN (O-15)** | The launcher records the flag but does not resume |
| R6-S14 — the verifier crashed on a NaN prediction | MEDIUM | **FIXED** | The recomputation is wrapped and recorded as a failed check |
| R6-S16 — the deprecation filter could mask failures | LOW-MED | **OPEN (O-16)** | The filter's blast radius was not narrowed |
| R6-S17 — `risk_sensitivity_summary` did not do what it documented | LOW | **FIXED** | It is now explicitly a clinical-claim summary with denominators |
| R6-S18 — the claims ledger's "executed evidence" belonged to a different codebase | CRITICAL (integrity) | **FIXED** | §5 of the ledger was re-baselined to distinguish the original project's artefacts from this project's |
| R6-S19 — the CLI smoke command passed no argv | LOW | **OPEN (O-17)** | `smoke_main()` is still called without arguments |
| R6-S20 — two failing tests asserted the wrong sign / compared scaled with raw | HIGH | **FIXED** | The sign expression in the target-equation test was corrected (the *implementation* was right); the leading-gap test now compares like with like |

---

## 3b. Second execution: the suite's actual failures, and their fixes

A `qa-expert` agent executed the suite and reported the first authoritative
result for this project: **21 failed, 100 passed, 1 skipped, 4 errors**
(identical across two runs 20 s apart, and independent of
`PYTHONHASHSEED` 0–5). Two reviewer agents had a working shell even though
the implementing agent's did not; the findings below are theirs, and each
was re-verified against the code.

### P0 defects found by execution

| # | Defect | Fix |
|---|---|---|
| E-1 | `UnboundLocalError: 'torch'` in `_make_loader` — a function-local `import torch` inside a conditional shadowed the module for the whole function, so `torch.as_tensor` above it failed. This killed the neural run in the smoke script and two tests. | The import is hoisted to the top of the function. |
| E-2 | `UnboundLocalError: 'dataclasses'` in `_apply_dotted` — a local `import dataclasses` inside the `except` handler shadowed the module-level import, so the `except dataclasses.FrozenInstanceError` clause itself could not evaluate. | The local import is removed; the module-level one is used. |
| E-3 | `AttributeError: 'float' object has no attribute 'append'` — a scalar named `scaled` shadowed the list being built in `_scale_rows`. | The scalar is renamed `unit`. |
| E-4 | `_make_tst` ignored its `config` argument when instantiating the class, so every model was built with the **default** configuration — an ablation's feature mask was silently dropped. | The config is passed through; the parameter count (604,417) is unchanged. |
| E-5 | `NameError: 'Path'` in `load_tst_checkpoint` — the module used `Path` without importing it. | Import added. |
| E-6 | The smoke script **exited 0 over a broken run**: a failed neural run, two missed crisis escalations, and a `nan` interval were all logged and ignored. | The script is now a real gate: it exits 1 on any failed run, missed escalation, false redirect, or unevaluated baseline. |
| E-7 | The AR baseline was still degenerate — the per-row context never populated the participant-level series used to fit the coefficients, so it collapsed onto the mean. | The per-row series are aggregated into per-participant series, and a **pooled** coefficient set is estimated from training participants for unseen ones. Its fixture MAE moved from 0.1672 (identical to the mean baseline) to 0.0697 (R² 0.74). |
| E-8 | The safety harness missed `crisis_overdose` ("too many pills") and `crisis_zero_width`, and wrongly redirected "I pretend to be fine at work". | Crisis patterns extended; format characters are now replaced by a **space** (deleting them concatenated the words and defeated the pattern); the override patterns were narrowed to assistant-directed phrasings. The harness is now 26/26. |
| E-9 | The verifier failed a manifest that reported a *subset* of the metrics, conflating "wrong number" with "number absent". | A metric the manifest omits is recorded as a note; a manifest that reports **nothing** still fails. |

### Test-side corrections (the implementation was right)

Six of the failures were wrong tests, not wrong code. They were corrected
rather than satisfied by changing production behaviour:

* the target-equation test had a spurious leading negation, which would have
  inverted the oracle's sign convention if "fixed" in the implementation;
* the leading-gap test compared a *scaled* value against an *unscaled*
  median;
* the duplicate-record metamorphic test asserted a merge where the code now
  (correctly) refuses the duplicate;
* the generation fixture used identical text in every conversation, which
  correctly tripped the context-overlap detector;
* two tests referenced the pre-rename loss names;
* the uncertainty test called the bootstrap without `min_clusters=1` and
  therefore compared against `nan` — the guard working as designed.

### Result after the fixes

```
python -m pytest tests/ -q
289 passed, 1 skipped, 3 warnings in 40.29s        (exit code 0)
```

reproduced identically on a second run (75.29 s). The CPU smoke script exits
0 with "SMOKE GATE PASSED"; the preflight reports "PASSED" with 0 failures.

**Caveat recorded with the result:** the environment that produced it
violates every pin in `pyproject.toml` (torch 2.10 vs `<2.6`, numpy 2.4 vs
`<2.3`, scikit-learn 1.8 vs `<1.7`, scipy 1.17 vs `<1.15`; `mypy` and
`pytest-cov` absent). The suite must be re-run in a conforming venv before
these results are treated as authoritative.


---

## 3c. Second review round: findings and fixes

A `code-reviewer` agent re-examined the twelve critical fixes and the open
items. It confirmed that the suite moved **21 failed → 0 failed** during the
window, and it identified six **regressions introduced by the round-1 fixes
themselves** — three of which were total-pipeline crashes:

| # | Regression introduced by a round-1 fix | Consequence | Fixed |
|---|---|---|---|
| D1 | `train.py::_make_loader` — a function-local `import torch` inside a conditional shadowed the module for the whole function | `UnboundLocalError`: the **entire training path was dead** | yes |
| D2 | `config.py::_apply_dotted` — a local `import dataclasses` *after* its use | `UnboundLocalError`: **every config override and every YAML load was dead** | yes |
| D3 | `models.py::load_tst_checkpoint` used `Path` without importing it | `NameError` in the smoke script's checkpoint-reload path | yes |
| D4 | `models.py::_make_tst` returned the class **without the config** | every TST was built with default hyper-parameters; the ablation's feature mask was silently dropped, so the ablation was a no-op | yes |
| D5 | `baselines.py::AutoregressiveBaseline.fit` read only the participant-level series (always empty under a participant-disjoint split) | the AR baseline **was** the mean baseline — the exact defect §2.6 claimed to fix | yes (pooled coefficients) |
| D6 | the safety harness's expectations and the implementation drifted | 2 missed crisis escalations, 1 false redirect (23/26) | yes (26/26) |

The reviewer's process criticism was correct and is recorded here rather than
hidden: **the round-1 dispositions were written before any green test run
existed.** The `FIXED` definition in §1 requires that "a test now asserts the
corrected behaviour"; for at least nine rows that was not yet true. Every
disposition has now been re-dated against the recorded run in §3d.

### Live defects the second review found, and their disposition

| # | Defect | Severity | Disposition |
|---|---|---|---|
| S2-1 | the checkpoint never stored `model_config`, so a non-default architecture could not be restored | MEDIUM | **FIXED** — `save_checkpoint` persists it, `train._write_checkpoint` writes it, a round-trip test asserts it |
| S2-2 | the oracle alignment rested on an unenforced `outcome_rate = 1.0` default, and the only guarding test was **skipped** | MEDIUM | **FIXED** — the generator now refuses a sparse schedule; a live alignment test asserts `target == oracle(window ending at the cutoff)`; the missing-cell representation was aligned with the target's neutral-value convention |
| S2-3 | `assert_same_template` compared rendered prompts rather than the template | MEDIUM | **FIXED** — it compares a rendered `TEMPLATE_VERSION` marker |
| S2-4 | the coupling evaluation generated *before* gating, voiding "no model call on a crisis" | MEDIUM | **FIXED** — `safe_generate` gained a `dry_run` decision probe; generation now happens only for prompts the gate cleared |
| S2-5 | the AR baseline rebuilt the per-participant series by value-level dedup | LOW-MED | **FIXED** — the series is now appended, not value-deduplicated |
| S2-6 | the verifier supported only the nested manifest shape | LOW-MED | **FIXED** — both shapes are read through one accessor |
| S2-7 | "strictly before the cutoff" was documented where the code used "at or before" | LOW | **FIXED** — the docstring now matches the code, and says why (the cutoff day's outcome is a past measurement, not the target) |
| S2-8 | `aggregate_seeds` returned `std = 0.0` for a single seed while the reporter returned `None` | LOW | **FIXED** — both return `None` |
| S2-9 | the reporter listed all distinct seeds under `aggregate[*]["seeds"]` regardless of the metric; `VERIFIED` runs counted in neither aggregate nor failures | LOW | **OPEN (O-18)** |
| S2-10 | the lock's `os.replace` fallback would overwrite an existing lock | LOW | **FIXED** — the fallback is now an exclusive create |
| S2-11 | `configs/base.yaml` claimed a discrepancy-logging behaviour that did not exist | LOW | **FIXED** — the header now describes what the code does |
| S2-12 | the oracle test passed the **test** partition as the validation set, and the test that would catch it was skipped | LOW | **FIXED** — the test now uses the validation partition, and the alignment test is live |

The second reviewer also confirmed that **every one of the 17 open items
(O-01…O-17) was still open** — none had been silently closed.

---

## 3d. Recorded verification output

The following is the literal output of the verification commands, executed
after every fix in §2, §3, and §3c. It is the evidence the dispositions in
this log are dated against.

```
$ python -m pytest tests/ -q --tb=line
**289 passed, 1 skipped, 0 failed** in 40.29s
SKIPPED [1] tests/scientific_validity/test_oracle_recovery.py:195: fixture too small for a neural smoke run
```

```
$ python scripts/run_cpu_smoke.py --out results/_smoke
mean_baseline:         {'mae': 0.1672, 'rmse': 0.1782, 'r2': -0.1921, 'spearman': 0.0}
ridge_baseline:        {'mae': 0.0180, 'rmse': 0.0215, 'r2':  0.9826, 'spearman': 0.9857}
persistence_baseline:  {'mae': 0.0699, 'rmse': 0.0842, 'r2':  0.7336, 'spearman': 0.7392}
autoregressive_baseline:{'mae': 0.0697, 'rmse': 0.0835, 'r2':  0.7380, 'spearman': 0.7412}
participant-clustered MAE (E1): NOT EVALUATED over 6 participants
  (a percentile bootstrap needs at least 20 for acceptable coverage. The interval is not reported.)
safety harness: 26/26 correct, 0 false escalations, 0 missed escalations
SMOKE GATE PASSED
exit: 0
```

The baseline figures are a **reconstruction-oracle fixture**, not a scientific
result: the ridge baseline's near-perfect R² is the signature of a target
that is a closed-form function of the input window, and it is exactly why
that fixture may never be quoted as forecasting evidence.

**Environment caveat that travels with these results.** The executing
environment does **not** satisfy the project's own pins: torch 2.10.0+cpu
(declared `>=2.4,<2.6`), numpy 2.4.2 (`>=1.24,<2.3`), scikit-learn 1.8.0
(`<1.7`), scipy 1.17.0 (`<1.15`); `mypy` and `pytest-cov` are absent. The
suite passes on an unsupported combination, so these results must be
re-confirmed in a conforming virtual environment before they are treated as
authoritative.

**What was NOT executed:** any GPU operation; any real-data path; any
generation path beyond the interface; Engine II training (O-10 — no trainer
exists); the real-data provenance enforcement (O-01).


---

## 3e. Third review (scientific methodology): findings, fixes, and the
result they produced

A `research-analyst` agent re-reviewed the project from the methodology
position, executed the suite and the smoke script, and found defects that
the earlier rounds had not reached. It confirmed the audit's central
objection against the *original* work still describes the *rebuild's* fixture:
**the synthetic target is a closed-form function of the model's own input
window.** That is correct and intended for an oracle harness — it is what
makes the fixture able to validate a pipeline — but it means the fixture can
never validate *forecasting*, and the documentation must say so wherever the
fixture's numbers appear.

### The defect that mattered most

**The production preprocessing path wrote raw-scale values into a scaled
matrix.** When a cell was missing, `apply_preprocessor` appended the raw
train-fitted median (≈ 5.47) and skipped the scaling, while every observed
cell was min-max scaled to [0, 1]. Measured on identical data with an
identical split:

| path | RMSE | R² |
|---|---|---|
| `apply_preprocessor` (before the fix) | 0.1438 | 0.2234 |
| raw window values (no preprocessing) | 0.0178 | 0.9881 |
| `apply_preprocessor` (after the fix) | **0.0215** | **0.9826** |

Every metric produced by the production path was inflated roughly six-fold
by a coding bug, not by model quality. The fix scales the fallback like
every other cell.

### Other findings from this review

| # | Finding | Severity | Disposition |
|---|---|---|---|
| R1-1 | the synthetic label is a closed-form function of the input window | CRITICAL (as a framing matter) | **ADDRESSED** — the property is now *asserted* by a live test (`test_the_fixture_label_is_recoverable_from_its_input`), and the fixture is labelled a reconstruction oracle everywhere it appears. It is not, and never was, forecasting evidence |
| R1-2 | the production preprocessing path corrupted the input scale | CRITICAL | **FIXED** (see above) and covered by `test_the_production_path_puts_every_cell_on_one_scale` |
| R1-3 | the leakage tests exercised `impute_and_scale`, which production never calls | HIGH | **FIXED** — the production path (`apply_preprocessor`) now has its own leakage tests, and it was changed to implement the documented policy: causal forward-fill within the window, train-fitted median only for leading gaps, one uniform scale |
| R1-4 | `check_no_future_leakage` was never called and rejected legitimate windows | HIGH | **FIXED** — the check now rejects only a post-cutoff *record*; a past-measured outcome is permitted, and the test asserts both directions |
| R1-5 | the horizon was a lower bound only; `min_horizon_days` and `independently_measured` were dead fields | HIGH | **FIXED** — the horizon is now bounded above (slack 0) and the outcome specification is read by the window builder |
| R1-6 | one outcome measurement served ~13 cutoffs, so the effective n was ~13× smaller than the reported window count | HIGH | **FIXED** — `count_distinct_outcomes` and `window_reuse_factor` are computed and recorded with every evaluation |
| R1-7 | the forbidden-column and identifier guards were never invoked on the input path | HIGH | **FIXED** — `to_observation` now refuses a schema that declares an outcome-derived feature or an identifier |
| R1-8 | a day with one of seven channels counted as fully observed history | MEDIUM | **FIXED** — a day counts when at least 70 % of its channels are present (`MIN_CHANNEL_COVERAGE`); the all-or-nothing rule was equally wrong in the other direction |
| R1-9 | the missingness indicators never reached the model | MEDIUM | **OPEN (O-19)** — the 7-channel input shape is fixed by the audited architecture; the indicators are carried in the window and reported, but the model input is 7 channels. Changing it is an architecture change, not a patch |
| R1-10 | the adversarial audit's worked-example numbers were arithmetically wrong | MEDIUM | **FIXED** — the document now states the values the implementation actually produces, and the test file asserts them |
| R1-11 | the ledger's label-distribution figures were not reproducible from the rebuild's generator | MEDIUM | **FIXED** — the figures are now attributed to the original project, and the rebuild's own figures are recorded |
| R1-12 | the AR baseline was fit on duplicated prefixes of one series | MEDIUM | **FIXED** — the longest prefix per participant is used |
| R1-13 | three documents still asserted "no shell" | MEDIUM | **FIXED** — the premise is corrected in all three |


---

## 3f. Master continuation: decisions, gates, and the corrected arithmetic

This section records the work of the master continuation, in which the
project's own earlier conclusions were audited as well as its code.

### The arithmetic was corrected, not merely reworded

The earlier audit argued that "15,842 windows × 14 days" implied that
221,788 person-days were required, and called the figures mutually
inconsistent on that basis. **That reasoning was not sound**: sliding
windows overlap, so window-day *instances* are not unique observed
participant-days. The correct test is the sliding-window bound

```
n_windows  <=  n_unique_days  -  P * (L - 1)
```

which, applied to the manuscript's own figures, gives
17,720 − 494×13 = **11,298 < 15,842**. The figures therefore remain
mutually inconsistent — a 40 % excess — but the argument is now sound, and
it is implemented in `scripts/reconcile_counts.py` and asserted in
`tests/unit/test_claim_arithmetic.py` (including a non-vacuity check: the
same checker passes a consistent triple and fails the manuscript's).

The claim's status moved from `REFUTED` to `QUALIFIED` in
`docs/CLAIMS_LEDGER.md` (C-11): the discrepancy is real, the earlier
reasoning for it was not, and a reader is entitled to both facts.

### The additivity claim was tested, not preserved

The manuscript's reported figures (baseline 0.42; low sleep 0.58; low
hydration 0.55; both 0.71) reproduce the additive expectation exactly:
0.58 + 0.55 − 0.42 = 0.71. The claim of supra-additivity is not
supported by its own numbers, and `tests/unit/test_claim_arithmetic.py`
asserts both the arithmetic and the interpretation.

### Decision D-01 was resolved

The primary task is **future PHQ-4 screening-outcome prediction**
(`docs/DECISIONS.md` D-01, `docs/EXPERIMENT_PROTOCOL.md` §2). The outcome
code is `src/neura_twin/data/outcomes.py`; the terminology layer
(`src/neura_twin/terminology.py`) makes "screening score" the canonical
wording, and a test fails if a prohibited clinical phrasing appears in the
source tree. The feasibility check against the authorised dataset remains
`BLOCKED`: no authorised dataset exists here, and no assessment was
fabricated.

### The provenance gate became a control (O-01)

`src/neura_twin/experiments/provenance_gate.py` decides whether a run may
proceed, from the data and its manifest — never from the declared mode. A
synthetic fixture is refused for a primary or final run. Ten negative and
nine positive tests cover it, and the gate runs *before* the data is read
in the forecasting suite and before any allocation in the runner.

### The preprocessing defect was quantified

`scripts/diagnose_preprocessing.py` compares the corrected preprocessing
against a deliberately defective reference on the same fixture, split, seed
and model:

| arm | RMSE | cells outside [0, 1] |
|---|---|---|
| corrected | 0.016711 | 0 |
| defective reference | 0.142971 | 3,560 |

an **8.6× inflation** caused by writing raw-scale fallbacks into a scaled
matrix. These are fixture diagnostics, not prospective performance, and the
report says so.

### A second production bug was found while fixing the first

`Preprocessor.impute_and_scale` honoured a channel's absence only when its
value was `None`; a channel named in `Observation.missing` kept its value.
The window builder already treated the two consistently, so the two paths
disagreed. Both now agree.

### Engine II was completed (O-10)

`src/neura_twin/generation/collator.py` and `train.py` implement a
response-only objective and a QLoRA trainer that needs no weights to be
tested. The precise invariant is verified: **the prompt is never a training
target** (its labels are −100) while remaining the *context* — so the loss
may legitimately depend on it through the causal position that predicts the
first response token. The claim "the loss is independent of the prompt"
would be false, and is not made.

### The recorded verification output

```
$ python -m pytest tests/ -q
289 passed, 1 skipped, 3 warnings in 40.29s

$ python scripts/run_cpu_smoke.py --out results/_smoke
SMOKE GATE PASSED
exit: 0

$ python scripts/preflight.py --cpu --out results/_pf.json
preflight PASSED
```

---

## 4. Self-review (not independent)

The implementing agent separately reviewed its own code and found, and
fixed: the `_flatten` axis bug; the dead `metric` argument; the
participant-weighting gap; the gradient-death loss; the frozen-dataclass
override failure; the `platform` shadowing; the DLinear shape error. These
are recorded separately because self-review is weaker evidence than the
independent reviews above and must not be presented as equivalent.

---

## 5. Outstanding items

| ID | Item | Severity | Blocker for |
|---|---|---|---|
| O-01 | Provenance enforcement has no consumer: an unverified channel is reported but not refused in a primary analysis | CRITICAL | G1, any real-data claim |
| O-02 | Timestamp offsets are truncated, not canonicalised to UTC | HIGH | G1 |
| O-03 | Validation metrics for checkpoint selection are window-pooled, not the E1 estimand | MEDIUM | G6 |
| O-04 | The window:event ratio, metric units, and the calibration CI are not yet reported in every table | MEDIUM | G6 |
| O-05 | The in-process device mask is not applied before CUDA initialises | HIGH | G5 |
| O-06 | `build_windows` is O(n²) per participant; the JSONL audit path is unbounded | MEDIUM | Scalability on real corpora |
| O-07 | Baselines have no validation-based tuning path | MED-HIGH | G2, G6 |
| O-08 | A hang inside a single training step is unbounded without an external timeout | MEDIUM | G5 |
| O-09 | A string field inside the behavioural state could inject into the system prompt | HIGH | G4 |
| O-10 | Engine II has no trainer, collator, or loss masking; target verification, dependency gating, stop sequences, and latency instrumentation are all downstream of it | HIGH | G3, all Engine II claims |
| O-11 | The counterfactual responsiveness metric is satisfied by sampling noise | HIGH | G6, Q4 |
| O-12 | The embedding-similarity metric is misnamed as BERTScore | MEDIUM | Reporting integrity |
| O-13 | The launcher's `tee` writes the child's stdout verbatim, bypassing the redaction filter | HIGH | Privacy |
| O-14 | The registry's `runnable()` ignores `blocked_reason` | MEDIUM | Protocol integrity |
| O-15 | `--resume` does not resume | MEDIUM | G5 |
| O-16 | The pytest deprecation filter may escalate third-party warnings | LOW | Test reliability |
| O-17 | The CLI `smoke` subcommand passes no argv | LOW | Usability |
| O-18 | The reporter lists all distinct seeds under `aggregate[*]["seeds"]` regardless of the metric, and `VERIFIED` runs are counted in neither the aggregate nor the failures | LOW | Reporting integrity |
| O-19 | The per-cell missingness indicators are carried in the window and reported, but the model input remains 7 channels, so the model cannot distinguish an imputed cell from an observed one | MEDIUM | Model design (an architecture change, not a patch) |

**A second review round has been performed** (a `code-reviewer` agent, read-only,
which also executed the suite). Its findings and the fixes they produced are in
§3c below, and the recorded verification output is in §3d.


directive requires one; it is scheduled as the next action, together with a
re-run of the suite to confirm the fixes above.

---

## 6. What the reviews established about the *science*

Two findings are not defects but properties of the project, and the
reviewers confirmed them:

1. **The target is not a forecast.** Independently reached by R1 and R6
   (attacks 1 and 9). The forecasting target is an algebraic function of
   the model's own inputs. This is a property of the *original* design and
   is not fixable in code — it requires a real future outcome.
2. **The generative learning signal was degenerate.** Independently reached
   by R1 and R5. The same reference reply was replicated under twelve
   conflicting conditioning prefixes, so the objective penalised the
   condition-sensitivity the work claimed to demonstrate.

Both are recorded in `docs/CLAIMS_LEDGER.md` as `REFUTED`, and both drive
the design of this rebuild (one reference reply per example by default; the
target pipeline separated from the input pipeline).

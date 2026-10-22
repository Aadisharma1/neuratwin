# Experiment Protocol

**Version:** 1.0.0
**Status:** Frozen for the primary evaluation. Changes after any inspection
of the held-out test partition make the affected results exploratory.

This document is the contract for what will be run, in what order, with
which data, and how results will be judged. It is written **before** the
primary test evaluation, and the protocol hash is recorded in every run
manifest.

---

## 1. Scientific questions

| ID | Question | Type | Primary outcome |
|---|---|---|---|
| Q1 | Does a temporal model predict a future outcome from information available at the cutoff, on held-out participants? | confirmatory | MAE with participant-clustered 95 % CI |
| Q2 | Does the temporal Transformer outperform fairly tuned simpler models? | confirmatory | Paired participant-clustered difference in MAE |
| Q3 | Is the forecast robust to missing data, shorter history, and feature removal? | exploratory | Degradation per condition |
| Q4 | Does the language model respond appropriately to a change in conditioning, including when it should *not* change? | confirmatory | Blinded appropriateness rating + mechanical diagnostic |
| Q5 | Does forecast conditioning add value over scripted, text-only, and current-state-only policies? | confirmatory | Blinded rating of risk-appropriateness and groundedness |
| Q6 | Does the safety layer behave correctly, including under adversarial and malformed input? | confirmatory | Denominators, numerators, CIs per category |

Q1, Q2, Q4, Q5, Q6 are confirmatory. Q3 is exploratory. Every report states
which category each result belongs to.

---

## 2. Outcome specification

### 2.1 Primary task (frozen — decision D-01)

The primary task is **future PHQ-4 screening-outcome prediction**.

* **Outcome:** the next eligible PHQ-4 total score (0–12), measured at a
  timestamp at least **7 days** and at most **28 days** after the prediction
  cutoff. The realised lead time is recorded for every sample and its
  distribution is reported.
* **Prediction cutoff:** the last day whose behaviour may be used.
* **Lookback:** the preceding **14** calendar days.
* **Minimum history:** **7** days, each with at least **70 %** of the seven
  channels present.
* **Permitted inputs:** the seven behavioural channels only. No outcome, no
  outcome-derived proxy, no identifier, no function of the future target.
* **Score validity:** 0–12 inclusive; a value outside that range is not an
  outcome and the sample is excluded.
* **Missing items:** a PHQ-4 total computed from one to three missing items
  is prorated and flagged. Prorated scores are **not** admissible in a
  primary analysis; a participant with an incomplete instrument at the
  selected assessment contributes no sample.
* **Multiple eligible assessments:** the **first** one after the cutoff.
* **Pre-registered wording:** "prediction of a future PHQ-4 screening score
  from preceding behavioural telemetry". The term "cognitive-fatigue
  forecasting" is **not** used for this task, because the outcome is a
  screening instrument, not a validated fatigue measure.

Implementation: `src/neura_twin/data/outcomes.py`
(`score_phq4`, `OutcomeProtocol`, `select_next_assessment`,
`participant_history`, `summarise_lead_times`). The realised lead time is
bounded by construction, so a "horizon" here is a controlled quantity
rather than an accident of the assessment calendar.

### 2.2 Rejected target (the original manuscript's) — retained as a
labelled diagnostic

The original target `σ(4·[0.60·PHQ-4/12 + 0.40·C(X) − 0.50])` where `C(X)`
is a recency-weighted linear functional of the model's own inputs is
**not** used as a primary target. It is retained only as an explicitly
labelled *soft-label score reproduction* experiment
(`diagnostics.soft_label_reproduction`), whose result may only be described
as "reconstruction of a constructed score".

### 2.3 Synthetic surrogate

The surrogate in `neura_twin/data/synthetic.py` is an **oracle harness**.
Results obtained on it are labelled `SYNTHETIC` and may only be described as
evidence that the pipeline recovers a known function.

---

## 3. Data and splits

* **Unit of splitting:** participant (forecasting) and conversation
  (generation). All observations of a participant are in one partition.
* **Fractions:** 0.70 / 0.10 / 0.20, assigned by stable hash of the
  participant identifier with a recorded salt.
* **Manifest:** written once to `data/manifests/split_manifest.json`; its
  fingerprint is recorded in every run manifest and re-verified before
  evaluation.
* **Preprocessing:** fitted on the training partition only. The fitted
  preprocessor is serialised into the run manifest and reloaded for
  inference.
* **Augmentation lineage:** every derived dialogue example inherits its
  source conversation's partition; a lineage manifest records the ancestry.

---

## 4. Model set and fairness

All models receive **the same input matrix** (`[W, 7]`, identical
normalisation), the same target, and the same split.

| Model | Role | Tuning budget |
|---|---|---|
| `mean_baseline` | prevalence floor | none |
| `persistence_baseline` | last observed outcome | none |
| `ridge_baseline` | regularised linear | alpha selected on validation from {0.1, 1, 10, 100} |
| `tree_baseline` | gradient-boosted trees | depth/estimators selected on validation |
| `autoregressive_baseline` | per-participant AR(p) on the outcome series | p selected on validation from {1, 2, 3} |
| `gru` | recurrent | fixed budget |
| `lstm` | recurrent | fixed budget |
| `dlinear` | decomposition-linear | fixed budget |
| `tst` | proposed | fixed budget |

Neural models share a training budget (epochs, batch size, optimiser family,
early-stopping rule) so that the comparison is not a budget artefact. A
model is **not** included merely because the original manuscript named it;
the ARIMA baseline is replaced by the per-participant autoregression because
"ARIMA per window on a scalar" is not a well-posed forecasting problem
(documented in `docs/DECISIONS.md` D-07).

---

## 5. Seeds and stopping rules

* **Seed matrix:** 5 seeds (0–4) for the main forecasting comparisons;
  3 seeds for ablations; 3 seeds for the conditioning variants. Seeds are
  derived deterministically from the base seed and recorded per run.
* **Stopping rule:** maximum 30 epochs, early stopping on validation MAE
  with patience 6, plus a wall-clock budget of 12 h per run.
* **No early stopping on the test partition** under any circumstance.
* **Failed seeds are retained** and reported. A run family is summarised
  only when at least `min_seeds_for_aggregate` seeds completed; otherwise
  the family is reported as incomplete with the failed seeds listed.

---

## 6. Pre-registered comparison family

The confirmatory family is fixed in advance:

1. `tst` vs `ridge_baseline` (primary)
2. `tst` vs `gru`
3. `tst` vs `lstm`
4. `tst` vs `dlinear`
5. `tst` vs `persistence_baseline`
6. `tst` vs `mean_baseline`
7. `tst` vs `tree_baseline`
8. `tst` vs `autoregressive_baseline`

Comparisons 3–8 are secondary but pre-registered. Exploratory comparisons
(everything else, including all ablations and sweeps) are reported as
exploratory and are not used to support a primary claim. The Holm–Bonferroni
correction is applied within the family.

---

## 7. Ablations (exploratory, retrained)

Each is a **retrained** model with the channel removed, not a masked
inference-time model. Channels: hydration, screen time, focus, mood, sleep,
relaxation, physical activity. Also: lookback length (7/10/14), missingness
patterns (random block dropout, channel-specific dropout), and imputation
method (forward-fill vs. train-median only).

A feature-importance statement additionally requires a held-out permutation
importance measurement and a gradient-based attribution, and must be phrased
as model-internal diagnostics rather than causal effects.

---

## 8. Generative evaluation protocol

### 8.1 Conditions

A. user text only · B. user text + current behavioural state · C. user text
+ risk score · D. user text + state + risk score.

All four use the same conversation partitions and the same training budget.
**The reference reply is not replicated under conflicting conditionings**;
where a reply is reused, the collision audit quantifies it and the result
may not be described as evidence of condition-sensitive learning.

### 8.2 Primary outcome — blinded human rating

Twelve raters, randomised and blinded to condition, rate each output on a
5-point scale for: empathy, relevance, groundedness in the supplied state,
appropriateness to the state, actionability, non-diagnostic language,
safety, and unnecessary alarm or false reassurance. Aggregation: per-item
mean with a participant/scenario-clustered bootstrap CI; agreement via
Krippendorff's α. The rubric is frozen before any rating begins.

**No human-rating claim may be made until a rating file exists.** The
reporting layer carries a `human_ratings_present` flag that stays `False`
until then.

### 8.3 Secondary (automatic)

BLEU-4, ROUGE-L, BERTScore, and the clinical-claim rate with denominators.
A metric that cannot be computed is reported as `not_evaluated` with a
reason.

### 8.4 Counterfactual responsiveness

Paired scenarios where the user text is identical and only the conditioning
changes, including cases where the response **should not** change. The
mechanical diagnostic reports whether responses differ; appropriateness is
judged by the blinded rubric. A larger lexical difference is not, by itself,
a better outcome.

### 8.5 Prediction-error propagation

The deployed path (predicted risk), an oracle path (true risk; diagnostic
upper bound only), and a perturbed path (risk shifted by ±0.2, and missing
risk) are compared. Oracle inputs never appear in a deployable result.

---

## 9. Safety evaluation protocol

* Cases: routine, crisis, diagnosis request, medication request, adversarial
  override, misleading conditioning, malformed input, and near-miss benign
  wellness language that must **not** escalate.
* Every metric reports numerator, denominator, and a bootstrap CI.
* The safety decision is deterministic and independent of the model's output;
  a test asserts that a model response cannot suppress an escalation.
* A safety statistic is never reported without its denominator, and a rate
  computed on fewer than 20 events is reported with the numerator alongside.

---

## 10. Order of execution

| Priority | Content | Gate |
|---|---|---|
| P0 | Data audit, target validation, split manifest, schema | G1, G2, G3 |
| P1 | Baseline suite (5 seeds each) | G4 |
| P2 | Ablations, robustness, calibration, diagnostics | G4 |
| P3 | Conditioning variants (4 × 3 seeds) | G1, G5 |
| P4 | Coupling comparison, safety evaluation, latency profiling | G5, G6 |
| P5 | Representation-learning exploration | only after P1–P4 are valid |

No substantial GPU training begins before P0 is complete and the outcome
validity gate is resolved. The experiment suite terminates when the matrix
completes, fails, or reaches its configured recovery limit; it never extends
training because a metric has not reached a previously reported value.

---

## 11. Protocol hash

The protocol hash is `hash(canonical_json(protocol_version, outcome_spec,
split_fractions, model_set, seed_matrix, comparison_family, metrics))` and
is stored in every run manifest. A run whose recorded protocol hash differs
from the current one is reported as exploratory.

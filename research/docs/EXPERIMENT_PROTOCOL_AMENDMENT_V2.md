# Experiment Protocol — Amendment V2

**Version:** 2.0.0
**Date:** 2026-11-05
**Amends:** `docs/EXPERIMENT_PROTOCOL.md` (v1.0.0, frozen). Nothing in the
v1 document is rewritten. This amendment defines a second estimand and
reclassifies the executed v1 result as a labelled comparison arm.
**Status:** Adopted by the project owner (decision D-22, 2026-11-05).
The change was made **after** the v1 test evaluation was executed and
inspected; that is the point of the amendment and is stated openly. The
v1 result is retained verbatim (Section 9) and is never pooled, averaged,
or otherwise mixed with v2 numbers.

---

## 1. The executed v1 result, and why the estimand changes

The v1 formulation — cross-participant cold-start split, 14-day windows,
next-day raw stress EMA target — was executed on the real StudentLife
corpus (the public mirror). Execution facts:

| Element | Value |
|---|---|
| Corpus | StudentLife, public mirror |
| Participants | 29 |
| Observations | 1447 |
| Windows | 784 |
| Provenance gate | 0 errors |
| Provenance label | `real` |
| Seeds | 5 (0–4) |
| Estimand | cross-participant cold-start, next-day raw stress EMA |

Result across the 5 seeds: **R² ≈ −0.05, Spearman ≈ 0.** Every model in
the suite, including the persistence and mean baselines, sits within
noise of every other. There is no signal.

Two things must be distinguished. The *pipeline* executed correctly: the
provenance gate passed with zero errors, the corpus is labelled `real`,
and the numbers were recomputed independently. What failed is the
*estimand's premise* — that a model trained on a population predicts an
unseen participant's next-day raw stress from 14 behavioural days in this
corpus. A null result against that premise is a finding about the
premise, not about the implementation.

Two responses are available: abandon the estimand, or reframe it. The
owner has chosen the reframe (D-22). The reframed estimand is stated in
full below, before any v2 test evaluation has been inspected.

---

## 2. The amended estimand: a personalized Digital Twin

The primary estimand is a **personalized Digital Twin**: a model
calibrated to one participant over that participant's own history, whose
claim is that it tracks the participant's constructed burnout index over
time better than the participant's own persistence and mean do.

The claim changes shape. It is no longer "predicts an unseen person's
next-day stress" (v1, null). It is "after observing the first 70 % of a
participant's timeline, tracks the rest of that participant's index
better than naive anchors." Generalisation is demanded across *time
within* a participant, not across participants.

**Scope wording.** `burnout_index` and `burnout_risk` are constructed
research indices computed from the corpus's own stress and sleep fields.
They are not validated clinical instruments, and the project's
terminology discipline (decision D-01,
`src/neura_twin/terminology.py::SCOPE_STATEMENT`) applies unchanged: no
diagnosis, no clinical risk estimation, no prevention claim. "Digital
Twin" describes the personalised, longitudinally calibrated estimand; it
is not a claim of physiological fidelity.

---

## 3. Data and split (a): per-participant chronological calibration

* **Unit of splitting:** the participant's own timeline, by calendar day.
* **Fractions:** 0.70 / 0.15 / 0.15 — calibration (train) / validation /
  test, assigned **chronologically within each participant**
  (`temporal_calibration_split`). A window's partition is determined by
  where its cutoff falls in its owner's timeline; it is never random and
  never hash-assigned across participants.
* **Consequence.** Every window's test partition is the participant's
  most recent days. Tuning and model selection use the validation
  partition only; the test partition is consulted once per model family,
  as in v1 §5.
* The v1 cross-participant split is **not** used for the personalized
  estimand. The two splits define two estimands and are reported side by
  side (Section 9), never merged.

---

## 4. Inputs (b), (c)

**(b) Autoregressive target features.** The lagged target values
`y_{t-1}, y_{t-2}, y_{t-3}` (where `t` is the cutoff day, so `y_{t-1}` is
the index on the cutoff day) and the rolling 3-day channel means and
standard deviations over the lookback are inputs to every model. A lag
whose day has no index carries the most recent available lag forward; no
future value enters.

**(c) Windows.** Lookback **W = 7** days, stride **1**. Within a window:

* channel rows are **forward-filled causally** (a leading gap stays
  missing, per decision D-03; no back-fill, no interpolation);
* each channel carries a **missingness mask** computed over the raw
  pre-fill values, so the model can distinguish an observed low value
  from a filled one.

Feature layout (channel-major blocks):

| Block | Content |
|---|---|
| `channel` | the behavioural channels, forward-filled |
| `mask` | one missingness indicator per channel (raw values) |
| `target_lag` | `y_{t-1}, y_{t-2}, y_{t-3}` |
| `roll_mean` | 3-day rolling mean per channel |
| `roll_std` | 3-day rolling standard deviation per channel |

---

## 5. Targets (d)

Two targets are defined per participant-day.

### 5.1 `burnout_index` (regression target)

A **causal 3-day EWMA with α = 0.5** over

* **stress**, z-scored against the participant's **calibration segment**
  (the calibration segment's mean and standard deviation, fitted on
  calibration days only);
* **sleep deficit** — the deviation of the day's sleep from the
  participant's calibration-segment mean sleep, positive when the
  participant slept less than usual;
* **the mood term**, included **only when the corpus carries a mood
  column** (candidates tried, most specific first: `mood`, `pams_mean`,
  `pams`, `focus_mean`, `focus`).

**Documented limitation.** The public mirror's aggregated CSVs carry
stress and sleep but no mood column, so on this corpus the mood term is
absent. It is **not** imputed, simulated, or silently renamed; the
artefact records `used_mood_key: null` and every report states that the
index is a two-component index on this corpus. If a corpus with a mood
column is used later, the term is included automatically and the index
changes definition — the change is a recorded protocol difference, not an
apples-to-apples comparison.

The EWMA is **causal**: the index of day *d* uses only days ≤ *d*.

### 5.2 `burnout_risk` (classification target)

`burnout_risk` is `burnout_index` **above the calibration top-tertile
threshold**. The threshold is the 66.7th percentile of the
participant's calibration-segment index values and is fitted on
calibration windows only (Section 8, rule 2). Validation and test labels
are computed with the calibration threshold and never refit.

---

## 6. Architecture (e): RevIN + persistence-residual head

`twin_tst` — the proposed model — is a small transformer over the window
with two components:

* **Reversible Instance Normalisation (RevIN) per window.** Each window's
  channel block is normalised by its own statistics, so a participant's
  absolute level never has to be learned from other participants.
* **A persistence-residual head.** The model's prediction is the window's
  last observed target lag `y_{t-1}` **plus** the encoder's output. The
  model learns the *delta* over the persistence anchor. If the encoder
  learns nothing, the model degenerates **exactly** to persistence.

The consequence for evaluation: the persistence baseline is a **nested
null** of the proposed model, not merely an external competitor. "Beats
persistence" is therefore a claim the architecture can fail, which is
the point.

---

## 7. Model set, seeds, horizons, metrics (f)

All models receive the same feature matrix (Section 4 layout), the same
targets, the same split, and the same training budget (30 epochs maximum,
early stopping on validation, per v1 §5).

| Model | Role |
|---|---|
| `mean` | the participant's calibration-segment mean (floor) |
| `persistence` | predicts `y_{t-1}` (the null the twin must beat) |
| `ridge` | regularised linear, alpha selected on validation |
| `gru` | recurrent baseline over channel+mask blocks |
| `lstm` | recurrent baseline over channel+mask blocks |
| `dlinear` | decomposition-linear probe (Zeng et al., 2023) |
| `twin_tst` | proposed (RevIN + persistence-residual) |

* **Seeds:** 5 (0–4) for the main comparison; failed seeds retained and
  reported, per v1 §5.
* **Horizons:** 1 and 3 days ahead of the cutoff, reported separately.
  A result may only be quoted with its horizon.
* **Regression metrics** (`burnout_index`): MAE, RMSE, R2, Spearman.
* **Classification metrics** (`burnout_risk`): AUROC, F1, precision,
  recall — each with **explicit denominators** (n positive / n negative
  in the evaluated partition). A classification statistic is never
  reported without its denominator; a rate computed on fewer than 20
  events is reported with the numerator alongside, per v1 §9's rule.

---

## 8. Leakage safety

These rules are constraints on the implementation, and the implementation
is written so that each rule has exactly one place to hold.

1. **All normalization statistics are fitted on the calibration segment
   only.** The target z-score mean/standard deviation, the sleep-deficit
   mean, and (for the ridge baseline) feature standardisation are
   computed from calibration data and then applied unchanged to
   validation and test.
2. **The risk threshold is fitted on calibration windows only.** The
   top-tertile threshold is a calibration-segment statistic (rule 1); it
   is never refit on validation or test, and validation/test labels are
   produced with the frozen threshold.
3. **Targets are causal.** The EWMA reads only days ≤ its own day. The
   z-score statistics and the threshold come from the calibration
   segment, which precedes validation and test days chronologically by
   construction of the split.
4. **Window features never see the target day.** A window with cutoff
   *t* and horizon *H* predicts the index on *t + H*; every feature —
   channel rows, masks, rolling statistics — ends at *t*, and the
   deepest lag is `y_{t-1}` on the cutoff day itself. No feature can
   reference a day later than *t*.
5. **No back-fill, no interpolation** (D-03 unchanged). Forward-filled
   values carry an earlier observation forward; a leading gap stays
   missing and is marked by the mask.
6. **RevIN is per-window.** Its statistics are computed from the window
   itself at train and inference time alike; it uses no cross-window or
   cross-participant statistics and so cannot leak across the split.
7. **Independent verification.** Predictions and labels are saved for
   the recorded partitions and the metrics are recomputed independently
   (`scripts/verify_results.py`), as in v1 §11's discipline.

---

## 9. The v1 result is a labelled comparison estimand (h)

The executed v1 cold-start result (Section 1) is **retained verbatim** as
a labelled comparison arm.

* Every artefact labels its estimand: `cold_start_v1` or
  `personalized_v2`.
* The two estimands are reported **side by side** and are **never
  pooled, averaged, or differenced as if they were one estimand**. No
  table may contain a v1 number and a v2 number in the same column, and
  no summary may aggregate them.
* The comparison arm exists to answer one question honestly: *does
  personalising the estimand change the answer on the same corpus?* It
  does not rescue, weight, or replace the v1 number, and the v1 null is
  reported in the manuscript as a finding about the cold-start premise
  (decision D-23).

---

## 10. Ablations (g) — exploratory, retrained

Each ablation is a **retrained** model with the feature block zeroed from
the inputs, not a masked inference-time model. Feature groups:

| Ablation | Blocks removed |
|---|---|
| `sleep` | the `sleep` channel (channel + mask + rolling) |
| `screen_phone_usage` | `screen_time`, `phone_charge` |
| `social_activity` | `conversation`, `physical_activity`, `sms`, `audio` |
| `target_lags` | `target_lag`, `roll_mean`, `roll_std` |

Ablations run at 3 seeds (per v1 §5's ablation budget) and are reported
as **exploratory**. The removing of `target_lags` disables the
persistence anchor (Section 6), so `twin_tst` without target lags is a
different architecture, and its result is described as such.

---

## 11. What does not change

* v1 §8 (generative evaluation) and §9 (safety evaluation) are unchanged;
  the coupling and safety protocols are untouched by this amendment.
* v1 §11's hash discipline is unchanged: a run whose recorded protocol
  hash differs from the current one is reported as exploratory.
* Decisions D-01 through D-21 are unchanged. In particular D-03 (causal
  imputation), D-04 (preprocessing fitted on training data only), D-12
  (a metric that cannot be computed is reported as not evaluated), and
  D-14 (provenance labels) apply to every v2 run.

---

## 12. Implementation and protocol hash

* Targets: `src/neura_twin/data/twin_targets.py`
  (`build_twin_targets`, `EWMA_ALPHA = 0.5`, calibration-segment
  z-scores, tertile threshold, mood-column candidates).
* Windows and split: `src/neura_twin/data/twin_windows.py`
  (`build_twin_windows`, `LOOKBACK_DAYS = 7`, `temporal_calibration_split`).
* Model: `src/neura_twin/forecasting/twin_model.py`
  (RevIN + persistence-residual).
* Suite: `src/neura_twin/experiments/twin_suite.py`;
  CLI: `python -m neura_twin.cli run-twin` (horizons `1,3`; seeds
  `0,1,2,3,4`; ablations `sleep,screen_phone_usage,social_activity,
  target_lags`).
* The protocol hash (v1 §11) is extended with the amendment's fields —
  split rule, feature blocks, target definitions, architecture, model
  set, horizons, metrics, and the comparison-estimand rule of Section 9.
  v1 runs keep the v1 hash and the v1 label.

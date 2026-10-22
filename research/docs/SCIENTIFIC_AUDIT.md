# Scientific Audit — Neura Twin (original manuscript and implementation)

**Date:** 2026-10-22
**Auditor:** lead research engineer (self-audit; no independent delegation available for the original artefact at audit time — see `docs/REVIEW_LOG.md`)
**Artefacts audited:** `D:\projects\urop\neura-twin\paper\neura_twin_paper.tex`, `..._springer.tex`, `D:\projects\urop\neura-twin\backend\**`, `D:\projects\urop\neura-twin\frontend\**`, `firestore.rules`

---

## 1. Executive finding

The original manuscript describes a coherent, well-specified *system*. It does
not describe a *validated result*. The implementation is real, readable, and
reproducible; the scientific claims resting on it are not.

The decisive finding is structural rather than a collection of small errors:

> The forecasting task, as specified, cannot be a forecasting task. The
> target is an algebraic function of the model's own inputs.

Everything else follows from that. The reported RMSE of 0.104 is a
reconstruction score against a target that the model could in principle
compute from its inputs. The reported attention analysis is a re-discovery of
the target's own recency kernel. The reported feature ablation re-derives the
weight vector that was used to synthesise the labels. The reported safety
metric has no rubric, no denominator, and no rater protocol.

**No claim in the manuscript is currently supported by an executed experiment
on real data.** The claim ledger (`docs/CLAIMS_LEDGER.md`) records 33 claims:
6 `REPRODUCED` (all of them about *code*), 5 `ARITHMETIC_VERIFIED` (about
*arithmetic*), 6 `REFUTED`, 1 `UNSUPPORTED`, 15 `NOT_TESTED`/`BLOCKED`.

This is recoverable. The system design is sound, the failure modes are
diagnosable, and the project can produce legitimate results once (a) an
independently observed future outcome exists, and (b) the target pipeline is
separated from the input pipeline.

---

## 2. Target validity and temporal leakage (Gate A)

### 2.1 What the target actually is

Manuscript Eq. (target):

```
y_i = σ( κ · [ 0.60 · (c_i / 12) + 0.40 · C(X_i) − 0.50 ] ),  κ = 4.0
```

where `c_i` is the PHQ-4 anchor and `C(X_i)` is the "behavioral composite"
"defined in Eq. (hidden)". Eq. (hidden) is the **synthetic surrogate**
generator:

```
ẑ_syn = clip( σ( 0.55 · ( z̄ − 0.15 ) ), 0.02, 0.98 ),
z̄ = Σ_t w̃_t · z_t,      z_t = Σ_j w_j · (x_{t,j} − 5.5)/4.5 + w_7·(2x_{t,7} − 1)
w = (−0.60, +1.70, −1.00, −1.40, −2.20, −1.20, −0.90)
w̃_t ∝ 2^((t−14)/5)
```

The implementation of exactly this is `backend/ml/synthetic_data.py`
(`RISK_WEIGHTS`, `window_risk`, `_daily_logit`).

### 2.2 The validity problem

`C(X_i)` is therefore a **recency-weighted linear functional of the 7 input
channels over the same 14-day window that the model receives**, squashed by a
logistic. Consequences:

1. **Circularity.** The model is trained to reproduce a function of its own
   inputs. RMSE measures function-fitting accuracy, not prospective
   prediction. A linear model on the same features would already be a
   competitive baseline; the "Transformer beats ARIMA" result says nothing
   about fatigue.
2. **No horizon.** `C(X)` is computed *over the same window* the model sees.
   There is no prediction cutoff and no outcome horizon: the "forecast"
   covers the period whose inputs it was given.
3. **Category confusion.** The manuscript's framing ("the probability that
   the user crosses a clinically relevant fatigue threshold") describes
   category 4 of the four prediction kinds (probability of a clinically
   meaningful future event). The mathematics is category 1 (reconstruction
   of a known formula). See `docs/ADVERSARIAL_SCIENTIFIC_AUDIT.md` §2.2.
4. **The PHQ-4 anchor cannot rescue it.** The 0.40 behavioural term still
   dominates the composite's *variance* (the behavioural term is a smooth
   function of the inputs; the anchor term is a coarse integer from a
   biweekly instrument). No ablation of the anchor is reported, so the
   proportion of achievable signal that is genuinely exogenous is unknown.

### 2.3 What the target would have to be

A defensible primary task requires: a **prediction cutoff** `t₀`; an input
window `[t₀ − W, t₀]`; a **horizon** `h > 0`; and an outcome measured at
`t₀ + h` **independently of the input channels**. Where a data source
provides only biweekly symptom screening, the honest primary task is
*"predict the next PHQ-4 screening score (or a pre-specified threshold
crossing thereof) from the preceding 14 days of behaviour"* — described
everywhere as **screening-outcome prediction**, never as validated
cognitive-fatigue prediction.

**Gate A status: `BLOCKED`** — cannot be resolved without authorised data
that exposes (a) the outcome instrument's timing and (b) a feature set
disjoint from the outcome's own composition. See §5.

### 2.4 Imputation is not prediction-time safe

`backend/ml/inference_pipeline.py::forward_fill_window` back-fills leading
gaps **from the earliest in-window observation**, i.e. an *earlier* position
is reconstructed using a *later* observation. Combined with the fact that the
window is defined relative to the last observation rather than to a fixed
cutoff, the model can see information that post-dates the nominal prediction
point. This is not leakage in the classic sense (no test labels are touched),
but it does mean the "14 days of history" is not always 14 days of *past*
history. The new implementation replaces it with strictly causal
forward-fill plus a train-fitted fallback for leading gaps
(`src/neura_twin/data/preprocessing.py`).

---

## 3. Feature provenance (Gate G1)

The manuscript's Table "Mapping of Neura-Twin behavioral channels to GLOBEM
source streams" asserts seven specific source streams, including a "Diet
logging sub-study (2022 cohort subset)" for hydration and a "participant
stratified median (6,024 steps)" for activity.

Assessment:

* **None of these can be verified here.** No GLOBEM files, no dataset
  documentation, and no network access to the data provider are present in
  this environment. Every row of that table is therefore `BLOCKED`, not
  "confirmed".
* **The 6,024-step threshold is suspiciously precise** for a value that is
  defined as a median of a distribution nobody has seen. It has the
  signature of an illustrative number rather than a measured statistic.
* **Hydration is the weakest provenance claim.** The OM's related-work
  section (which cites GLOBEM) describes GLOBEM as smartphone *sensing* with
  biweekly PHQ-4 anchors. A diet-logging sub-study may exist, but the
  manuscript neither cites it nor reconciles it with the sensing description.
* **Instruction compliance.** No feature may be fabricated to satisfy a
  seven-column shape. If hydration (or any channel) cannot be sourced, it is
  excluded from the primary analysis and the input schema is reduced
  accordingly, with a separate, explicitly labelled alternative dataset.

**Gate G1 status: `BLOCKED`** — pending authorised local data.

---

## 4. Statistical methodology

* **Estimand is undefined.** The manuscript reports window-level RMSE/MAE
  over windows that overlap in time and share participants. It never states
  whether the estimand is "average error over pooled windows" (a
  window-weighted quantity) or "expected error for a randomly selected
  participant" (a participant-weighted quantity). These differ materially
  when participants contribute unequal window counts, and the choice changes
  the headline number.
* **Uncertainty is wrong by construction.** The reported 95 % CIs come from
  paired **window-level** bootstrap. Overlapping windows from one participant
  are strongly dependent, so this understates uncertainty, typically
  materially. The correct unit is the participant (cluster bootstrap).
* **Only one seed is reported** for the headline model (three are mentioned
  in passing, with the aggregate but not the per-seed values).
* **No calibration analysis** accompanies a sigmoid output, and no event
  definition or prevalence is given, so the output cannot be interpreted as
  a probability.
* **Multiple comparisons are unaccounted for:** eight forecasting models,
  seven ablations, four conditioning variants, three generative baselines,
  plus rank and quantisation sweeps, with no correction or pre-registration.

`docs/STATISTICAL_ANALYSIS_PLAN.md` specifies the replacement protocol
(participant-clustered bootstrap, defined estimand, pre-registered comparison
family, mandatory per-seed reporting).

---

## 5. Gate A resolution options (human decision required)

The project cannot invent an outcome. Three defensible paths:

**Option 1 — Screening-outcome prediction (recommended if PHQ-4 cadence
allows).** Primary task: predict the next biweekly PHQ-4 score (and a
pre-specified threshold crossing) from the preceding 14 days of behaviour.
Honest wording: *"prediction of a future symptom-screening outcome"*. Requires:
PHQ-4 timestamps relative to the behavioural streams, and ≥1 outcome per
participant with a usable history window.

**Option 2 — Exploratory / data-quality study.** If no future outcome can be
placed after any cutoff, restrict all work to (a) data-quality and
provenance findings, (b) the synthetic-oracle suite, and (c) the coupled
generative system's *responsiveness* and *safety* properties, which do not
require a real outcome. This is a smaller but entirely honest project.

**Option 3 — Prospective deployment study.** Instrument the app, enrol
participants prospectively, and collect a real outcome at a fixed horizon.
This is the only path to a clinical-sounding claim, and it is out of scope
for a codebase.

**Required from the human for Option 1 or 3:** the outcome instrument, its
cadence, the timestamp semantics of the behavioural streams, and authorised
local data. Until then the primary forecasting experiment is blocked and no
forecasting result may be reported.

---

## 6. What is sound and worth keeping

The audit should not be read as a demolition. The following are genuine
engineering assets that survive:

1. **A fully specified, testable temporal architecture** with an exact
   parameter count (604,417) and executable architectural assertions.
2. **A clean, dependency-light feature contract** (`ml/features.py`) that
   fixes one canonical ordering and normalisation for the whole stack.
3. **A correct, tested imputation primitive** (after the causal back-fill
   defect is fixed) with explicit edge-case behaviour.
4. **A genuinely reproducible synthetic generator** with a documented
   generative function, useful as an oracle harness.
5. **A rule-level anonymity design** for the community board that is
   verifiable by inspection and does not leak identity through post
   metadata.
6. **A working end-to-end streaming architecture** (Firestore → impute →
   TST → prompt → SSE) with correct degradation behaviour when components
   are absent.
7. **A coherent experimental scaffold** (registry, runner, checkpoints,
   verifier) that only needs to be pointed at a valid target.

The engineering is ahead of the science. The rebuild inverts that.

---

## 7. Audit conclusion

The original manuscript must not be used as a source of claims. It may be used
as a source of *design ideas* and of *implementation* (which is preserved and
audited in `D:\projects\urop\neura-twin`). Its numerical content is
historical and unsupported, and in six specific places (C-06, C-11, C-12,
C-17, C-19, C-31) it is internally contradictory or contradicts the code.

**Gate A: `BLOCKED`. Gate G1: `BLOCKED`. Gate G2: `BLOCKED`.**
Work continues on everything that does not depend on those gates: the data
layer, the split machinery, the baseline suite, the scientific-validity test
harness, the generation interface, the safety harness, and the cluster
runbook — all with results that are honestly labelled as fixture-based until
real data arrives.

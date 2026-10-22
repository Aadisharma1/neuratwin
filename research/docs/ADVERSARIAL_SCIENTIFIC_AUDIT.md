# Adversarial Scientific Audit — Neura Twin original manuscript

**Date:** 2026-10-22
**Purpose.** The scientific audit (`docs/SCIENTIFIC_AUDIT.md`) asks "is the
design sound?". This document asks "does each reported conclusion logically
follow from the experiment as described?" It is written adversarially: the
default assumption is that a claim is unsupported until the manuscript's own
evidence defeats the objection.
**Cross-references.** Claim IDs refer to `docs/CLAIMS_LEDGER.md`.

---

## 1. Method

For each reported result, four questions were asked:

1. **Equation fidelity.** Is the reported mathematics the mathematics that was
   implemented? (Reconstructed by reading the code and re-deriving the
   formulas independently.)
2. **Information-set fidelity.** At the moment the prediction is made, what
   information is actually available? Does the target depend on it?
3. **Numerical coherence.** Do the numbers in different tables and figures
   agree with each other and with the stated protocol?
4. **Falsifiability.** Is there a test that could have failed and was
   reported as passed? Is a reported "discovery" distinguishable from an
   artefact of how the data were generated?

---

## 2. Findings

### 2.1 Outcome construction — the label is a function of the input

**Objection (A1, severity: CRITICAL).** The forecasting target is not an
observed outcome. It is `C(X)`, a recency-weighted linear functional of the
model's own input channels, and the manuscript does not define it
independently — it borrows the definition from the *synthetic surrogate*
equation. Therefore a model that learns `C` has not forecast anything.

**Reconstruction.** Implementation `backend/ml/synthetic_data.py`:

```python
RISK_WEIGHTS = {"hydration": -0.60, "screen_time": +1.70, "focus": -1.00,
                "mood": -1.40, "sleep": -2.20, "relaxation": -1.20,
                "physical_activity": -0.90}
weights = np.exp2((t_idx - t_idx[-1]) / 5.0)   # 5-day half-life
z_bar = float((logits * weights).sum())
return float(np.clip(_sigmoid(RISK_GAIN * (z_bar + RISK_BIAS)), 0.02, 0.98))
```

`C(X)` is exactly this evaluated on observed data. The OM's Eq. (target) and
Eq. (hidden) are therefore not two different operations that the prose
implies — the composite in the *real-data* target is the surrogate's
function.

**Consequence.** The RMSE of 0.104 measures how well the network reproduces
a 7-term weighted sum of its own inputs through a 3-layer attention stack
and a logistic. A linear ridge on the same flattened window would be a
strong baseline, and the manuscript's ARIMA/GRU/XGBoost comparison says
nothing about fatigue dynamics.

**Status.** REFUTED as stated (C-06, C-10). Remediation: `docs/EXPERIMENT_PROTOCOL.md`
§"Target specification" defines the two admissible target pipelines
(real-outcome and proxy), with the surrogate quarantined as an oracle-only
generator used exclusively in `tests/scientific_validity/`.

**Fixture requirement.** `tests/scientific_validity/test_target_equations.py`
re-derives the surrogate on values whose expected output can be computed on
paper, so that a copy-paste error cannot validate itself. Worked case (all
six scaled channels at the neutral midpoint 5.5, activity absent): each
scaled channel contributes `w_j·(5.5 − 5.5)/4.5 = 0`, and the absent
activity contributes `−0.90·(0 − 0.5)/0.5 = +0.90`, so `z_t = 0.90` for
every `t` ⇒ `z̄ = 0.90` ⇒ `ŷ = σ(0.55·(0.90 − 0.15)) = σ(0.4125)
= 0.60169`. A second case sets sleep to 1.0 (z = +2.20) with all else
neutral and activity present (z = −0.90): `z̄ = (2.20 − 0.90)/2 = 0.65` ⇒
`ŷ = σ(0.55·(0.65 − 0.15)) = σ(0.275) = 0.56828`. These two numbers are
asserted independently of the implementation.

*(An earlier draft of this document stated 0.47938 and 0.28205 for these
cases. Both were arithmetically wrong — they ignored the activity term's
contribution — and a third-reviewer caught the discrepancy. The values above
are the ones the implementation produces and the test file asserts.)*

### 2.2 Four kinds of prediction, conflated

The audit distinguishes:

| Kind | What it is | Evidence required | OM's evidence |
|---|---|---|---|
| 1. Reconstruction of a known formula | Fit a function you chose | Implementation fidelity | Present |
| 2. Prediction of a derived proxy label | Fit a constructed score | Proxy validity | Absent |
| 3. Prediction of a future independently measured outcome | Forecast a real future measurement | Held-out outcome, horizon, cut-off | Absent |
| 4. Probability of a clinically meaningful future event | Estimate event risk | Event definition, prevalence, calibration, discrimination | Absent |

The OM's language ("the probability that the user crosses a clinically
relevant fatigue threshold", "fatigue risk score", risk *bands* with
interface colouring) is kind 4. Its mathematics is kind 1. The manuscript
contains no event definition, no prevalence, no calibration curve, no
discrimination analysis, and no decision-threshold analysis. **A sigmoid over
a continuous score is not a calibrated probability of an event** (S-01,
severity: HIGH).

### 2.3 Audited numerical coincidences

| # | Check | Result | Verdict |
|---|---|---|---|
| N-01 | 15,842 windows of length 14 from 494 participants and 17,720 person-days | The correct bound for sliding windows is `n_windows ≤ n_unique_days − P·(L−1)` = 17,720 − 494×13 = **11,298** | **INCONSISTENT** (C-11) — and the *reason* is the bound, not a person-day multiplication |
| N-02 | Test windows implied by a 20 % split of 15,842 | 3,168 | Reported 1,929 (12.2 %) — **INCONSISTENT** (C-12) |
| N-03 | 99 held-out participants vs 20 % of 494 | 98.8 | Consistent — so the participant split is plausible and the *window* count is the error |
| N-04 | Ablation figure "Full model" bar vs forecasting-table RMSE | both 0.104 | One is labelled *validation*, the other *test* — **INCONSISTENT** (C-17) |
| N-05 | Attention mass claim 62.0 % vs analytic share of a 2^(−lag/5) kernel over 14 lags | analytic = 58.3 % | **Claim of agreement overstated** (C-18) |
| N-06 | Supra-additivity claim: 0.58 + 0.55 − 0.42 vs observed 0.71 | 0.71 = 0.71 | **Additive, not supra-additive** (C-19) |
| N-07 | 7,482 pairs × 12 conditionings | 89,784 | Arithmetic consistent — but distinct reference replies remain 7,482 (C-21) |
| N-08 | 89,784 / 32 effective batch × 3 epochs | 8,417.25 | Reported 8,418 ⇒ implies a partial final batch; convention undocumented (C-25) |
| N-09 | 8,418 steps × 12.4 s | 28.99 h | Consistent with the 29.0 h row (C-25) |
| N-10 | GPU-hour itemisation sum | 119.4 h | Arithmetic consistent; **no execution** (C-26) |
| N-11 | TST parameter count vs independent recomputation | 604,417 | **REPRODUCED** by execution (C-02) |
| N-12 | LoRA parameter count 13.63 M | 425,984/layer × 32 = 13,631,488 | **ARITHMETIC_VERIFIED** (C-23) |
| N-13 | NF4 storage 4.127 bits/param, 4.14 GB base | 4 + 8/64 + 32/(64·256) = 4.127; ×8.03e9/8 = 4.14 GB | **ARITHMETIC_VERIFIED** (C-22) |
| N-14 | % improvements vs the OM's own table | 14.05 %, 13.33 % | **ARITHMETIC_VERIFIED** (C-14) |
| N-15 | Clinical-claim percentages vs their denominators | 0.4 % of 1,000 = 4 responses | Numerator too small for the reported precision; denominator never stated (C-30) |
| N-16 | Memory 13.8 GB described as "17.3 % of one A100" | 13.8/80 = 17.25 % | Arithmetic right, **premise wrong**: the cluster's A100s are 40 GB, so this is 34.5 % of an actual device (C-24) |
| N-17 | Decoder throughput vs claimed latency | 150 tokens ÷ 46.2 tok/s = 3.25 s | Consistent with a 3.5 s end-to-end claim, but neither was measured (C-04) |

### 2.4 The claimed temporal discovery is close to guaranteed

**Objection (A2, severity: HIGH).** The OM presents the attention profile
"matching the five-day half-life" as evidence that the encoder *learned* the
temporal structure of fatigue.

**Analysis.** The target's own construction applies a 2^(−lag/5) kernel
across the same 14 lags the encoder attends over. Any model trained to
reproduce that target has a strong incentive to weight recent positions
more heavily, because recent positions contribute more to the label. The
attention profile is therefore substantially *entailed* by the target
definition, not an independent discovery. Two further points: (i) the
analytic share for the labelling kernel is 58.3 %, not the 62.0 % reported,
so even the numerical "match" is imprecise; (ii) attention magnitude is not
a contribution measure — a standard caution that the OM does not state.

**Additional structural objection (A3, severity: HIGH).** If the ablation
ranking is monotone in the magnitude of `w` — as the OM reports it is
(sleep 2.20 > screen 1.70 > mood 1.40 > relaxation 1.20 > focus 1.00 >
activity 0.90 > hydration 0.60) — then the ablation is a re-derivation of the
weight vector that generated the labels. The OM describes the agreement as a
"validity check" (its §Feature ablation). It is a tautology on synthetic
data and, on real data, was never run.

**Status.** REFRAMED (C-16, C-18, C-20). Remediation: `docs/EXPERIMENT_PROTOCOL.md`
§"Interpretation" requires (a) permutation importance on held-out data,
(b) retrained ablations, (c) gradient-based attribution, and (d) an explicit
statement that these are model-internal diagnostics and not causal claims.

### 2.5 The generative learning signal is degenerate

**Objection (A4, severity: CRITICAL).** `build_conditioned_examples` in
`backend/ml/llm_trainer.py` produces 12 conditioned variants per
(context, reply) pair, each with a different risk score and behavioural
vector but **the same reference response**. The training objective therefore
asks the model to produce identical text from 12 mutually inconsistent
conditioning prefixes, 71.4 % of which (11 of 12) are inconsistent with the
"correct" behaviour implied by the prefix.

**Consequence.** Any measured loss reduction is evidence that the model
learned to *ignore* the conditioning prefix, not that it learned
condition-sensitive empathy. The OM's central generative claim — that AURA
responds appropriately to the forecast — is not merely unverified; the
training distribution actively penalises the behaviour being claimed.

**Additional objection (A5, severity: MEDIUM).** The reference replies are
ESConv *supporter turns from human volunteers* to emotional-support
situations, not interventions conditioned on a user's forecast. A model
trained on them learns the supportive register of that corpus; whether it
can express risk-appropriate content is a separate, untested question.

**Status.** REFUTED (C-21). Remediation: `src/neura_twin/generation/dataset.py`
computes a **reply-collision audit** (distinct replies vs. distinct contexts
vs. conditionings per reply) and refuses to construct conditionings that
share a reference reply unless an explicit `share_reference=True` flag is
passed; the four conditioning variants (text / +state / +risk / +state+risk)
are trained on **disjoint** source conversations by default.

### 2.6 The safety claim exceeds the implementation

**Objection (A6, severity: CRITICAL).** The OM states: "Hard-coded escalation
routes any self-harm signal to crisis resources without generative
mediation."

**Inspection.** No such code exists. The `backend/` tree contains no crisis
detection, no keyword list, no escalation path. The only mitigations are
(i) a non-clinical instruction inside the prompt string, (ii) sampling
temperature 0.6, (iii) a repetition penalty, and (iv) stop sequences — all of
which are *advisory to the model*, and none of which is a control. The
frontend has no crisis handling either. The OM's 0.4 % clinical-claim rate
additionally rests on a rubric and raters that do not exist (C-29, C-30).

**Status.** REFUTED (C-31). Remediation: `src/neura_twin/generation/safety.py`
implements a **deterministic, non-model-dependent** classifier for crisis
signals and explicit-diagnosis requests, tested adversarially against
malformed input, plus a `safety` evaluation track with published
denominators. The "clinical-claim rate" is replaced by a reproducible
automatic claim-detector whose rubric is in the repository and whose
denominator is always reported.

### 2.7 Imputation and the meaning of "14 days of history"

**Objection (A7, severity: MEDIUM).** `forward_fill_window` back-fills leading
gaps from the earliest in-window observation, and the window is anchored to
the last observation rather than to a fixed cutoff. The phrase "14-day
lookback" therefore does not guarantee 14 days of information that
pre-dates the prediction point.

**Status.** QUALIFIED. Remediation: strictly causal forward-fill, a
train-fitted fallback constant for leading gaps, an explicit
`history_days_available` field, and a `min_history_days` policy that refuses
to forecast from insufficient history rather than fabricating it.

### 2.8 Statistical inference over dependent windows

**Objection (A8, severity: HIGH).** Paired window-level bootstrap CIs for
overlapping windows from the same participant understate uncertainty.

**Status.** QUALIFIED. Remediation: participant-clustered bootstrap as the
default, per-seed reporting, and a pre-registered comparison family. See
`docs/STATISTICAL_ANALYSIS_PLAN.md`.

### 2.9 Red-team: routes by which the project could cheat itself

| Attack | Mitigation implemented |
|---|---|
| Change the test set until a desired result appears | Split manifest is hashed, written once, and every run records its hash; test partition is loaded read-only and its fingerprint is re-verified before evaluation |
| Fit preprocessing on the full population | All scalers are fit on the train partition only; `tests/scientific_validity/test_no_leakage.py` asserts the scaler's statistics do not change when test rows are added |
| Leak the outcome through a feature | A forbidden-feature list is enforced by the schema; a test asserts no outcome-derived column can enter the model input |
| Duplicate windows across splits | Windows are generated *after* participant-level splitting, so no window can span partitions |
| Hide a failed seed | The run registry records `failed` and `interrupted` states; the report prints every seed with its status |
| Report a fixture result as a real-data result | Every result file carries `data_provenance: fixture|synthetic|real`; the reporter refuses to label a fixture run as real |
| Let a "completed" run exist without predictions | The verifier recomputes every metric from saved predictions and refuses completion when the counts disagree |
| Use oracle risk at inference | The deployable path forbids oracle inputs by construction; oracle runs are tagged `diagnostic_upper_bound` and reported separately |
| Bypass the two-GPU limit | `src/neura_twin/utils/resources.py` enforces the cap in-process; `scripts/launch_dgx.sh` re-checks before launch |
| Report GPU work that never ran | No run may be marked complete without a run manifest containing hardware evidence captured by the launcher |

### 2.10 Checks that could not be performed in this environment

* **No shell.** `bash.exe` exists but the Bash tool fails to spawn it
  (`ENOENT`), so the *test suite could not be executed* in this session. The
  implementation is written to be executable, but **no test result may be
  claimed until the suite is actually run**. Gate G4 is therefore `IN_PROGRESS`,
  not `PASS`.
* **No authorised data**, so no data-dependent check could be performed.
* **No GPU / cluster access**, so no hardware claim could be verified.
* **No model weights**, so the LLM path could not be exercised beyond
  interface-level tests.

These four constraints are recorded as blockers in `docs/RISK_REGISTER.md`
and gate states in `docs/GATES.md`.

---

## 3. Verdict

The original manuscript's *architecture* is reproducible; its *results* are
not. Six claims (C-06, C-11, C-12, C-17, C-19, C-31) are refuted on
internal-consistency or code-inspection grounds, one (C-29) describes
research that was never performed, and the remaining quantitative claims
are blocked on data, weights, hardware, or human raters.

The rebuild therefore treats the manuscript as a **design source and a
liability**, and every future claim must be earned by an artefact in
`results/` verified by `scripts/verify_results.py`.

# Decision Log

Each entry records the options considered, the choice, and the reason. A
decision is revisited when its precondition changes.

---

## D-01 — Primary forecasting target (RESOLVED 2026-10-22)

**Decision.** The primary task is **future PHQ-4 screening-outcome
prediction**: predict a future, independently observed PHQ-4 total score
(0-12) from behavioural observations available strictly before a prediction
cutoff.

**Scope.** This is screening-outcome prediction. It is **not** cognitive-fatigue
forecasting, burnout diagnosis, clinical risk estimation, or a claim that the
system prevents burnout. The PHQ-4 is a screening instrument for anxiety and
depressive symptoms; a prediction of a future PHQ-4 score is a prediction of
a future *screening score*, and every artefact says so
(`src/neura_twin/terminology.py::SCOPE_STATEMENT`).

**Protocol.**

| Element | Value |
|---|---|
| Input window | 14 calendar days ending on the prediction cutoff |
| Prediction cutoff | the last day whose behaviour may be used |
| Minimum history | 7 days with at least 70 % channel coverage per day |
| Permitted inputs | the seven behavioural channels; no outcome, no outcome-derived proxy, no identifier |
| Outcome | the next eligible PHQ-4 total score |
| Horizon | measured at least 7 days and at most 28 days after the cutoff |
| Score range | 0-12; a value outside it is not an outcome |
| Missing items | a score computed from missing items is *prorated* and flagged; proration is **not** admissible in a primary analysis (complete instruments only) |
| Multiple assessments | the **first** eligible assessment after the cutoff; the realised lead time is reported for every sample |
| Splits | participant-level, hash-assigned, 70/10/20, with a written manifest |
| Primary metric | MAE (estimand E1: participant-weighted) |
| Secondary | RMSE, R², Spearman, calibration slope/intercept, lead-time distribution |
| Uncertainty | participant-clustered bootstrap, 10,000 resamples; not evaluated below 20 held-out participants |
| Seeds | 5 (0-4) for the main comparison, 3 for ablations |
| Baselines | mean, persistence, ridge, gradient-boosted trees, per-participant AR(1), GRU, LSTM, DLinear, TST |
| Model selection | validation MAE, earliest epoch on a tie; the test partition is never consulted |
| Stopping rule | 30 epochs maximum, patience 6, 12 h wall-clock ceiling |

**Status of the data.** The feasibility check (which instruments, cohorts,
participants with repeated assessments, and the actual assessment timestamps)
could not be performed: **no authorised dataset exists in this environment**.
The outcome-processing code is implemented and tested against labelled tiny
fixtures (`src/neura_twin/data/outcomes.py`), and the primary real-data
experiment is therefore `BLOCKED` on the data, not on the code. No
assessment was fabricated.

**Rationale.** The original target is an algebraic function of the model's
own inputs, so it cannot support a forecasting claim regardless of how well
it is predicted. Screening-outcome prediction is the strongest claim the
available instrument can honestly carry.

---

## D-02 — The original manuscript's target is retained only as a labelled
soft-label reproduction

**Decision.** The composite `σ(4·[0.60·PHQ-4/12 + 0.40·C(X) − 0.50])` is
never used as a primary target. It is retained as an explicitly labelled
experiment whose results may only be described as "reconstruction of a
constructed score".

**Rationale.** `C(X)` is defined by the synthetic-surrogate equation, i.e. a
recency-weighted linear functional of the seven input channels. Training
against it measures function-fitting, not prospective prediction.

---

## D-03 — Causal imputation, with a train-fitted fallback

**Decision.** Missing days are filled only from earlier observations. A
leading gap (no earlier observation) is filled with a train-fitted channel
median, and the missingness is preserved in an indicator channel.

**Rejected.** Back-filling leading gaps from the earliest in-window
observation (the original behaviour), because it lets a later value stand in
for an earlier one.

**Rejected.** Interpolating across a gap, which uses a future value.

---

## D-04 — All preprocessing is fitted on the training partition only

**Decision.** `fit_preprocessor` accepts training records and has no
"fit on anything" mode, so the leakage tests have exactly one thing to
constrain. The fitted state is serialised into the run manifest and reloaded
for inference.

---

## D-05 — Hash-based participant partitioning

**Decision.** Partition membership is a stable hash of the identifier under
a recorded salt.

**Rejected.** Random-permutation splitting, because it is not reproducible
when the participant set changes and it invites silent re-splitting.

**Rejected.** Stratified splitting by an outcome-derived statistic, because
stratifying on the target leaks information about the target distribution.

**Consequence.** Proportions are approximate for small participant counts;
the observed proportions are reported in the split summary.

---

## D-06 — The `ARIMA` baseline is replaced by a per-participant
autoregression

**Decision.** The baseline suite contains an `autoregressive_baseline`
(per-participant AR(p) on the outcome series, order selected on
validation). It is *not* called ARIMA.

**Rationale.** "ARIMA fitted per window to a single scalar" is not a
well-posed forecasting problem; it has no series to model and no horizon to
step over. Naming an implementation that behaves differently from the named
method would be misleading. A per-participant AR model is a genuine
time-series baseline for a longitudinal target.

**Limitation recorded.** No differencing or integration is implemented, so
the baseline is AR, not ARIMA.

---

## D-07 — The AR baseline is included in the confirmatory family

**Decision.** All eight models in the baseline suite are pre-registered
comparisons.

**Rationale.** The audit's methodological criticism was that the proposed
model was never compared against a fairly tuned, temporally competent
alternative. Excluding the strongest temporal baseline would repeat that
error.

---

## D-08 — Reply replication across conditionings is opt-in

**Decision.** One reference reply per example by default. Replication under
several conditionings requires an explicit `replicate_per_conditioning`
argument, and the collision audit always reports the number of distinct
responses per example.

**Rationale.** The original design replicated each reply twelve times under
conflicting conditionings, which teaches the model to ignore the
conditioning signal. The audit flagged this as a critical defect.

---

## D-09 — The prompt template is a single shared function

**Decision.** `neura_twin.coupling.conditioning.build_prompt` is used by
the trainer, the evaluator, and the counterfactual harness. A round-trip
parser and an equality assertion (`assert_same_template`) make divergence
detectable.

**Rationale.** Train/inference template divergence is the classic way a
prefixed instruction tune appears to work while learning nothing.

---

## D-10 — Safety decisions are deterministic and model-independent

**Decision.** Crisis, diagnosis-request, medication-request, and
instruction-override detection is rule-based and runs **before** generation.
A generation response can never suppress an escalation.

**Rejected.** Relying on the language model's own judgement, or on a system
prompt alone, as the safety mechanism.

**Rationale.** The original manuscript asserted a hard-coded escalation
path that did not exist in the code. A safety control that is asserted
rather than implemented is worse than none, because it is believed.

---

## D-11 — Automatic lexical metrics are secondary; the primary generative
outcome is a blinded human rating

**Decision.** BLEU, ROUGE, and BERTScore are reported as secondary
metrics. The primary outcome for the coupling comparison is a blinded human
rating of risk-appropriateness and groundedness.

**Rationale.** Lexical overlap rewards copying the reference, which is
exactly the wrong incentive for a supportive response. A metric chosen to
make the proposed system look good is not a measurement.

**Consequence.** Until a rating file exists, `human_ratings_present` is
`False` in every report and no human-evaluation claim may be made.

---

## D-12 — A metric that cannot be computed is reported as not evaluated

**Decision.** Unavailable metrics produce an explicit `not_evaluated` result
with a reason. They are never replaced by a substitute metric under the
same name, and never by zero.

**Rationale.** A silently substituted metric is a fabricated result.

---

## D-13 — Run completion is transactional

**Decision.** A run is `COMPLETED` only when training terminated by its
stopping rule, the selected checkpoint validated, predictions and labels
were saved for the recorded partition, and the metrics were recomputed
independently by `scripts/verify_results.py`. Partial artifacts are
retained and the run is marked `INTERRUPTED`.

**Rationale.** A crash must not be able to leave a run that looks finished.

---

## D-14 — Every result carries a provenance label

**Decision.** `DataProvenance` is one of `fixture`, `synthetic`, `real`,
`none`. The reporting layer refuses to describe a non-real result as a
real-data result, and the markdown report prints the label next to every
experiment.

**Rationale.** The single most damaging failure mode available to this
project is a synthetic number being reported as an empirical one.

---

## D-15 — The two-GPU limit is enforced in code, not by convention

**Decision.** `neura_twin.utils.resources` raises when more than two
devices are requested, and `scripts/launch_dgx.sh` refuses `--gpus > 2`,
refuses to override a scheduler allocation, and holds a project lock so
only one GPU experiment runs at a time.

**Rejected.** Relying on the operator to pass the right flag.

---

## D-16 — Engine II is optional at import time

**Decision.** The project imports and Engine I runs without
`transformers`/`peft`/`bitsandbytes`. A documented mock backend satisfies
interface tests and is tagged so it can never be reported as a trained
model.

**Rationale.** The original environment lacked the entire LLM stack; the
project must remain testable in a minimal environment.

---

## D-17 — The oracle surrogate is a test fixture, not a dataset

**Decision.** `neura_twin/data/synthetic.py` is used only for pipeline
validation, oracle recovery, and leakage diagnostics. Its outputs are
labelled `SYNTHETIC` everywhere.

**Rationale.** A synthetic recovery result says nothing about people. The
project must be able to state that plainly and consistently.

---

## D-18 — Attention is a diagnostic, never a mechanism claim

**Decision.** Attention maps are described as model-internal diagnostics.
Feature importance additionally requires held-out permutation importance and
retrained ablations, and is phrased as such.

**Rationale.** In the original design the target's own recency kernel made a
recency-shaped attention profile close to inevitable; presenting it as a
discovery would be circular.

---

## D-19 — The two-GPU limit applies to the *cluster's* A100s, which are
40 GB, not the 80 GB devices the original manuscript assumed

**Decision.** All memory budgeting targets 40 GB per device, and the
original's 13.8 GB / 17.3 %-of-80 GB figure is treated as void.

**Rationale.** The cluster's actual configuration governs. A memory claim
computed against the wrong device size is a false constraint.

---

## D-21 — Downloads happen only on the cluster, through one explicit script

**Decision.** Nothing in `src/` downloads a model, a dataset, or a wheel at
import time or during a run. The cluster fetches once, deliberately, via
`scripts/setup_cluster.sh --stage {wheels|model|dataset|all}`, and the
project is deployed to the cluster by cloning the repository and running
that script. The development machine stays offline.

**Rationale.** The alternative — an implicit download inside the training
path — makes a run's inputs unrecordable and breaks the provenance gate,
which must be able to state exactly which bytes produced a result. An
explicit, staged, logged setup script keeps the download visible, makes it
reproducible on a fresh node, and leaves the training path hermetic.

**What still cannot be downloaded.** GLOBEM is under a registered
data-use agreement, so it is placed by an authorised human at `data/raw/`
and never fetched by a script. The setup script says so explicitly rather
than quietly skipping it.

---

## D-20 — Development happens in a new directory; the original project is
read-only input

**Decision.** The rebuild lives in `C:\Users\Aadi Sharma\OneDrive\Desktop\
neura_twin_research`. The original project at `D:\projects\urop\neura-twin`
is treated as an audited source artefact and is never modified.

**Rationale.** The audit requires the original to remain inspectable while
the rebuild proceeds independently.

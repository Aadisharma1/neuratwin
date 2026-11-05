# Statistical Analysis Plan

**Version:** 1.0.0
**Status:** Frozen before the primary test evaluation.

---

## 1. Estimand

The primary estimand is stated explicitly, because several plausible
quantities are easily conflated and they are **not** interchangeable when
participants contribute unequal numbers of windows.

**Primary estimand (E1).** The expected absolute error of a forecast for a
*randomly selected held-out participant*, where the participant is selected
uniformly from the held-out set and the forecast is the one produced for that
participant's most recent evaluation window.

Formally, with participants $i \in \mathcal{T}$ (test set) contributing
$n_i$ windows each:

$$\hat{\tau}_{\text{MAE}} \;=\; \frac{1}{|\mathcal{T}|}\sum_{i \in \mathcal{T}} \frac{1}{n_i}\sum_{j=1}^{n_i}\big|\,y_{ij} - \hat{y}_{ij}\,\big|$$

**Secondary estimand (E2).** Window-pooled MAE,

$$\hat{\tau}_{\text{MAE}}^{\text{pooled}} \;=\; \frac{1}{\sum_i n_i}\sum_i\sum_j \big|\,y_{ij} - \hat{y}_{ij}\,\big|$$

E2 weights participants by their window count and is the quantity most
implementations report by accident. **Both are reported.** The primary
comparison in the experiment protocol uses E1, because it answers the
question a reader actually asks: "how accurate is this system for a person
like me?"

**Third estimand (E3).** Within-participant longitudinal accuracy: the
median of the per-participant MAEs. Reported as a robustness view, because
it is robust to a single participant with many windows.

**Generalisation to a new cohort or collection period** is a *different*
estimand and is only claimed if the data contain multiple cohorts and a
leave-one-cohort-out evaluation is performed. It is otherwise explicitly
out of scope.

---

## 2. Sampling unit and dependence

Temporal windows from one participant overlap in time and are strongly
dependent. Ordinary window-level bootstrap intervals understate uncertainty
and are **not** used anywhere in this project.

* **Primary:** participant-clustered bootstrap. Participants are resampled
  with replacement; all of a resampled participant's windows travel together;
  the statistic is recomputed on the pooled resample. The implementation is
  `neura_twin.forecasting.uncertainty.cluster_bootstrap_interval`, and the
  unit is recorded in the output (`unit="participant"`) so it cannot be
  misread.
* **Number of resamples:** 10,000 for the primary comparison, 2,000 for
  exploratory analyses. The count is recorded.
* **Seed:** recorded, and the bootstrap seed is derived from the run seed so
  the interval is reproducible.
* **Minimum clusters:** if the test partition contains fewer than 20
  participants, a cluster bootstrap is reported as **not evaluated**, with a
  note that the interval would be unstable, rather than a number produced
  from a handful of clusters.

### 2.1 Why clustering matters here

A unit test asserts the direction of the effect: for a synthetic dataset
where every window of a participant carries the same offset, the clustered
interval is strictly wider than the naive window-level interval. This makes
the dependence correction verifiable rather than asserted.

---

## 3. Model comparison

For a new model $M$ against a reference $R$:

1. Compute the per-window absolute error $e_{ij}$ for both models.
2. Compute the **paired** difference $\Delta_{ij} = e^{M}_{ij} - e^{R}_{ij}$.
3. Resample participants with replacement; for each resample recompute the
   participant-weighted mean difference (E1 form).
4. Report the point estimate and the percentile CI of the resampled
   differences.
5. The two-sided p-value is derived from the bootstrap distribution:
   $p = 2\min\{\Pr(\Delta^\* \le 0), \Pr(\Delta^\* \ge 0)\}$.

Pairing is essential: the same participants contribute to both models, so
between-participant variance cancels.

---

## 4. Multiple comparisons

The confirmatory family is the eight comparisons listed in
`docs/EXPERIMENT_PROTOCOL.md` §6. Holm–Bonferroni correction is applied
within that family, and the corrected p-values are reported next to the raw
ones. Everything outside the family is **exploratory**: it is reported with
that label and cannot support a primary claim, however large its effect.

Sweeps (learning-rate sweeps, rank sweeps, quantisation comparisons) are
exploratory by construction and are never used to select the reported model
for the confirmatory test.

---

## 5. Seeds

* 5 seeds for the main forecasting comparison, 3 for ablations and
  conditioning variants.
* **All** seeds are reported individually, together with the aggregate
  (mean, standard deviation, min, max). An aggregate without its seeds is
  not reported.
* A failed seed is reported with its failure cause and is never omitted.
* A family with fewer than `min_seeds_for_aggregate` completed seeds is
  reported as incomplete rather than summarised.
* Seed-to-seed variation is reported alongside seed-to-participant
  variation, and the larger of the two determines whether a difference is
  distinguishable from training noise.

---

## 6. Calibration

For a continuous outcome, "calibration" means the regression calibration
diagnostic: the slope and intercept of truth regressed on prediction. Slope
1 with intercept 0 indicates an unbiased, correctly scaled predictor.

This is **not** a probability calibration curve. No output of this project is
interpreted as a calibrated probability of a clinical event, because no such
event is defined in the protocol.

If a future protocol defines a binary event, the plan requires: prevalence,
AUROC with participant-clustered CI, Brier score, a reliability diagram,
and a decision-threshold analysis — none of which exist today.

---

## 7. Subgroups

Subgroup analyses (by cohort, by data-completeness level, by baseline risk
band) are reported only when each subgroup contains at least **20
participants**. Below that threshold the subgroup is reported as
"not evaluated — insufficient participants", and the participant counts are
given. Difficult subgroups are not silently excluded.

Where the data are insufficient to test differential behaviour across
subgroups, the conclusion is recorded as **unresolved** rather than as
"no difference observed".

---

## 8. Power and precision

* The detectable effect size depends on the number of held-out
  participants, not windows. With $N$ participants and a participant-level
  standard deviation of the paired difference $\sigma_\Delta$, the
  minimum detectable difference in E1 MAE at 80 % power and $\alpha=0.05$ is
  approximately $2.8\,\sigma_\Delta/\sqrt{N}$.
* This quantity is **computed from the observed data before the comparison
  is reported**, and it is printed alongside the result. A comparison whose
  interval spans a materially important difference is reported as
  inconclusive rather than as "no difference".
* With the synthetic fixtures (16 participants) the detectable difference
  is large; those runs are labelled as pipeline validation and are excluded
  from any power statement.

---

## 9. Reporting requirements

Every result table must carry:

1. the metric definition and its direction;
2. the number of windows **and** the number of participants;
3. the estimand used (E1, E2, or E3);
4. the uncertainty interval and its sampling unit;
5. the number of seeds and their individual values;
6. the data provenance label;
7. the protocol hash and the run IDs.

A table missing any of these is not released.

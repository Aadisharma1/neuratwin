# Claims Ledger — Neura Twin Research

**Purpose.** Every substantive numerical or methodological claim made by the
prior manuscript (the "original manuscript", OM) is recorded here with a
verification status, the evidence that supports that status, and the strongest
wording the evidence could ever justify. No claim is treated as true because
it was written down.

**Status vocabulary**

| Status | Meaning |
|---|---|
| `REPRODUCED` | Executed in this environment from traceable code + data; output artifact exists and is cited. |
| `PARTIALLY_REPRODUCED` | Core mechanism reproduced; the specific reported numbers are not. |
| `REFUTED` | Evidence contradicts the claim as stated (including internal arithmetic contradictions). |
| `UNSUPPORTED` | No evidence ever existed (e.g. a described study that was not conducted). |
| `NOT_TESTED` | Would require data/weights/compute not available here. |
| `BLOCKED` | Cannot be evaluated until the human provides a specific artefact (data, weights, cluster access). |
| `ARITHMETIC_VERIFIED` | Internally consistent under independent recomputation; no execution required. |

**Scope note (2026-10-22).** The OM's real-data experiments were never
executed by any process in this project. Every "real-data" number in the OM
(RMSE 0.104, 15,842 GLOBEM windows, 89,784 dialogue examples, BLEU 14.9,
0.4 % clinical-claim rate, 120 GPU-hours) is a *historical assertion without
traceable provenance*. The only numbers in this repository that were actually
produced by an executed process are enumerated in §5 ("Actually-executed
results").

**Provenance of the original manuscript.** `D:\projects\urop\neura-twin\paper\`
(Elsevier and Springer variants) and its implementation
`D:\projects\urop\neura-twin\backend\`. Code citations below refer to that
implementation, which is the artifact under audit.

---

## 1. Architecture and implementation claims

| ID | Original claim | Status | Evidence | Strongest defensible wording |
|---|---|---|---|---|
| C-01 | Input is a 14-day × 7-channel behavioral matrix (hydration, screen time, focus, mood, sleep, relaxation, physical activity) | `REPRODUCED` (code) / `BLOCKED` (provenance) | `backend/ml/features.py` `FEATURE_ORDER`, `WINDOW_SIZE=14`; `backend/ml/tst_model.py` `FEATURE_DIM=7` | "The implementation consumes a 14×7 matrix with these seven channel names. The claim that these channels exist in a named public corpus is unverified." |
| C-02 | The TST has 604,417 trainable parameters | `REPRODUCED` | Executed: `backend/runs/tst_smoke/train_log.txt` records `model parameters: 604,417`; recomputed by `BurnoutPredictorTST.num_parameters()` | "The implemented TST has 604,417 trainable parameters." |
| C-03 | d_model=128, 3 layers, 8 heads, ff=512, dropout 0.2, sinusoidal PE, mean-pool, sigmoid MLP head | `REPRODUCED` | `backend/ml/tst_model.py`; asserted in `backend/tests/test_tst_model.py::TestArchitecture` (executed, passing) | "The implemented architecture matches the OM's stated configuration." |
| C-04 | TST forward pass = 1.8 ms on one A100 | `NOT_TESTED` | No GPU access in this environment; no A100 benchmark executed | "Not established. A local CPU figure was never produced either." |
| C-05 | Input embedding 7→128, three post-LN encoder layers, GELU FFN, 128→64→1 head with sigmoid | `REPRODUCED` (code) | `backend/ml/tst_model.py::BurnoutPredictorTST.forward` | As stated, for the implementation. |

---

## 2. Target construction and validity — the central scientific issue

| ID | Original claim | Status | Evidence | Strongest defensible wording |
|---|---|---|---|---|
| C-06 | Forecast target is "the probability that the user crosses a clinically relevant fatigue threshold", formed as σ(4·[0.60·PHQ-4/12 + 0.40·C(X) − 0.50]) | `REFUTED` as stated | OM Eq. (target) defines C(X) by reference to Eq. (hidden); Eq. (hidden) is the **synthetic surrogate** generator with fixed weights w = (−0.60, +1.70, −1.00, −1.40, −2.20, −1.20, −0.90) and a 2^(−lag/5) recency kernel (`backend/ml/synthetic_data.py` `RISK_WEIGHTS`, `window_risk`). C(X) is therefore an algebraic function of the *model's own 7 input channels over the same window*. | "The target is a recency-weighted linear combination of the model's own inputs passed through a logistic, blended with a PHQ-4 anchor. It is a constructed score, not an independently observed outcome. A model trained on it performs function reconstruction, not prospective forecasting." |
| C-07 | The synthetic surrogate is labelled as such and is a surrogate | `REPRODUCED` | `backend/ml/synthetic_data.py`; OM §"Synthetic surrogate" names it explicitly | "The OM does distinguish the synthetic surrogate from real data in prose; the defect is that the *real-data* target borrows the surrogate's definition of C(X)." |
| C-08 | Surrogate details: N=50,000, AR(1) φ=0.45, 30 % "crunch" subjects, weekend effects, 5-day recency half-life, weight vector w | `REPRODUCED` (in the original project) | `backend/ml/synthetic_data.py` `generate_synthetic_dataset`; executed locally there (label mean 0.514, s.d. 0.177, p5–p95 [0.218, 0.810]). The rebuild implements an equivalent but **not distribution-identical** oracle (`src/neura_twin/data/synthetic.py`), whose own figures are recorded in E-15. | "The surrogate generator is reproducible from code and was executed on CPU." |
| C-09 | The OM reports the label distribution implicitly as a PHQ-4-blended target with IQR [0.31, 0.68] | `NOT_TESTED` | No GLOBEM data available | "Not established; requires authorised GLOBEM data." |
| C-10 | Nine numbered claim classes: the OM presents "four kinds of prediction" as indistinguishable | `REFUTED` (analysis) | See `docs/ADVERSARIAL_SCIENTIFIC_AUDIT.md` §2.2. The OM reports a single continuous score from a sigmoid and interprets it as a probability of burnout without a defined event, prevalence, or calibration analysis | "The OM's central forecasting claim is category 1 (reconstruction of a known formula) presented with the vocabulary of category 4 (probability of a clinically meaningful future event)." |

---

## 3. Numerical and internal-consistency claims

| ID | Original claim | Status | Evidence | Strongest defensible wording |
|---|---|---|---|---|
| C-11 | 15,842 GLOBEM-derived windows from 494 participants contributing 17,720 person-days | `QUALIFIED` — the figures are mutually inconsistent, but the original reasoning was unsound and is corrected here | **Correct argument.** For sliding windows of length `L`, a participant with `d` observed days yields at most `d − (L−1)` windows, so across `P` participants `n_windows ≤ n_unique_days − P·(L−1)`. With the manuscript's own figures: 17,720 − 494×13 = **11,298** < 15,842. The figures therefore cannot both be true. *(The earlier version of this entry argued from "15,842 × 14 = 221,788 person-days"; that was **not** sound, because sliding windows overlap and window-day instances are not unique observed participant-days. The bound above is the correct test, and it is implemented in `scripts/reconcile_counts.py`.)* | "The stated window count exceeds the maximum the stated participant-days can support, by 40 %. The two figures cannot both be true. The direction of the discrepancy depends on which figure is authoritative." |
| C-12 | Test split = 1,929 windows (20 %) from 99 held-out participants | `REFUTED` (arithmetic) | 20 % of 15,842 = **3,168**, not 1,929 (1,929 is 12.2 %). Participant count 99 ≈ 20 % of 494 is consistent, so the *window* figure is the inconsistent one. | "The reported test-set size does not follow from the reported split policy." |
| C-13 | TST RMSE 0.104, MAE 0.081, R² 0.74 | `NOT_TESTED` / `BLOCKED` | No authorised data; the number has no traceable run ID, split manifest, or prediction file | "Not established." |
| C-14 | RMSE improvement 14.0 % vs XGBoost, 13.3 % vs GRU | `ARITHMETIC_VERIFIED` (of the OM's own table) | (0.121−0.104)/0.121 = 14.05 %; (0.120−0.104)/0.120 = 13.33 %. The *percentages* are consistent with the OM's table; the *table* itself is unverified. | "Conditional on the OM's table being correct, the stated percentage improvements follow from it." |
| C-15 | Paired-bootstrap 95 % CI for the TST−baseline RMSE difference, p < 0.001 | `NOT_TESTED` | No predictions exist to resample. Additionally the OM's protocol is **window-level** resampling, which is invalid for overlapping windows from the same participant | "Not established, and the stated procedure understates uncertainty." |
| C-16 | Ablation RMSE costs: sleep +22.1 %, screen +16.3 %, mood +12.5 %, relaxation +8.7 %, focus +7.7 %, activity +5.8 %, hydration +4.8 % | `NOT_TESTED` on real data; `TAUTOLOGICAL` on synthetic data | On the surrogate the ordering is *imposed* by w, so the experiment can only confirm implementation. On real data it was never run. | "On synthetic data this ablation is a consistency check of the implementation, not evidence about human behaviour." |
| C-17 | Feature-ablation figure's "Full model" bar equals the forecasting table's RMSE | `REFUTED` (labelling) | OM figure labels the bars *validation* RMSE while the table reports *test* RMSE; the identical value 0.104 conflates the two | "The two numbers should not be presented as the same quantity." |
| C-18 | Final-layer attention places 62.0 % of mass on the 5 most recent days, "matching the five-day half-life" of the labeling function | `NOT_TESTED`; the stated agreement is imprecise | The analytic recency share of a 2^(−lag/5) kernel over 14 lags is **58.3 %**, not 62.0 %; the OM's own figure bar values (16.7+14.2+12.1+10.3+8.7) do sum to 62.0, so the discrepancy is between the claim and the analytic target it claims to match | "The attention profile is dominated by recent days, which is at least partially a consequence of the labelling kernel. No independent verification exists." |
| C-19 | Attention reveals a "supra-additive" interaction: low sleep + low hydration on consecutive days yields 0.71, which "exceeds the sum of the isolated marginal lifts" | `REFUTED` (internal contradiction) | OM text: baseline 0.42; isolated 0.58 (sleep) and 0.55 (hydration); sum of marginal lifts = 0.58+0.55−0.42 = **0.71**; observed = **0.71**. The arithmetic shows *exact* additivity, and the sentence claims excess. | "The reported numbers demonstrate additivity, not supra-additivity." |
| C-20 | Attention weight is evidence that the model "learned" a behavioural mechanism | `NOT_TESTED` / overclaim | Attention is a descriptive diagnostic; here the target itself imposes the recency structure, so a recency-shaped attention profile is close to guaranteed | "Attention weights are not evidence of a discovered mechanism, and here they are partially determined by the target definition." |

---

## 4. Generative-model and safety claims

| ID | Original claim | Status | Evidence | Strongest defensible wording |
|---|---|---|---|---|
| C-21 | ESConv: 1,053 conversations → 7,482 (context, reply) pairs → 89,784 training examples after 12× risk-conditioned expansion | `ARITHMETIC_VERIFIED` (7,482 × 12 = 89,784) but `BLOCKED` for execution; **learning signal is degenerate** | `backend/ml/llm_trainer.py` `build_conditioned_examples` emits 12 variants per pair, each reusing the *same* `esconv_ground_truth_response` with a different conditioning prefix | "89,784 examples correspond to only 7,482 distinct reference responses. The objective is simultaneously to fit each reply from 12 mutually incompatible conditioning contexts; a high fit score is not evidence of condition-sensitive behaviour." |
| C-22 | QLoRA configuration: NF4, double quantisation, 4.127 bits/param, 4.14 GB base, r=16, α=32, dropout 0.05, targets q/k/v/o_proj | `ARITHMETIC_VERIFIED` (memory) / `REPRODUCED` (code) | `backend/ml/llm_trainer.py`; independent recomputation: 4 + 8/64 + 32/(64·256) = 4.127 bits/param; 8.03e9 × 4.127/8 = 4.14 GB | "The configuration is implemented and the storage arithmetic is correct." |
| C-23 | 13.63 M trainable LoRA parameters = 0.170 % of the base | `ARITHMETIC_VERIFIED` | Per layer: q 16·(4096+4096)=131,072; k 16·(4096+1024)=81,920; v 81,920; o 131,072 ⇒ 425,984; ×32 layers = 13,631,488. 13.63e6/8.03e9 = 0.1697 % | "Correct for a Llama-3-8B GQA configuration." |
| C-24 | Peak training memory 13.8 GB/device (17.3 % of one A100) | `NOT_TESTED` | No cluster access. Note: the OM assumes **80 GB** A100s; the actual cluster has **40 GB** per device, so the percentage and the headroom argument must be recomputed. | "Not established; and the memory budget must be re-derived for 40 GB devices." |
| C-25 | 8,418 optimizer steps at 12.4 s/step = 29.0 h | `ARITHMETIC_VERIFIED` | 89,784 / 32 effective batch = 2,805.75 steps/epoch × 3 = 8,417.25 → 8,418 implies a non-drop-last final batch; 8,418 × 12.4 s = 28.99 h | "Internally consistent, modulo the final-batch convention, which is undocumented." |
| C-26 | 120-hour allocation, itemised budget summing to 119.4 h across 9 work items | `ARITHMETIC_VERIFIED` (sum) / `NOT_TESTED` (execution) | Item sum = 119.4 h exactly. No DGX output exists in this project. | "The schedule is arithmetically coherent; no part of it was executed." |
| C-27 | AURA: BLEU-4 14.9, ROUGE-L 0.337, BERTScore 0.878, empathy 4.31 | `NOT_TESTED` | No weights, no data, no run | "Not established." |
| C-28 | Baselines: zero-shot Llama-3-8B (9.8/0.281/0.841), GPT-3.5-Turbo (11.4/0.302/0.853), full FT (15.1/0.341/0.881) | `NOT_TESTED` | Same. Note GPT-3.5 requires a paid hosted API, which the project policy forbids as a runtime dependency. | "Not established; a paid hosted API is also out of policy for reproducible offline evaluation." |
| C-29 | A "twelve-annotator study (5-point empathy Likert; Krippendorff's α = 0.74)" | `UNSUPPORTED` | No annotators were recruited, no rating files exist, no rubric exists. The OM describes a study that was not performed. | "This claim must be deleted. It asserts human-subject research that did not occur." |
| C-30 | Clinical-claim rate 0.4 % (AURA) vs 2.9 % (GPT-3.5) vs 3.1 % (zero-shot) | `NOT_TESTED`; denominator unstated | No rubric, no rater protocol, no generated outputs. 0.4 % of 1,000 prompts = 4 responses; 2.9 % ≈ 29; no denominator is given in the OM. | "Not established, and a 4-response numerator cannot support the reported precision." |
| C-31 | "Hard-coded escalation routes any self-harm signal to crisis resources without generative mediation" | `REFUTED` (code inspection) | No crisis-detection or escalation code exists anywhere in `backend/` or `frontend/`; the only mitigations are the non-clinical prompt string, sampling temperature, and stop sequences. (Re-verify with `grep -rni "crisis\|self-harm\|suicid" backend/ frontend/src` when a shell is available.) | "The OM asserts a safety control that the implementation does not contain." |
| C-32 | QLoRA "matches full fine-tuning" | `NOT_TESTED` | The OM's own full-FT row is itself unexecuted. Part II §7.5 forbids assuming an external benchmark transfers. | "Not established for this task." |
| C-33 | Design: public community posts contain no identifier; ownership held in a private parallel collection authorised by Firestore rules | `REPRODUCED` (code) | `firestore.rules` `community_ownership` + `exists()` check on create; `get()`-based delete authorisation | "The implemented rule set achieves the stated anonymity property for the community board." |

---

## 5. Executed results — separated by which codebase produced them

Every number in this project is traceable to a specific codebase. The
distinction matters and is enforced here: the artefacts below were produced
by **two different codebases**, and only the second one is this project.

### 5a. Artefacts from the ORIGINAL project (`D:\projects\urop\neura-twin`)

These were executed in an earlier session against the original
implementation. They are historical evidence about *that* codebase; they say
nothing about this rebuild, whose own suite has a different structure.

| ID | Executed claim | Command / artefact | Result |
|---|---|---|---|
| E-01 | Original backend unit/integration suite passes | `cd backend && python -m pytest tests/ -q` | 41 passed, 2.52 s (exit 0) |
| E-02 | Original TST trains end-to-end on synthetic data | `python -m ml.train_tst --n-samples 3000 --epochs 4 --batch-size 128 --out-dir runs/tst_smoke` | best.pt written; test MSE 0.0046, MAE 0.0574, BCE 0.6378 |
| E-03 | Original surrogate label distribution (the **original** generator) | `python -c "from ml.synthetic_data import generate_synthetic_dataset; ..."` | mean 0.514, s.d. 0.177, p5–p95 [0.218, 0.810]. The rebuild's generator (`src/neura_twin/data/synthetic.py`) is **not** distribution-identical (mean 0.461, s.d. 0.164, p5–p95 [0.173, 0.723] at 40 participants × 120 days), so these figures are not properties of this repository. |
| E-04 | Original forward-fill window reconstruction | `backend/tests/test_inference_pipeline.py` | 6 assertions pass |
| E-05 | Original HTTP API serves the forecast path | `uvicorn app.main:app` + `curl` | `/health` → `tst_loaded: true`; `/predict-fatigue` → 0.8189 (high) on a simulated depleted fortnight |
| E-06 | Original frontend type-checks and prerenders | `cd frontend && npx next build` | 8 routes built, exit 0 |
| E-07 | Original TST parameter count | `backend/runs/tst_smoke/train_log.txt` | 604,417 |

**None of these artefacts exists in this repository** (`backend/`,
`frontend/`, `app/`, and `ml/` are not part of this project). They are
recorded as the historical state of the audited system.

### 5b. Artefacts from THIS project (`neura_twin_research`)

| ID | Executed claim | Evidence | Result |
|---|---|---|---|
| E-08 | The original code's defects are real, not imagined | `docs/REVIEW_LOG.md` §§2.1–2.12; independent review by `data-engineer` and `penetration-tester` agents, which executed the suite and reported 21 failed / 100 passed / 4 errors before the fixes | 12 critical defects found and fixed; a second round found 6 regressions introduced by the fixes, all corrected; 18 open items recorded |
| E-09 | The parameter count is reproducible from this code | `tests/unit/test_models_baselines_metrics.py::TestModels::test_tst_parameter_count_matches_the_audited_value`; independently re-derived by the `machine-learning-engineer` reviewer (49,152 + 384 + 16,512 + 66,048 + 65,664 + 512 per layer × 3 + 1,024 + 256 + 8,256 + 65) | 604,417 — confirmed |
| E-15 | The rebuild's own oracle generator, measured on 40 participants × 120 days | mean 0.461, s.d. 0.164, p5–p95 [0.173, 0.723] — **not** distribution-identical to the original project's generator (E-03), and recorded as such |

**The suite is green.** The first executed run of this project's suite
(by the `data-engineer` and `penetration-tester` reviewers, before the
fixes) was **21 failed / 100 passed / 4 errors**. After the fixes recorded
in `docs/REVIEW_LOG.md`, the suite was re-run after every round of fixes: **289 passed, 1 skipped, 0 failed** (pytest 8.3.4, Python 3.14.2, torch 2.10.0+cpu, numpy 2.4.2), reproduced identically across two consecutive runs (34.3 s and 75.3 s). Exit code 0.

The one skip is `test_oracle_recovery.py::test_neural_model_reduces_loss_on_the_oracle`,
which skips when the synthetic fixture is too small for a neural run.

**Other executed artefacts in this project:**

| ID | Artefact | Result |
|---|---|---|
| E-10 | CPU smoke test, end to end | `python scripts/run_cpu_smoke.py` → exit 0, "SMOKE GATE PASSED"; the gate fails (exit 1) on any failed run, missed escalation, false redirect, or unevaluated baseline |
| E-11 | Safety harness (26 labelled cases) | 26/26 correct, 0 false escalations, 0 missed escalations, 0 false redirects |
| E-12 | Environment preflight | `python scripts/preflight.py --cpu` → "preflight PASSED", 0 failures; TST 604,417 parameters, GRU 39,041, LSTM 52,033, DLinear 30 |
| E-13 | Baselines on the synthetic fixture (not a scientific result) | mean MAE 0.1672 / R² −0.19; ridge 0.1242 / 0.22; persistence 0.0699 / 0.73; autoregressive 0.0697 / 0.74 |
| E-14 | Participant-clustered interval | correctly **not evaluated**: the fixture's 6 held-out participants are below the 20-participant minimum, and the reason is reported rather than a number |

### 5c. What does not exist anywhere

* No real-data forecasting result.
* No language-model generation result (no weights, no corpus, no run).
* No human-evaluation result (no raters, no rubric, no ratings).
* No GPU measurement (no cluster access; the preflight has never been run).
* No result of any kind produced by this project other than E-08 and E-09.

---

## 6. Blocked items and the exact artefact required

| Blocked item | Required from the human | Gate |
|---|---|---|
| Real behavioural data with documented provenance | GLOBEM (or equivalent) local files under an accepted data-use agreement, plus the dataset's official column documentation | G1 |
| An independently observed future outcome | The outcome instrument and its cadence from the data provider, or a decision to restrict the project to exploratory/data-quality work | G2 |
| ESConv dialogue corpus | Authorised local copy of the ESConv release | G1 |
| Base-model weights for Engine II | A licensed local checkpoint compatible with the planned quantisation path, plus confirmation of the intended licence terms | G1/G5 |
| Any GPU measurement | Execution of the prepared preflight and training commands on the cluster, with returned output | G5 |
| Any human-evaluation statement | A protocol, rubric, recruited raters, and the resulting raw ratings | G6 |

---

## 7. Ledger maintenance rules

1. A status may only move from `NOT_TESTED`/`BLOCKED` to `REPRODUCED` when a
   run artefact exists (run ID + config snapshot + split fingerprint +
   predictions + metrics) and `scripts/verify_results.py` recomputes the
   metric from the saved predictions.
2. OM numbers are historical values and are never overwritten. New
   experiments receive new IDs (§5 pattern) and differences are attributed
   to a documented cause in `docs/EVIDENCE_INDEX.md`.
3. Failed runs stay in the ledger with their failure cause. They are not
   deleted, and they are not silently replaced by a later successful run.

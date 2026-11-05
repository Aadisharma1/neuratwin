# Twin-suite results summary (amendment v2 — personalised digital twin)

Generated 2026-11-05T17:03:05+00:00 by `scripts/summarize_twin_results.py` from the JSON artefacts in `C:\Users\AADISH~1\AppData\Local\Temp\twin_suite_fetch_20261105T170301Z` (fetched from the analysis server's `~/neuratwin/research/results/twin_suite/`). All numbers are quoted verbatim from those artefacts; nothing is rounded twice or pooled across estimands.

## 1. Provenance

- Estimand: `personalised_digital_twin` (split: `per_participant_chronological_calibration`) — a DIFFERENT estimand from v1's cold start; reported side by side, never averaged (see §5).
- Corpus fingerprint: `c195c4cb761625d91be63d2bdb13f1f2373c0d5e2900a2ba4af1dea419f49cb8`.
- Records: 1447 participant-day observations.
- Participants: 29 (computed from data/processed/observations.jsonl).
- Target (burnout_index): cumulative EWMA (alpha=0.5) of components: stress_z, sleep_deficit; over 1447 target-days. Component note: "no mood/focus EMA column found; the index uses stress and sleep components only (documented limitation)".
- Risk label (burnout_risk): index above the train-window top-tertile threshold (risk_quantile=0.6666666666666666); H=1 threshold 0.0868; H=3 threshold 0.0826.
- Models: twin_tst (RevIN + persistence-residual transformer, v2), persistence (predicts y_{t-1}; the null), mean (train-participant mean), ridge (closed-form on train-standardised features), gru/lstm (small recurrent baselines), dlinear (Zeng et al. 2023 linear probe). 5 seeds (0–4) each; per-participant chronological calibration split.
- Source files fetched via SFTP from /home/faculty/srmist1/neuratwin/research/results/twin_suite on 172.16.0.32 at 2026-11-05T17:03:03+00:00 (remote mtimes: twin_results.json 2026-11-05T16:46:23+00:00, twin_results_abl_sleep.json 2026-11-05T16:46:40+00:00, twin_results_abl_screen_phone_usage.json 2026-11-05T16:47:02+00:00, twin_results_abl_social_activity.json 2026-11-05T16:47:23+00:00, twin_results_abl_target_lags.json 2026-11-05T16:47:45+00:00).
- Local input directory: `C:\Users\AADISH~1\AppData\Local\Temp\twin_suite_fetch_20261105T170301Z`.

## 2.1 Main comparison — horizon H=1 days (windows: train 870 / validation 187 / test 187)

| model | MAE mean±std | RMSE | R² | Spearman | AUROC | F1 | precision | recall | n |
|---|---|---|---|---|---|---|---|---|---|
| twin_tst | 0.3647 ± 0.0179 | 0.4554 ± 0.0224 | 0.6653 ± 0.0338 | 0.7834 ± 0.0104 | 0.860 ± 0.012 | 0.7799 ± 0.0281 | 0.7181 ± 0.0414 | **0.8543 ± 0.0161** | 187 |
| persistence | **0.3202 ± 0.0000** | 0.4429 ± 0.0000 | 0.6840 ± 0.0000 | 0.8007 ± 0.0000 | **0.872 ± 0.000** | **0.8023 ± 0.0000** | **0.7582 ± 0.0000** | 0.8519 ± 0.0000 | 187 |
| ridge | 0.3626 ± 0.0000 | **0.4418 ± 0.0000** | **0.6857 ± 0.0000** | **0.8046 ± 0.0000** | 0.870 ± 0.000 | 0.7771 ± 0.0000 | 0.7234 ± 0.0000 | 0.8395 ± 0.0000 | 187 |
| gru | 0.5874 ± 0.0093 | 0.7461 ± 0.0106 | 0.1033 ± 0.0257 | 0.3972 ± 0.0294 | 0.662 ± 0.024 | 0.5824 ± 0.0316 | 0.5475 ± 0.0255 | 0.6222 ± 0.0396 | 187 |
| lstm | 0.5700 ± 0.0069 | 0.7308 ± 0.0055 | 0.1398 ± 0.0128 | 0.4356 ± 0.0166 | 0.688 ± 0.011 | 0.6093 ± 0.0176 | 0.5704 ± 0.0226 | 0.6543 ± 0.0195 | 187 |
| dlinear | 0.6103 ± 0.0033 | 0.7614 ± 0.0035 | 0.0661 ± 0.0085 | 0.3520 ± 0.0274 | 0.656 ± 0.018 | 0.5996 ± 0.0314 | 0.5479 ± 0.0257 | 0.6667 ± 0.0693 | 187 |
| mean | 0.6392 ± 0.0000 | 0.8325 ± 0.0000 | -0.1163 ± 0.0000 | TBD | 0.500 ± 0.000 | TBD | TBD | 0.0000 ± 0.0000 | 187 |

Bold marks the best model per column (lower is better for MAE/RMSE, higher for the rest); ties are all bolded. ± is the across-seed standard deviation over 5 seeds (0 for the deterministic baselines). TBD = undefined in the artefact (e.g. Spearman of the constant mean predictor).

Rate denominators (mean across seeds of the counts behind AUROC/F1/precision/recall):

| model | n test windows | actual positives | predicted positives | tp | fp | fn |
|---|---|---|---|---|---|---|
| twin_tst | 187 | 81 | 96.6 | 69.2 | 27.4 | 11.8 |
| persistence | 187 | 81 | 91 | 69 | 22 | 12 |
| ridge | 187 | 81 | 94 | 68 | 26 | 13 |
| gru | 187 | 81 | 92 | 50.4 | 41.6 | 30.6 |
| lstm | 187 | 81 | 93 | 53 | 40 | 28 |
| dlinear | 187 | 81 | 98.8 | 54 | 44.8 | 27 |
| mean | 187 | 81 | 0 | 0 | 0 | 81 |

precision is over predicted positives; recall and the F1 denominator are over actual positives; AUROC is over all test windows. The mean baseline predicts zero positives, so its precision/F1 are undefined.

### Does the twin beat persistence? — H=1

- MAE: twin_tst 0.3647 ± 0.0179 vs persistence 0.3202 ± 0.0000 → delta +0.0446 (twin worse (higher MAE)).
- R²: twin_tst 0.6653 ± 0.0338 vs persistence 0.6840 ± 0.0000 → delta -0.0187 (twin worse (lower R²)).

Conclusion: the twin does not beat the persistence null on either metric at H=1.

## 2.2 Main comparison — horizon H=3 days (windows: train 830 / validation 180 / test 176)

| model | MAE mean±std | RMSE | R² | Spearman | AUROC | F1 | precision | recall | n |
|---|---|---|---|---|---|---|---|---|---|
| twin_tst | 0.5631 ± 0.0189 | 0.6997 ± 0.0258 | 0.2213 ± 0.0571 | 0.4888 ± 0.0430 | 0.711 ± 0.027 | 0.6275 ± 0.0543 | 0.5811 ± 0.0305 | 0.6883 ± 0.1055 | 176 |
| persistence | **0.4940 ± 0.0000** | **0.6716 ± 0.0000** | **0.2835 ± 0.0000** | **0.5781 ± 0.0000** | **0.770 ± 0.000** | **0.7030 ± 0.0000** | **0.6591 ± 0.0000** | **0.7532 ± 0.0000** | 176 |
| ridge | 0.5635 ± 0.0000 | 0.7041 ± 0.0000 | 0.2124 ± 0.0000 | 0.5135 ± 0.0000 | 0.733 ± 0.000 | 0.6585 ± 0.0000 | 0.6207 ± 0.0000 | 0.7013 ± 0.0000 | 176 |
| gru | 0.6345 ± 0.0058 | 0.8232 ± 0.0108 | -0.0768 ± 0.0281 | 0.1661 ± 0.0262 | 0.571 ± 0.017 | 0.4928 ± 0.0330 | 0.5124 ± 0.0283 | 0.4753 ± 0.0407 | 176 |
| lstm | 0.6317 ± 0.0062 | 0.8130 ± 0.0076 | -0.0502 ± 0.0196 | 0.1967 ± 0.0365 | 0.597 ± 0.027 | 0.4481 ± 0.1022 | 0.5362 ± 0.0672 | 0.4182 ± 0.1421 | 176 |
| dlinear | 0.6302 ± 0.0070 | 0.8037 ± 0.0084 | -0.0264 ± 0.0215 | 0.2198 ± 0.0464 | 0.601 ± 0.018 | 0.4565 ± 0.0626 | 0.5056 ± 0.0268 | 0.4208 ± 0.0850 | 176 |
| mean | 0.6511 ± 0.0000 | 0.8398 ± 0.0000 | -0.1204 ± 0.0000 | TBD | 0.500 ± 0.000 | TBD | TBD | 0.0000 ± 0.0000 | 176 |

Bold marks the best model per column (lower is better for MAE/RMSE, higher for the rest); ties are all bolded. ± is the across-seed standard deviation over 5 seeds (0 for the deterministic baselines). TBD = undefined in the artefact (e.g. Spearman of the constant mean predictor).

Rate denominators (mean across seeds of the counts behind AUROC/F1/precision/recall):

| model | n test windows | actual positives | predicted positives | tp | fp | fn |
|---|---|---|---|---|---|---|
| twin_tst | 176 | 77 | 91.2 | 53 | 38.2 | 24 |
| persistence | 176 | 77 | 88 | 58 | 30 | 19 |
| ridge | 176 | 77 | 87 | 54 | 33 | 23 |
| gru | 176 | 77 | 71.4 | 36.6 | 34.8 | 40.4 |
| lstm | 176 | 77 | 62.4 | 32.2 | 30.2 | 44.8 |
| dlinear | 176 | 77 | 63.8 | 32.4 | 31.4 | 44.6 |
| mean | 176 | 77 | 0 | 0 | 0 | 77 |

precision is over predicted positives; recall and the F1 denominator are over actual positives; AUROC is over all test windows. The mean baseline predicts zero positives, so its precision/F1 are undefined.

### Does the twin beat persistence? — H=3

- MAE: twin_tst 0.5631 ± 0.0189 vs persistence 0.4940 ± 0.0000 → delta +0.0691 (twin worse (higher MAE)).
- R²: twin_tst 0.2213 ± 0.0571 vs persistence 0.2835 ± 0.0000 → delta -0.0622 (twin worse (lower R²)).

Conclusion: the twin does not beat the persistence null on either metric at H=3.

## 4. Feature ablations (H=1 only; the ablation zeroes the component's feature blocks and retrains all 5 seeds)

Reference ("without ablation") is the main H=1 run above: twin_tst MAE 0.3647 ± 0.0179, R² 0.6653 ± 0.0338. Δ = ablated − main; a positive Δ MAE (negative Δ R²) means the component was load-bearing.

| ablation | twin_tst MAE (ablated) | twin_tst R² (ablated) | Δ MAE vs main | Δ R² vs main |
|---|---|---|---|---|
| sleep (zeroed) | 0.6610 ± 0.0143 | -0.0981 ± 0.0693 | +0.2962 | -0.7634 |
| screen/phone usage (zeroed) | 0.3539 ± 0.0133 | 0.6747 ± 0.0186 | -0.0108 | +0.0095 |
| social/activity (zeroed) | 0.3554 ± 0.0164 | 0.6780 ± 0.0292 | -0.0094 | +0.0128 |
| lagged target (zeroed) | 0.6034 ± 0.0104 | 0.0709 ± 0.0465 | +0.2386 | -0.5944 |

Most load-bearing component: sleep (zeroed) — removing it moves twin_tst MAE from 0.3647 to 0.6610 (Δ +0.2962) and R² from 0.6653 to -0.0981 (Δ -0.7634).
Removing screen/phone usage (zeroed), social/activity (zeroed) did not increase MAE at H=1, i.e. the twin drew no measurable error benefit from those components in this run.

## 5. Cold-start reference (v1 — separate estimand, never pooled)

The v1 cross-participant cold-start single-day formulation (results/forecast_summary.json on the same corpus), quoted from the v1 report:

- 5 seeds; MAE 1.088–1.096; R² −0.052..−0.068; Spearman −0.090..+0.094.
- Gate: 0 errors; provenance: real.
- Note recorded in the v2 JSON provenance: "v1 result (results/forecast_summary.json on the same corpus): R² ≈ −0.05, Spearman ≈ 0. Reported as a separate estimand, never pooled with the personalised numbers."

Interpretation: the v2 cumulative-EWMA personalised formulation unlocked substantial signal (persistence R² +0.68 at H=1) that the v1 cold-start single-day formulation did not have.

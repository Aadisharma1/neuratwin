# Twin-suite results summary (amendment v2 — personalised digital twin)

Generated 2026-11-05T17:23:51+00:00 by `scripts/summarize_twin_results.py` from the JSON artefacts in `C:\Users\AADISH~1\AppData\Local\Temp\twin_suite_fetch_20261105T172345Z` (fetched from the analysis server's `~/neuratwin/research/results/twin_suite/`). All numbers are quoted verbatim from those artefacts; nothing is rounded twice or pooled across estimands.

## 1. Provenance

- Estimand: `personalised_digital_twin` (split: `per_participant_chronological_calibration`) — a DIFFERENT estimand from v1's cold start; reported side by side, never averaged (see §5).
- Corpus fingerprint: `c195c4cb761625d91be63d2bdb13f1f2373c0d5e2900a2ba4af1dea419f49cb8`.
- Records: 1447 participant-day observations.
- Participants: 29 (computed from data/processed/observations.jsonl).
- Target (burnout_index): cumulative EWMA (alpha=0.5) of components: stress_z, sleep_deficit; over 1447 target-days. Component note: "no mood/focus EMA column found; the index uses stress and sleep components only (documented limitation)".
- Risk label (burnout_risk): index above the train-window top-tertile threshold (risk_quantile=0.6666666666666666); H=1 threshold 0.0868; H=3 threshold 0.0826.
- Models: twin_tst (RevIN + persistence-residual transformer, v2), persistence (predicts y_{t-1}; the null), mean (train-participant mean), ridge (closed-form on train-standardised features), gru/lstm (small recurrent baselines), dlinear (Zeng et al. 2023 linear probe). 5 seeds (0–4) each; per-participant chronological calibration split.
- Source files fetched via SFTP from /home/faculty/srmist1/neuratwin/research/results/twin_suite on 172.16.0.32 at 2026-11-05T17:23:48+00:00 (remote mtimes: twin_results.json 2026-11-05T17:10:42+00:00, twin_results_abl_sleep.json 2026-11-05T17:10:57+00:00, twin_results_abl_screen_phone_usage.json 2026-11-05T17:11:18+00:00, twin_results_abl_social_activity.json 2026-11-05T17:11:40+00:00, twin_results_abl_target_lags.json 2026-11-05T17:12:04+00:00).
- Local input directory: `C:\Users\AADISH~1\AppData\Local\Temp\twin_suite_fetch_20261105T172345Z`.

## 2.1 Main comparison — horizon H=1 days (windows: train 870 / validation 187 / test 187)

| model | MAE mean±std | RMSE | R² | Spearman | AUROC | F1 | precision | recall | n |
|---|---|---|---|---|---|---|---|---|---|
| twin_tst | 0.3497 ± 0.0070 | **0.4366 ± 0.0074** | **0.6928 ± 0.0105** | 0.8038 ± 0.0042 | **0.874 ± 0.003** | 0.7889 ± 0.0032 | 0.7144 ± 0.0123 | **0.8815 ± 0.0207** | 187 |
| persistence | **0.3202 ± 0.0000** | 0.4429 ± 0.0000 | 0.6840 ± 0.0000 | 0.8007 ± 0.0000 | 0.872 ± 0.000 | **0.8023 ± 0.0000** | **0.7582 ± 0.0000** | 0.8519 ± 0.0000 | 187 |
| ridge | 0.3566 ± 0.0000 | 0.4406 ± 0.0000 | 0.6872 ± 0.0000 | **0.8084 ± 0.0000** | 0.870 ± 0.000 | 0.7753 ± 0.0000 | 0.7113 ± 0.0000 | 0.8519 ± 0.0000 | 187 |
| gru | 0.5896 ± 0.0048 | 0.7499 ± 0.0051 | 0.0941 ± 0.0124 | 0.4399 ± 0.0215 | 0.696 ± 0.011 | 0.6217 ± 0.0249 | 0.6050 ± 0.0213 | 0.6395 ± 0.0307 | 187 |
| lstm | 0.5865 ± 0.0039 | 0.7516 ± 0.0066 | 0.0899 ± 0.0161 | 0.4194 ± 0.0139 | 0.674 ± 0.006 | 0.5696 ± 0.0159 | 0.5845 ± 0.0176 | 0.5556 ± 0.0151 | 187 |
| dlinear | 0.6218 ± 0.0111 | 0.7832 ± 0.0144 | 0.0117 ± 0.0363 | 0.2758 ± 0.0793 | 0.631 ± 0.027 | 0.4776 ± 0.1027 | 0.5331 ± 0.0400 | 0.4469 ± 0.1493 | 187 |
| mean | 0.6392 ± 0.0000 | 0.8325 ± 0.0000 | -0.1163 ± 0.0000 | TBD | 0.500 ± 0.000 | TBD | TBD | 0.0000 ± 0.0000 | 187 |

Bold marks the best model per column (lower is better for MAE/RMSE, higher for the rest); ties are all bolded. ± is the across-seed standard deviation over 5 seeds (0 for the deterministic baselines). TBD = undefined in the artefact (e.g. Spearman of the constant mean predictor).

Rate denominators (mean across seeds of the counts behind AUROC/F1/precision/recall):

| model | n test windows | actual positives | predicted positives | tp | fp | fn |
|---|---|---|---|---|---|---|
| twin_tst | 187 | 81 | 100 | 71.4 | 28.6 | 9.6 |
| persistence | 187 | 81 | 91 | 69 | 22 | 12 |
| ridge | 187 | 81 | 97 | 69 | 28 | 12 |
| gru | 187 | 81 | 85.6 | 51.8 | 33.8 | 29.2 |
| lstm | 187 | 81 | 77 | 45 | 32 | 36 |
| dlinear | 187 | 81 | 67.4 | 36.2 | 31.2 | 44.8 |
| mean | 187 | 81 | 0 | 0 | 0 | 81 |

precision is over predicted positives; recall and the F1 denominator are over actual positives; AUROC is over all test windows. The mean baseline predicts zero positives, so its precision/F1 are undefined.

### Does the twin beat persistence? — H=1

- MAE: twin_tst 0.3497 ± 0.0070 vs persistence 0.3202 ± 0.0000 → delta +0.0295 (twin worse (higher MAE)).
- R²: twin_tst 0.6928 ± 0.0105 vs persistence 0.6840 ± 0.0000 → delta +0.0088 (twin better (higher R²)).

Conclusion: the verdict is split at H=1: R² favours the twin, MAE favours persistence.

## 2.2 Main comparison — horizon H=3 days (windows: train 830 / validation 180 / test 176)

| model | MAE mean±std | RMSE | R² | Spearman | AUROC | F1 | precision | recall | n |
|---|---|---|---|---|---|---|---|---|---|
| twin_tst | 0.5556 ± 0.0101 | 0.7053 ± 0.0082 | 0.2097 ± 0.0184 | 0.5450 ± 0.0468 | 0.741 ± 0.029 | 0.6458 ± 0.0289 | 0.6364 ± 0.0459 | 0.6571 ± 0.0269 | 176 |
| persistence | **0.4940 ± 0.0000** | **0.6716 ± 0.0000** | **0.2835 ± 0.0000** | **0.5781 ± 0.0000** | **0.770 ± 0.000** | **0.7030 ± 0.0000** | **0.6591 ± 0.0000** | 0.7532 ± 0.0000 | 176 |
| ridge | 0.5574 ± 0.0000 | 0.6927 ± 0.0000 | 0.2378 ± 0.0000 | 0.5616 ± 0.0000 | 0.744 ± 0.000 | 0.6705 ± 0.0000 | 0.5960 ± 0.0000 | **0.7662 ± 0.0000** | 176 |
| gru | 0.6371 ± 0.0054 | 0.8210 ± 0.0063 | -0.0709 ± 0.0164 | 0.1950 ± 0.0824 | 0.590 ± 0.041 | 0.2933 ± 0.1134 | 0.6106 ± 0.1269 | 0.2130 ± 0.1153 | 176 |
| lstm | 0.6404 ± 0.0045 | 0.8245 ± 0.0082 | -0.0801 ± 0.0215 | 0.1791 ± 0.0261 | 0.587 ± 0.028 | 0.3475 ± 0.1680 | 0.5843 ± 0.1457 | 0.2338 ± 0.1918 | 176 |
| dlinear | 0.6445 ± 0.0167 | 0.8227 ± 0.0171 | -0.0756 ± 0.0448 | 0.1155 ± 0.1160 | 0.562 ± 0.045 | 0.3621 ± 0.1223 | 0.4775 ± 0.0678 | 0.3039 ± 0.1364 | 176 |
| mean | 0.6511 ± 0.0000 | 0.8398 ± 0.0000 | -0.1204 ± 0.0000 | TBD | 0.500 ± 0.000 | TBD | TBD | 0.0000 ± 0.0000 | 176 |

Bold marks the best model per column (lower is better for MAE/RMSE, higher for the rest); ties are all bolded. ± is the across-seed standard deviation over 5 seeds (0 for the deterministic baselines). TBD = undefined in the artefact (e.g. Spearman of the constant mean predictor).

Rate denominators (mean across seeds of the counts behind AUROC/F1/precision/recall):

| model | n test windows | actual positives | predicted positives | tp | fp | fn |
|---|---|---|---|---|---|---|
| twin_tst | 176 | 77 | 79.8 | 50.6 | 29.2 | 26.4 |
| persistence | 176 | 77 | 88 | 58 | 30 | 19 |
| ridge | 176 | 77 | 99 | 59 | 40 | 18 |
| gru | 176 | 77 | 29.2 | 16.4 | 12.8 | 60.6 |
| lstm | 176 | 77 | 34.6 | 18 | 16.6 | 59 |
| dlinear | 176 | 77 | 47.8 | 23.4 | 24.4 | 53.6 |
| mean | 176 | 77 | 0 | 0 | 0 | 77 |

precision is over predicted positives; recall and the F1 denominator are over actual positives; AUROC is over all test windows. The mean baseline predicts zero positives, so its precision/F1 are undefined.

### Does the twin beat persistence? — H=3

- MAE: twin_tst 0.5556 ± 0.0101 vs persistence 0.4940 ± 0.0000 → delta +0.0616 (twin worse (higher MAE)).
- R²: twin_tst 0.2097 ± 0.0184 vs persistence 0.2835 ± 0.0000 → delta -0.0737 (twin worse (lower R²)).

Conclusion: the twin does not beat the persistence null on either metric at H=3.

## 4. Feature ablations (H=1 only; the ablation zeroes the component's feature blocks and retrains all 5 seeds)

Reference ("without ablation") is the main H=1 run above: twin_tst MAE 0.3497 ± 0.0070, R² 0.6928 ± 0.0105. Δ = ablated − main; a positive Δ MAE (negative Δ R²) means the component was load-bearing.

| ablation | twin_tst MAE (ablated) | twin_tst R² (ablated) | Δ MAE vs main | Δ R² vs main |
|---|---|---|---|---|
| sleep (zeroed) | 0.3510 ± 0.0027 | 0.6950 ± 0.0037 | +0.0013 | +0.0021 |
| screen/phone usage (zeroed) | 0.3480 ± 0.0024 | 0.6967 ± 0.0052 | -0.0017 | +0.0039 |
| social/activity (zeroed) | 0.3526 ± 0.0077 | 0.6874 ± 0.0144 | +0.0029 | -0.0054 |
| lagged target (zeroed) | 0.5812 ± 0.0081 | 0.1252 ± 0.0382 | +0.2315 | -0.5677 |

Most load-bearing component: lagged target (zeroed) — removing it moves twin_tst MAE from 0.3497 to 0.5812 (Δ +0.2315) and R² from 0.6928 to 0.1252 (Δ -0.5677).
Removing screen/phone usage (zeroed) did not increase MAE at H=1, i.e. the twin drew no measurable error benefit from those components in this run.

## 5. Cold-start reference (v1 — separate estimand, never pooled)

The v1 cross-participant cold-start single-day formulation (results/forecast_summary.json on the same corpus), quoted from the v1 report:

- 5 seeds; MAE 1.088–1.096; R² −0.052..−0.068; Spearman −0.090..+0.094.
- Gate: 0 errors; provenance: real.
- Note recorded in the v2 JSON provenance: "v1 result (results/forecast_summary.json on the same corpus): R² ≈ −0.05, Spearman ≈ 0. Reported as a separate estimand, never pooled with the personalised numbers."

Interpretation: the v2 cumulative-EWMA personalised formulation unlocked substantial signal (persistence R² +0.68 at H=1) that the v1 cold-start single-day formulation did not have.

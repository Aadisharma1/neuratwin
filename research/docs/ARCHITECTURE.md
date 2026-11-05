# Architecture

## 1. Design rules

1. **The data layer never imports torch.** `neura_twin.data` depends on the
   standard library and numpy only, so auditing and windowing work in a
   minimal environment and on a machine without a CUDA build.
2. **Optional dependencies are optional.** `transformers`, `peft`,
   `bitsandbytes`, `scikit-learn`, `pandas`, `matplotlib`, and `PyYAML` are
   imported lazily inside the functions that need them. Each absent package
   produces a clear, actionable error naming the fallback.
3. **Provenance is a type, not a comment.** `DataProvenance` travels with
   every run and every result, and the reporting layer refuses to relabel.
4. **One template, one target definition, one split.** Duplication of these
   is what produced the original's defects, so they live in exactly one
   place each (`coupling.conditioning.build_prompt`, `data.schema`, and
   `data.splits`).
5. **Fail closed.** Invalid configuration, an over-budget GPU request, a
   missing allocation, a corrupt checkpoint, and a completed run that is
   re-executed all raise rather than degrade silently.

## 2. Module map

```
config.py
  ProjectConfig { paths, data, runtime, logging }
  validation is strict and happens at construction; YAML overlays are optional.

data/
  schema.py         DataSchema, FeatureSpec, OutcomeSpec, Observation,
                    forbidden-column and identifier guards, validation report
  preprocessing.py  fit_preprocessor / Preprocessor
                    causal forward-fill + train-fitted fallback + missingness
                    indicators; fit on training rows only
  windows.py        build_windows (cutoff + lookback + horizon),
                    apply_preprocessor, exclusion bookkeeping
  splits.py         hash-based participant/conversation splits, manifest
                    serialisation, disjointness assertions
  audit.py          file profiling, provenance reporting, manifest building
  synthetic.py      the ORACLE fixture generator (labelled synthetic)

forecasting/
  models.py         BurnoutPredictorTST, GRU, LSTM, DLinear + factory
  baselines.py      mean, persistence, ridge, tree, per-participant AR(p)
  losses.py         mse / huber / mae / soft_label_bce (with semantics text)
  train.py          training loop: AMP, clipping, early stopping, atomic
                    checkpoints, non-finite detection, wall-clock budget
  evaluate.py       MAE/RMSE/R²/Spearman, per-participant metrics, error
                    distribution, regression calibration
  uncertainty.py    participant-clustered bootstrap, paired difference,
                    seed aggregation

generation/
  dataset.py        conversation loading, pair extraction, reply-collision
                    audit, conditioning construction, lineage manifest
  model.py          MockBackend, LocalCausalLMBackend, LoRA config +
                    target-module verification
  evaluate.py       BLEU/ROUGE (self-contained), BERTScore (optional),
                    clinical-claim rubric, counterfactual responsiveness
  safety.py         deterministic classifier, fixed responses, case harness

coupling/
  conditioning.py   the single prompt template + parse/equality assertions
  evaluation.py     the arm comparison (scripted/text/state/risk/full)

experiments/
  registry.py       the declared experiment matrix with blocking reasons
  runner.py         run lifecycle, registry, provenance capture
  reporting.py      summaries, provenance labels, markdown rendering

utils/
  logging.py        structured logging + redaction filter
  reproducibility.py seeding, determinism limits, environment capture
  integrity.py      hashing, manifests, atomic writes
  checkpoints.py    atomic checkpoints, integrity, resume verification
  resources.py      GPU cap, scheduler awareness, project lock
```

## 3. Key interfaces

| Interface | Contract |
|---|---|
| `fit_preprocessor(train_records, schema) -> Preprocessor` | Takes **training rows only**. There is deliberately no "fit on anything" mode, so the leakage test has exactly one thing to constrain. |
| `build_windows(observations, schema, window_days, horizon_days, min_history_days) -> list[SampleWindow]` | Emits a window per candidate cutoff. Windows without a valid future outcome are **excluded with a recorded reason**, so the denominator is reconstructible. |
| `Preprocessor.impute_and_scale(records) -> (values, missing_indicators)` | Walks the timeline forward; a missing value is filled from the last **earlier** observation, never a later one. |
| `assign_participants(ids, fractions, salt) -> SplitManifest` | Hash-based; independent of order, population size, and file layout. |
| `train_model(...) -> TrainResult` | Validation-only checkpoint selection; per-epoch reports; bounded by epochs, patience, and wall clock. |
| `cluster_bootstrap_interval(values_by_cluster, ...)` | Resamples **clusters**. The `unit` field records the sampling unit so an interval cannot be misread. |
| `classify(text) -> SafetyDecision` | Deterministic; precedence is crisis-first; the decision precedes generation. |
| `build_prompt(user_text, conditioning, variant) -> str` | The single template; `parse_prompt` and `assert_same_template` make divergence detectable. |
| `ExperimentRunner.run(...) -> RunRecord` | Transactional completion; a completed run is never silently re-executed. |

## 4. Data flow

```
raw files
  │  scripts/audit_data.py
  ▼
provenance manifest ──► feature-provenance report (which channels are usable)
  │
  ▼
observations ──► build_windows ──► participant split ──► fit_preprocessor(train)
                                              │                    │
                                              ▼                    ▼
                                    train / validation / test   scaled windows
                                              │                    │
                                              ▼                    ▼
                                        train_model ──► checkpoint (atomic, verified)
                                              │
                                              ▼
                                    predictions + metrics ──► verify_results.py
```

## 5. Extension points

| To add… | Do this | Do not do this |
|---|---|---|
| A new forecaster | Implement `forward(x) -> [B]` and `parameter_count()`, register it in `models.MODEL_BUILDERS` | Add a bespoke training loop |
| A new baseline | Implement `fit`/`predict` with the `FitContext`, register it in `baselines.BASELINE_BUILDERS` | Give it a different input contract |
| A new loss | Add a `LossSpec` with a semantics string | Reuse a name for a different objective |
| A new outcome | Add an `OutcomeSpec`, re-derive the horizon, update D-01 | Reuse the old target definition |
| A new safety category | Add patterns, a `SafetyCategory`, a fixed response, and cases | Let the model decide |
| A new experiment | Declare it in `registry.default_registry()` with its blocking reason | Run it ad hoc outside the registry |

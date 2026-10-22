# Data Dictionary

Field definitions for the observation record and the derived structures.
Provenance status per channel is in `docs/DATA_PROVENANCE.md`.

## 1. Observation record (one participant-day)

| Field | Type | Units | Range | Notes |
|---|---|---|---|---|
| `participant_id` | string | — | non-empty | Never a model input. Used for grouping and splitting. |
| `timestamp` | date | calendar day | — | Interpreted in the dataset's own local calendar; the schema stores a date, not a zone-aware instant, because the underlying streams are daily aggregates. |
| `hydration` | float \| null | self-report 1–10 | 1.0–10.0 | `null` = not reported. Provenance unverified. |
| `screen_time` | float \| null | self-report 1–10 | 1.0–10.0 | Higher = more screen exposure. |
| `focus` | float \| null | self-report 1–10 | 1.0–10.0 | Derived upstream (attention/usage proxy). |
| `mood` | float \| null | self-report 1–10 | 1.0–10.0 | |
| `sleep` | float \| null | self-report 1–10 | 1.0–10.0 | Sleep **quality**, not duration. |
| `relaxation` | float \| null | self-report 1–10 | 1.0–10.0 | A proxy for relaxation, not a direct measure. |
| `physical_activity` | bool \| null | binary | {true, false} | Deliberate exercise. Encoded as 0/1; z-scored on its own scale in the target function. |
| `outcome_value` | float \| null | instrument points | per instrument | The prediction target. `null` = no assessment at this timestamp. |
| `outcome_timestamp` | date \| null | calendar day | — | When the outcome was **measured**. Must be ≥ the observation timestamp. |
| `cohort` | string \| null | — | — | Coarse grouping label for subgroup analysis. |
| `source` | string \| null | — | — | Which extract the row came from. |

**Missingness representation.** `null` in a channel means "not observed";
`Observation.missing` names channels that are absent even when a value is
present. The two are distinct: a missing *channel* is not the same as a
missing *day*, and neither is the same as an observed value of zero.

## 2. Derived structures

| Structure | Shape | Meaning |
|---|---|---|
| `SampleWindow.values` | `[W=14, F=7]` | Raw channel values, oldest → newest. Days without a record are all-missing rows, so the temporal grid is regular. |
| `SampleWindow.missing` | `[W=14, F=7]` | 1.0 where the cell is imputed. Aligned 1:1 with `values`. |
| `SampleWindow.target` | scalar \| null | The future outcome, or `None` when none exists within the horizon. |
| `SampleWindow.n_observed_days` | int | Days in the window with at least one observed channel. Compared against `min_history_days`. |
| `SampleWindow.excluded` | bool | Windows that fail the history or outcome requirement. |
| `SampleWindow.exclusion_reason` | string \| null | Why it was excluded — the denominator audit trail. |
| Scaled window | `[W, F]` in [0, 1] | Min-max scaled with **training** statistics. Binary channels stay 0/1. |

## 3. Splits

| Structure | Meaning |
|---|---|
| `SplitManifest.assignment` | identifier → `train` / `validation` / `test` |
| `SplitManifest.salt` | Recorded so the split is reproducible. |
| `SplitManifest.fingerprint` | SHA-256 over the kind, salt, fractions, and assignment. Recorded in every run manifest and re-verified before evaluation. |

## 4. Run artefacts

| Artefact | Contents |
|---|---|
| `results/<run_id>.manifest.json` | The run record plus a content hash and the completion checklist. |
| `results/<run_id>/run_context.env` | GPUs, offline mode, command, start/end, exit status. |
| `results/<run_id>/predictions.json` | One row per evaluation window: target, prediction, participant id. |
| `results/<run_id>/metrics.json` | The metric file, recomputed independently by the verifier. |
| `results/<run_id>/split_manifest.json` | The exact split used, with its fingerprint. |
| `checkpoints/best.pt` | The validation-selected checkpoint, with a full resume state. |
| `checkpoints/checkpoint_latest.pt` | The most recent periodic checkpoint. |
| `results/smoke/smoke_summary.json` | The CPU smoke test's summary, labelled synthetic. |

## 5. Units of analysis

| Level | Used for |
|---|---|
| Participant | Splitting; clustering for uncertainty; per-participant metrics; the primary estimand (E1). |
| Participant-day (observation) | The raw record. |
| Window | The supervised example; the unit of the secondary estimand (E2). |
| Conversation | Splitting and lineage for the generation experiments. |
| Example | A (context, response) pair, possibly conditioned. |
| Scenario | A case in the coupling comparison or the safety harness. |

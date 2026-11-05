"""The forecasting experiment suite: data → windows → train → evaluate.

This is the executable form of ``docs/EXPERIMENT_PROTOCOL.md`` §4. It
exists so the runbook's command is real rather than aspirational.

Data contract
-------------
Observations are read from a JSON Lines file (one record per participant-day)
with the fields defined in ``docs/DATA_DICTIONARY.md``:

    {"participant_id": "...", "timestamp": "2026-01-01",
     "hydration": 5.0, "screen_time": 7.0, "focus": 4.0, "mood": 5.0,
     "sleep": 6.0, "relaxation": 5.0, "physical_activity": false,
     "outcome_value": 4.0, "outcome_timestamp": "2026-01-15"}

The **validation** partition drives early stopping and checkpoint
selection; the **test** partition is touched exactly once, at the end.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from neura_twin.data.preprocessing import fit_preprocessor
from neura_twin.data.schema import (
    DataSchema,
    Observation,
    SchemaError,
    default_behavioural_schema,
    to_observation,
)
from neura_twin.data.splits import assign_participants, save_split_manifest
from neura_twin.data.windows import apply_preprocessor, build_windows, usable_windows
from neura_twin.experiments.provenance_gate import (
    ExecutionMode,
    ProvenanceGate,
    ProvenanceGateError,
)
from neura_twin.experiments.registry import DataProvenance
from neura_twin.forecasting.evaluate import evaluate_predictions, prediction_table
from neura_twin.forecasting.models import ModelConfig, build_model
from neura_twin.forecasting.train import TrainConfig, train_model
from neura_twin.utils.integrity import hash_json, write_json_atomic
from neura_twin.utils.logging import get_logger

LOGGER = get_logger("experiments.forecast")


class SuiteError(RuntimeError):
    """Raised when the suite cannot run (usually: no data)."""


@dataclass
class SuitePaths:
    """Where the suite reads its inputs and writes its outputs."""

    observations: Path
    results_dir: Path
    split_manifest: Path
    checkpoints: Path

    @staticmethod
    def default(root: Path) -> "SuitePaths":
        return SuitePaths(
            observations=root / "data" / "processed" / "observations.jsonl",
            results_dir=root / "results",
            split_manifest=root / "data" / "manifests" / "split_manifest.json",
            checkpoints=root / "checkpoints",
        )


def load_observations(path: Path, schema: DataSchema) -> list[Observation]:
    """Load and validate observations from a JSON Lines file."""
    if not path.exists():
        raise SuiteError(
            f"no observations file at {path}. The forecasting suite requires "
            "authorised data; place it at that path (see docs/DATA_PROVENANCE.md) "
            "or use `python scripts/run_cpu_smoke.py` for a fixture-based "
            "pipeline check."
        )
    observations: list[Observation] = []
    errors: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"line {line_number}: malformed JSON ({exc})")
                continue
            try:
                observations.append(to_observation(record, schema))
            except SchemaError as exc:
                errors.append(f"line {line_number}: {exc}")
    if errors:
        raise SuiteError(
            f"{len(errors)} record(s) in {path} could not be parsed; first: {errors[0]}"
        )
    if not observations:
        raise SuiteError(f"{path} contains no usable observations")
    return observations


def run_forecasting_suite(
    *,
    experiment: str,
    seeds: Sequence[int],
    paths: SuitePaths,
    model_name: str = "tst",
    epochs: int = 30,
    batch_size: int = 256,
    device: str = "cpu",
    provenance: str = DataProvenance.REAL.value,
    schema: DataSchema | None = None,
    mode: ExecutionMode = ExecutionMode.PRIMARY_REAL_DATA,
    manifest: Any = None,
    split_manifest: Any = None,
    expected_dataset_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Run the forecasting experiment for one model across several seeds.

    The provenance gate is evaluated first. A suite that is not licensed
    raises :class:`ProvenanceGateError` before any training begins.
    """
    import numpy as np

    schema = schema or default_behavioural_schema()

    # The gate runs before the data is even read, so a run that cannot be
    # licensed never touches the dataset.
    gate = ProvenanceGate(
        mode,
        schema=schema,
        manifest=manifest,
        split_manifest=split_manifest,
        expected_dataset_fingerprint=expected_dataset_fingerprint,
    )
    gate_report = gate.require()

    observations = load_observations(paths.observations, schema)
    LOGGER.info("loaded %d observations", len(observations))

    windows = build_windows(
        observations, schema, window_days=14, horizon_days=14, min_history_days=10
    )
    usable = usable_windows(windows)
    if not usable:
        raise SuiteError(
            "no usable windows: every candidate cutoff was excluded (insufficient "
            "history or no future outcome). See the exclusion summary in the "
            "audit output."
        )

    manifest = assign_participants(
        {o.participant_id for o in observations},
        {"train": 0.70, "validation": 0.10, "test": 0.20},
        salt="neura_twin_research/v1",
    )
    save_split_manifest(paths.split_manifest, manifest)

    train_records = [
        o for o in observations if manifest.partition_of(o.participant_id) == "train"
    ]
    preprocessor = fit_preprocessor(train_records, schema)
    scaled = apply_preprocessor(usable, preprocessor)

    partitions = {
        name: [
            w for w in scaled if manifest.partition_of(w.participant_id) == name
        ]
        for name in ("train", "validation", "test")
    }
    for name, subset in partitions.items():
        if not subset:
            raise SuiteError(
                f"the {name} partition is empty; the dataset is too small for a "
                "70/10/20 participant split"
            )

    def arrays(subset):
        x = np.asarray([w.values for w in subset], dtype="float32")
        y = np.asarray([float(w.target) for w in subset], dtype="float32")
        participants = [w.participant_id for w in subset]
        return x, y, participants

    # The input width follows the schema: a dataset with a different
    # channel count must build a model with that width, or the first
    # forward pass would raise a shape error far from the cause.
    n_features = len(schema.feature_names)
    x_train, y_train, _ = arrays(partitions["train"])
    x_val, y_val, _ = arrays(partitions["validation"])
    x_test, y_test, p_test = arrays(partitions["test"])

    results: list[dict[str, Any]] = []
    for seed in seeds:
        run_id = f"{experiment}_s{seed}"
        output_dir = paths.checkpoints / run_id
        model = build_model(model_name, ModelConfig(feature_dim=n_features))
        result = train_model(
            model,
            x_train,
            y_train,
            # The VALIDATION partition selects the checkpoint. The test
            # partition is never used for model selection.
            x_val,
            y_val,
            TrainConfig(
                epochs=epochs,
                batch_size=batch_size,
                seed=seed,
                selection_metric="mae",
            ),
            run_id=run_id,
            output_dir=output_dir,
            config_hash="",
            split_fingerprint=manifest.fingerprint,
            device=device,
        )
        predictions = _predict_from_checkpoint(output_dir / "best.pt", x_test, device)
        evaluated = evaluate_predictions(
            list(y_test),
            predictions,
            p_test,
            outcome_events=[
                (w.participant_id, w.target_timestamp) for w in partitions["test"]
            ],
        )
        predictions_path = paths.results_dir / run_id / "predictions.json"
        write_json_atomic(
            predictions_path,
            {"predictions": prediction_table(list(y_test), predictions, p_test)},
        )
        metrics_path = paths.results_dir / run_id / "metrics.json"
        write_json_atomic(
            metrics_path,
            {
                "metrics": evaluated.metrics,
                "n_samples": evaluated.n_samples,
                "n_participants": evaluated.n_participants,
                "n_outcome_events": evaluated.n_outcome_events,
                "window_reuse_factor": evaluated.window_reuse_factor,
                "best_epoch": result.best_epoch,
                "provenance": provenance,
                "split_fingerprint": manifest.fingerprint,
                "seed": seed,
            },
        )
        # The run manifest is what `neura_twin.cli verify` checks later: a
        # hashed record of what this run was, so a post-hoc edit of the
        # metrics or the prediction table is detectable.
        run_record = {
            "run_id": run_id,
            "experiment": experiment,
            "model": model_name,
            "seed": seed,
            "mode": mode.value,
            "provenance": provenance,
            "n_test_samples": evaluated.n_samples,
            "n_participants": evaluated.n_participants,
            "metrics": evaluated.metrics,
            "split_manifest": str(paths.split_manifest),
            "split_fingerprint": manifest.fingerprint,
            "dataset_fingerprint": (
                gate_report.dataset_fingerprint if gate_report else None
            ),
            "artifacts": {
                "predictions": str(predictions_path),
                "metrics": str(metrics_path),
                "checkpoint": str(output_dir / "best.pt"),
            },
        }
        checkpoint_exists = (output_dir / "best.pt").exists()
        write_json_atomic(
            paths.results_dir / run_id / f"{run_id}.manifest.json",
            {
                "run": run_record,
                "manifest_hash": hash_json(run_record),
                "completion_checklist": {
                    # Rule-driven termination: ran to the epoch budget, or
                    # stopped by the patience rule. A runtime kill is not.
                    "training_terminated_by_stopping_rule": (
                        result.stop_reason == "completed" or result.stopped_early
                    ),
                    "checkpoint_validated": checkpoint_exists,
                    "predictions_saved": True,
                    "metrics_saved": True,
                },
            },
        )
        results.append(
            {
                "run_id": run_id,
                "seed": seed,
                "status": result.stop_reason,
                "stopped_early": result.stopped_early,
                "metrics": evaluated.metrics,
                "n_participants": evaluated.n_participants,
                "best_epoch": result.best_epoch,
                "predictions": str(predictions_path),
                "metrics_file": str(metrics_path),
            }
        )
        LOGGER.info("%s seed %d: %s", experiment, seed, evaluated.metrics)

    return {
        "experiment": experiment,
        "model": model_name,
        "mode": mode.value,
        "gate": gate_report.to_dict(),
        "seeds": list(seeds),
        "n_train_windows": len(partitions["train"]),
        "n_val_windows": len(partitions["validation"]),
        "n_test_windows": len(partitions["test"]),
        "split_fingerprint": manifest.fingerprint,
        "provenance": provenance,
        "runs": results,
    }


def _predict_from_checkpoint(
    checkpoint_path: Path, x_test: Any, device: str
) -> list[float]:
    """Predict with the validation-selected checkpoint, not the last model."""
    import torch

    from neura_twin.forecasting.models import load_tst_checkpoint

    if checkpoint_path.exists():
        model = load_tst_checkpoint(checkpoint_path, device=device)
    else:
        raise SuiteError(
            f"no checkpoint at {checkpoint_path}; the run produced no "
            "validation-selected model"
        )
    model.eval()
    # Inference happens on the checkpoint's device: the model was moved
    # to `device` on load, so the batches must move with it (a CPU numpy
    # window matrix silently breaks a CUDA model with a device mismatch).
    infer_device = next(model.parameters()).device
    predictions: list[float] = []
    with torch.no_grad():
        for start in range(0, len(x_test), 256):
            batch = torch.as_tensor(
                x_test[start : start + 256], dtype=torch.float32
            ).to(infer_device)
            predictions.extend(model(batch).tolist())
    return predictions

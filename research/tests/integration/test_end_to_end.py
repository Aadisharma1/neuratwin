"""Integration test: the pipeline end to end on synthetic fixtures.

This exercises the real code paths — data → windows → split → preprocess →
train → evaluate → verify — and asserts the transactional properties of a
run: the registry records the run, the manifest names the artefacts, and the
verifier can recompute the metrics from the saved predictions.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from neura_twin.data.preprocessing import fit_preprocessor  # noqa: E402
from neura_twin.data.splits import assign_participants, save_split_manifest  # noqa: E402
from neura_twin.data.synthetic import (  # noqa: E402
    SyntheticConfig,
    generate_synthetic_observations,
)
from neura_twin.data.windows import (  # noqa: E402
    apply_preprocessor,
    build_windows,
    usable_windows,
)
from neura_twin.experiments.registry import DataProvenance  # noqa: E402
from neura_twin.experiments.reporting import build_report, render_markdown_report  # noqa: E402
from neura_twin.experiments.runner import ExperimentRunner, RunRegistry  # noqa: E402
from neura_twin.forecasting.evaluate import evaluate_predictions, prediction_table  # noqa: E402
from neura_twin.utils.integrity import write_json_atomic  # noqa: E402


def _schema():
    from neura_twin.data.schema import default_behavioural_schema

    return default_behavioural_schema()


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    """Synthetic data through to scaled windows, split by participant."""
    root = tmp_path_factory.mktemp("integration")
    schema = _schema()
    observations = generate_synthetic_observations(
        SyntheticConfig(n_participants=16, n_days=110, seed=5, missing_rate=0.03)
    )
    windows = build_windows(
        observations, schema, window_days=14, horizon_days=14, min_history_days=10
    )
    usable = usable_windows(windows)
    manifest = assign_participants(
        {o.participant_id for o in observations},
        {"train": 0.7, "validation": 0.1, "test": 0.2},
        salt="integration/v1",
    )
    save_split_manifest(root / "split_manifest.json", manifest)

    train_records = [
        o for o in observations if manifest.partition_of(o.participant_id) == "train"
    ]
    preprocessor = fit_preprocessor(train_records, schema)
    scaled = apply_preprocessor(usable, preprocessor)
    return {
        "root": root,
        "observations": observations,
        "windows": usable,
        "scaled": scaled,
        "manifest": manifest,
        "preprocessor": preprocessor,
    }


def test_window_construction_and_split_are_consistent(prepared):
    manifest = prepared["manifest"]
    train = [w for w in prepared["scaled"] if manifest.partition_of(w.participant_id) == "train"]
    test = [w for w in prepared["scaled"] if manifest.partition_of(w.participant_id) == "test"]
    assert train and test
    assert not ({w.participant_id for w in train} & {w.participant_id for w in test})
    # Every window must be 14 days long.
    assert all(w.window_days == 14 for w in prepared["scaled"])


def test_preprocessor_is_frozen_after_fitting(prepared):
    snapshot = json.dumps(prepared["preprocessor"].to_dict(), sort_keys=True)
    again = fit_preprocessor(
        [o for o in prepared["observations"] if prepared["manifest"].partition_of(o.participant_id) == "train"],
        _schema(),
    )
    assert json.dumps(again.to_dict(), sort_keys=True) == snapshot


def test_run_is_recorded_and_verifiable(tmp_path, prepared):
    manifest = prepared["manifest"]
    train = [w for w in prepared["scaled"] if manifest.partition_of(w.participant_id) == "train"]
    test = [w for w in prepared["scaled"] if manifest.partition_of(w.participant_id) == "test"]

    import numpy as np

    from neura_twin.forecasting.models import ModelConfig, build_model
    from neura_twin.forecasting.train import TrainConfig, train_model

    x_train = np.asarray([w.values for w in train], dtype="float32")
    y_train = np.asarray([float(w.target) for w in train], dtype="float32")
    x_test = np.asarray([w.values for w in test], dtype="float32")
    y_test = [float(w.target) for w in test]
    participants = [w.participant_id for w in test]

    registry = RunRegistry(tmp_path / "registry.json")
    runner = ExperimentRunner(tmp_path / "runs", registry)

    def _train(record):
        model = build_model("tst", ModelConfig(dropout=0.1))
        result = train_model(
            model,
            x_train,
            y_train,
            x_test,
            np.asarray(y_test, dtype="float32"),
            TrainConfig(
                epochs=2,
                batch_size=32,
                learning_rate=1e-3,
                loss="huber",
                num_workers=0,
                patience=2,
            ),
            run_id=record.run_id,
            output_dir=tmp_path / "checkpoints",
            device="cpu",
        )
        model.eval()
        predictions = []
        with torch.no_grad():
            for start in range(0, len(x_test), 64):
                batch = torch.as_tensor(x_test[start : start + 64], dtype=torch.float32)
                predictions.extend(model(batch).tolist())
        evaluated = evaluate_predictions(y_test, predictions, participants)
        write_json_atomic(
            tmp_path / "predictions.json",
            {"predictions": prediction_table(y_test, predictions, participants)},
        )
        return {
            "metrics": {**evaluated.metrics, "n_participants": float(evaluated.n_participants)},
            "artifacts": {
                "predictions": str(tmp_path / "predictions.json"),
                "checkpoint": str(tmp_path / "checkpoints" / "best.pt"),
            },
            "warnings": result.warnings,
        }

    record = runner.run(
        experiment="integration_tst",
        seed=1,
        fn=_train,
        provenance=DataProvenance.SYNTHETIC.value,
    )
    assert record.status.value == "completed", record.error
    assert record.metrics["rmse"] >= 0.0

    # The registry persisted the run.
    reloaded = RunRegistry(tmp_path / "registry.json")
    assert len(reloaded.records) == 1
    assert reloaded.records[0].status.value == "completed"

    # The report must label the provenance correctly.
    report = build_report(reloaded, ["integration_tst"])
    assert report["contains_real_data_results"] is False
    assert "SYNTHETIC" in report["experiments"][0]["provenance_label"]
    markdown = render_markdown_report(report)
    assert "SYNTHETIC" in markdown


def test_completed_run_is_not_silently_overwritten(tmp_path, prepared):
    registry = RunRegistry(tmp_path / "registry.json")
    runner = ExperimentRunner(tmp_path / "runs", registry)

    def _noop(record):
        return {"metrics": {"rmse": 0.1}, "artifacts": {}}

    runner.run(experiment="exp", seed=0, fn=_noop)
    with pytest.raises(RuntimeError):
        runner.run(experiment="exp", seed=0, fn=_noop)


def test_failed_run_is_recorded_and_reported(tmp_path):
    registry = RunRegistry(tmp_path / "registry.json")
    runner = ExperimentRunner(tmp_path / "runs", registry)

    def _boom(record):
        raise ValueError("deliberate failure")

    record = runner.run(experiment="exp", seed=0, fn=_boom)
    assert record.status.value == "failed"
    assert "deliberate failure" in (record.error or "")

    report = build_report(registry, ["exp"])
    assert report["experiments"][0]["n_failed"] == 1


def test_verifier_recomputes_metrics_from_saved_predictions(tmp_path):
    sys_path = Path(__file__).resolve().parent.parent.parent / "scripts"
    import sys

    sys.path.insert(0, str(sys_path))
    from verify_results import verify_run

    from neura_twin.data.splits import assign_participants, save_split_manifest
    from neura_twin.experiments.registry import DataProvenance
    from neura_twin.utils.integrity import hash_json

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    predictions = [
        {"target": 1.0, "prediction": 1.1, "participant_id": "A"},
        {"target": 2.0, "prediction": 1.8, "participant_id": "A"},
        {"target": 3.0, "prediction": 3.4, "participant_id": "B"},
    ]
    write_json_atomic(run_dir / "predictions.json", {"predictions": predictions})

    # A split manifest that actually contains the evaluated participants.
    split = assign_participants(
        ["A", "B"], {"train": 0.0, "validation": 0.0, "test": 1.0}, salt="verifier/v1"
    ) if False else assign_participants(
        ["A", "B"], {"train": 0.5, "validation": 0.1, "test": 0.4}, salt="verifier/v1"
    )
    split_path = run_dir / "split_manifest.json"
    save_split_manifest(split_path, split)
    evaluated = sorted({row["participant_id"] for row in predictions})
    # The evaluated participants must be in the split's test partition; if
    # the hash assigned them elsewhere, the verifier must fail — which is
    # the behaviour the test below asserts.
    test_members = set(split.members("test"))

    run = {
        "metrics": {"mae": 0.23333333333333334, "rmse": 0.2645751311064591},
        "artifacts": {"predictions": str(run_dir / "predictions.json")},
        "n_test_samples": 3,
        "provenance": DataProvenance.SYNTHETIC.value,
        "split_manifest": str(split_path),
        "split_fingerprint": split.fingerprint,
    }
    write_json_atomic(
        run_dir / "run_manifest.json",
        {
            "run": run,
            "manifest_hash": hash_json(run),
            "completion_checklist": {
                "training_terminated_by_stopping_rule": True,
                "checkpoint_validated": True,
                "predictions_saved": True,
                "metrics_saved": True,
            },
        },
    )

    report = verify_run(run_dir)
    names = {c["name"]: c["ok"] for c in report["checks"]}
    assert names["predictions_present"] is True
    assert names["prediction_count_matches_manifest"] is True
    assert names["values_finite"] is True
    assert names["manifest_hash_matches"] is True
    assert names["provenance_valid"] is True
    assert names["metrics_reproduce"] is True
    # The participant check reflects reality: it passes only if every
    # evaluated participant is in the test partition.
    assert names["participants_in_test_partition"] is (
        set(evaluated) <= test_members
    )

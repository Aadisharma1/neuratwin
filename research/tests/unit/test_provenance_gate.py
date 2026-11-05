"""Tests for the authoritative provenance gate (O-01).

The gate is the control that decides whether an experiment may run. These
tests are therefore adversarial in both directions:

* **negative** — every way a primary or final run must be refused;
* **positive** — the legitimate fixture and synthetic paths must remain
  runnable, so the gate cannot be satisfied by refusing everything.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from neura_twin.data.provenance import (
    DatasetKind,
    DatasetProvenance,
    FeatureProvenance,
    load_provenance_manifest,
    save_provenance_manifest,
)
from neura_twin.data.schema import (
    DataSchema,
    FeatureKind,
    FeatureSpec,
    OutcomeSpec,
)
from neura_twin.data.splits import assign_participants
from neura_twin.experiments.provenance_gate import (
    ExecutionMode,
    ProvenanceGate,
    ProvenanceGateError,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
def _schema(*, future_outcome: bool = True) -> DataSchema:
    return DataSchema(
        features=(
            FeatureSpec("hydration", minimum=1.0, maximum=10.0),
            FeatureSpec("sleep", minimum=1.0, maximum=10.0),
        ),
        outcome=OutcomeSpec(
            name="phq4_total",
            instrument="PHQ-4",
            minimum=0.0,
            maximum=12.0,
            min_horizon_days=7 if future_outcome else 0,
            independently_measured=future_outcome,
        ),
    )


def _manifest(
    *,
    kind: str = DatasetKind.REAL,
    verified: bool = True,
    features: tuple[str, ...] = ("hydration", "sleep"),
    fingerprint: str = "abc123",
    schema_version: str = "1.0.0",
    outcome: str | None = "phq4_total",
) -> DatasetProvenance:
    return DatasetProvenance(
        dataset_id="globem-local",
        dataset_version="2026-01",
        kind=kind,
        fingerprint=fingerprint,
        schema_version=schema_version,
        features={
            name: FeatureProvenance(
                name=name,
                source_file="data/raw/2022/participants.csv",
                source_column=name,
                units="self_report_1_10",
                documented=True,
                verified=verified,
            )
            for name in features
        },
        outcome_name=outcome,
        outcome_instrument="PHQ-4" if outcome else None,
        licence="internal research use",
    )


def _split():
    return assign_participants(
        [f"P{i:03d}" for i in range(20)],
        {"train": 0.7, "validation": 0.1, "test": 0.2},
        salt="gate/v1",
    )


# ---------------------------------------------------------------------------
# Negative tests: a primary or final run must be refused
# ---------------------------------------------------------------------------
class TestPrimaryRunIsRefusedWhenItShouldBe:
    def test_a_missing_manifest_blocks_a_primary_run(self):
        report = ProvenanceGate(
            ExecutionMode.PRIMARY_REAL_DATA, schema=_schema()
        ).evaluate()
        assert report.passed is False
        assert any(i.code == "manifest_missing" for i in report.errors)

    def test_an_unverified_feature_blocks_a_primary_run(self):
        manifest = _manifest(verified=False)
        report = ProvenanceGate(
            ExecutionMode.PRIMARY_REAL_DATA, schema=_schema(), manifest=manifest
        ).evaluate()
        assert report.passed is False
        assert any(i.code == "feature_unverified" for i in report.errors)
        assert report.feature_provenance_status["sleep"] == "unverified"

    def test_a_feature_absent_from_the_manifest_blocks_a_primary_run(self):
        manifest = _manifest(features=("hydration",))
        report = ProvenanceGate(
            ExecutionMode.PRIMARY_REAL_DATA, schema=_schema(), manifest=manifest
        ).evaluate()
        assert report.passed is False
        assert any(i.code == "feature_absent" for i in report.errors)

    def test_a_synthetic_fixture_cannot_be_used_for_a_primary_run(self):
        """A mode name must not override the substantive requirement."""
        manifest = _manifest(kind=DatasetKind.SYNTHETIC)
        report = ProvenanceGate(
            ExecutionMode.PRIMARY_REAL_DATA, schema=_schema(), manifest=manifest
        ).evaluate()
        assert report.passed is False
        assert any(i.code == "synthetic_fixture_in_primary_run" for i in report.errors)

    def test_a_synthetic_fixture_cannot_be_used_for_a_final_evaluation(self):
        manifest = _manifest(kind=DatasetKind.FIXTURE)
        report = ProvenanceGate(
            ExecutionMode.FINAL_EVALUATION,
            schema=_schema(),
            manifest=manifest,
            split_manifest=_split(),
            protocol_hash="deadbeef",
            evaluation_partition="test",
            checkpoint_selection="validation MAE",
            run_metadata_complete=True,
        ).evaluate()
        assert report.passed is False
        assert any(
            i.code == "synthetic_fixture_in_primary_run" for i in report.errors
        )

    def test_a_contemporaneous_target_blocks_a_primary_run(self):
        schema = _schema(future_outcome=False)
        report = ProvenanceGate(
            ExecutionMode.PRIMARY_REAL_DATA, schema=schema, manifest=_manifest()
        ).evaluate()
        assert report.passed is False
        assert any(i.code == "target_not_a_forecast" for i in report.errors)

    def test_a_missing_split_manifest_blocks_a_primary_run(self):
        report = ProvenanceGate(
            ExecutionMode.PRIMARY_REAL_DATA, schema=_schema(), manifest=_manifest()
        ).evaluate()
        assert report.passed is False
        assert any(i.code == "split_manifest_missing" for i in report.errors)

    def test_a_mismatched_dataset_fingerprint_is_detected(self):
        report = ProvenanceGate(
            ExecutionMode.PRIMARY_REAL_DATA,
            schema=_schema(),
            manifest=_manifest(fingerprint="actual"),
            split_manifest=_split(),
            expected_dataset_fingerprint="expected",
        ).evaluate()
        assert report.passed is False
        assert any(i.code == "dataset_fingerprint_mismatch" for i in report.errors)

    def test_a_schema_version_mismatch_is_detected(self):
        report = ProvenanceGate(
            ExecutionMode.PRIMARY_REAL_DATA,
            schema=_schema(),
            manifest=_manifest(schema_version="0.9.0"),
            split_manifest=_split(),
        ).evaluate()
        assert report.passed is False
        assert any(i.code == "schema_version_mismatch" for i in report.errors)

    def test_a_final_evaluation_requires_a_frozen_protocol(self):
        report = ProvenanceGate(
            ExecutionMode.FINAL_EVALUATION,
            schema=_schema(),
            manifest=_manifest(),
            split_manifest=_split(),
        ).evaluate()
        assert report.passed is False
        codes = {i.code for i in report.errors}
        assert "protocol_not_frozen" in codes
        assert "no_evaluation_partition" in codes
        assert "no_checkpoint_selection" in codes
        assert "incomplete_run_metadata" in codes

    def test_require_raises_with_the_actions(self):
        with pytest.raises(ProvenanceGateError) as excinfo:
            ProvenanceGate(
                ExecutionMode.PRIMARY_REAL_DATA, schema=_schema()
            ).require()
        assert "Required actions" in str(excinfo.value)
        assert excinfo.value.report.passed is False

    def test_an_absent_manifest_file_is_an_error_not_a_verified_manifest(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_provenance_manifest(tmp_path / "missing.json")


# ---------------------------------------------------------------------------
# Positive tests: the legitimate paths must remain runnable
# ---------------------------------------------------------------------------
class TestLegitimateRunsArePermitted:
    def test_unit_test_mode_runs_without_any_data(self):
        report = ProvenanceGate(ExecutionMode.UNIT_TEST).evaluate()
        assert report.passed is True
        assert report.required_actions == []

    def test_synthetic_diagnostic_runs_with_a_synthetic_manifest(self):
        report = ProvenanceGate(
            ExecutionMode.SYNTHETIC_DIAGNOSTIC,
            schema=_schema(),
            manifest=_manifest(kind=DatasetKind.SYNTHETIC, verified=False),
        ).evaluate()
        assert report.passed is True
        # Unverified features are permitted here, but they are still reported.
        assert report.feature_provenance_status["sleep"] == "unverified"

    def test_exploratory_permits_unverified_features_but_reports_them(self):
        report = ProvenanceGate(
            ExecutionMode.EXPLORATORY,
            schema=_schema(),
            manifest=_manifest(verified=False),
            split_manifest=_split(),
        ).evaluate()
        assert report.passed is True
        assert report.warnings
        assert any(i.code == "feature_unverified" for i in report.warnings)

    def test_a_complete_primary_run_is_permitted(self):
        report = ProvenanceGate(
            ExecutionMode.PRIMARY_REAL_DATA,
            schema=_schema(),
            manifest=_manifest(),
            split_manifest=_split(),
        ).evaluate()
        assert report.passed is True, [i.message for i in report.errors]
        assert report.feature_provenance_status == {
            "hydration": "verified",
            "sleep": "verified",
        }
        assert report.target_validity_status == "valid_future_outcome"
        assert report.split_manifest_status == "valid"

    def test_a_complete_final_evaluation_is_permitted(self):
        report = ProvenanceGate(
            ExecutionMode.FINAL_EVALUATION,
            schema=_schema(),
            manifest=_manifest(),
            split_manifest=_split(),
            protocol_hash="frozen-hash",
            evaluation_partition="test",
            checkpoint_selection="validation MAE, earliest epoch on a tie",
            run_metadata_complete=True,
        ).evaluate()
        assert report.passed is True, [i.message for i in report.errors]

    def test_a_manifest_round_trips_through_disk(self, tmp_path):
        manifest = _manifest()
        path = save_provenance_manifest(tmp_path / "provenance.json", manifest)
        loaded = load_provenance_manifest(path)
        assert loaded.dataset_id == manifest.dataset_id
        assert loaded.fingerprint == manifest.fingerprint
        assert set(loaded.features) == set(manifest.features)

    def test_the_report_serialises_to_json(self):
        import json

        report = ProvenanceGate(
            ExecutionMode.PRIMARY_REAL_DATA, schema=_schema(), manifest=_manifest()
        ).evaluate()
        payload = json.loads(json.dumps(report.to_dict()))
        assert payload["mode"] == "primary_real_data"
        assert "required_actions" in payload
        assert "feature_provenance_status" in payload

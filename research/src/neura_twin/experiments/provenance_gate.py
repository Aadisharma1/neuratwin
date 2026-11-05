"""The authoritative provenance gate.

A report of missing or unverified features is not a control. This module is
the control: it decides whether a given experiment may run, and it does so
by inspecting the *data and its manifest*, never by trusting a declared mode.

Five execution modes, from the most permissive to the most demanding:

``unit_test``
    Tiny fixtures for exercising code paths. Any output produced in this
    mode is labelled as a fixture result and can never be registered as a
    real-data finding.

``synthetic_diagnostic``
    A fully documented known-generating-function experiment (the oracle).
    Outputs are labelled synthetic.

``exploratory``
    Analyses that the available data and the documented limitations
    justify. Unverified features are permitted but every one of them is
    reported as a required action.

``primary_real_data``
    Requires verified feature provenance, a valid future outcome, a stable
    participant-disjoint split, and a compatible configuration.

``final_evaluation``
    Additionally requires a frozen protocol, an eligible held-out
    partition, and a declared checkpoint-selection procedure.

The mode raises the floor of what is checked; it can never lower it. A
``final_evaluation`` run over a synthetic fixture fails.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence

from neura_twin.data.provenance import DatasetKind, DatasetProvenance
from neura_twin.data.schema import DataSchema
from neura_twin.data.splits import SplitManifest


class ExecutionMode(str, Enum):
    """The modes in which an experiment may be run."""

    UNIT_TEST = "unit_test"
    SYNTHETIC_DIAGNOSTIC = "synthetic_diagnostic"
    EXPLORATORY = "exploratory"
    PRIMARY_REAL_DATA = "primary_real_data"
    FINAL_EVALUATION = "final_evaluation"

    @property
    def requires_real_data(self) -> bool:
        return self in (ExecutionMode.PRIMARY_REAL_DATA, ExecutionMode.FINAL_EVALUATION)

    @property
    def requires_frozen_protocol(self) -> bool:
        return self is ExecutionMode.FINAL_EVALUATION


class GateSeverity(str, Enum):
    ERROR = "error"
    WARNING = "warning"


@dataclass(frozen=True)
class GateIssue:
    """One finding from the gate."""

    code: str
    severity: GateSeverity
    message: str
    required_action: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity.value,
            "message": self.message,
            "required_action": self.required_action,
        }


@dataclass
class ProvenanceReport:
    """The structured result of a gate evaluation."""

    passed: bool
    mode: ExecutionMode
    dataset_id: str | None = None
    dataset_version: str | None = None
    dataset_kind: str | None = None
    dataset_fingerprint: str | None = None
    schema_version: str | None = None
    feature_provenance_status: dict[str, str] = field(default_factory=dict)
    target_validity_status: str = "not_checked"
    split_manifest_status: str = "not_checked"
    issues: list[GateIssue] = field(default_factory=list)

    @property
    def required_actions(self) -> list[str]:
        return [
            issue.required_action
            for issue in self.issues
            if issue.required_action and issue.severity is GateSeverity.ERROR
        ]

    @property
    def errors(self) -> list[GateIssue]:
        return [i for i in self.issues if i.severity is GateSeverity.ERROR]

    @property
    def warnings(self) -> list[GateIssue]:
        return [i for i in self.issues if i.severity is GateSeverity.WARNING]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "mode": self.mode.value,
            "dataset_id": self.dataset_id,
            "dataset_version": self.dataset_version,
            "dataset_kind": self.dataset_kind,
            "dataset_fingerprint": self.dataset_fingerprint,
            "schema_version": self.schema_version,
            "feature_provenance_status": dict(sorted(self.feature_provenance_status.items())),
            "target_validity_status": self.target_validity_status,
            "split_manifest_status": self.split_manifest_status,
            "n_errors": len(self.errors),
            "n_warnings": len(self.warnings),
            "issues": [issue.to_dict() for issue in self.issues],
            "required_actions": self.required_actions,
        }


class ProvenanceGateError(RuntimeError):
    """Raised when the gate refuses to let an experiment proceed."""

    def __init__(self, report: ProvenanceReport) -> None:
        self.report = report
        detail = "; ".join(issue.message for issue in report.errors[:6])
        actions = "\n  - ".join(report.required_actions[:6])
        super().__init__(
            f"the provenance gate refused this run (mode={report.mode.value}): {detail}"
            + (f"\nRequired actions:\n  - {actions}" if actions else "")
        )


class ProvenanceGate:
    """Evaluates whether an experiment is permitted to run.

    The gate is constructed with everything it needs to judge the run, and
    is evaluated *before* any expensive resource is allocated.
    """

    def __init__(
        self,
        mode: ExecutionMode,
        *,
        schema: DataSchema | None = None,
        manifest: DatasetProvenance | None = None,
        split_manifest: SplitManifest | None = None,
        expected_dataset_fingerprint: str | None = None,
        protocol_hash: str | None = None,
        evaluation_partition: str | None = None,
        checkpoint_selection: str | None = None,
        run_metadata_complete: bool = False,
    ) -> None:
        self.mode = ExecutionMode(mode)
        self.schema = schema
        self.manifest = manifest
        self.split_manifest = split_manifest
        self.expected_dataset_fingerprint = expected_dataset_fingerprint
        self.protocol_hash = protocol_hash
        self.evaluation_partition = evaluation_partition
        self.checkpoint_selection = checkpoint_selection
        self.run_metadata_complete = run_metadata_complete

    # ------------------------------------------------------------------
    def require(self) -> ProvenanceReport:
        """Evaluate and raise :class:`ProvenanceGateError` if the run is not permitted."""
        report = self.evaluate()
        if not report.passed:
            raise ProvenanceGateError(report)
        return report

    # ------------------------------------------------------------------
    def _check_manifest_present(self) -> list[GateIssue]:
        if self.mode is ExecutionMode.UNIT_TEST:
            return []
        if self.manifest is None:
            return [
                GateIssue(
                    code="manifest_missing",
                    severity=GateSeverity.ERROR,
                    message=(
                        "no provenance manifest was supplied. An absent manifest is "
                        "not a verified manifest, so this run cannot be licensed."
                    ),
                    required_action=(
                        "run `python scripts/audit_data.py <data-dir>` and record "
                        "the resulting manifest under data/manifests/"
                    ),
                )
            ]
        return []

    def _check_manifest_valid(self) -> list[GateIssue]:
        issues: list[GateIssue] = []
        assert self.manifest is not None
        try:
            self.manifest.validate()
        except Exception as exc:
            issues.append(
                GateIssue(
                    code="manifest_invalid",
                    severity=GateSeverity.ERROR,
                    message=f"the provenance manifest is invalid: {exc}",
                    required_action="correct the manifest's identity or fingerprint",
                )
            )
        if self.mode is ExecutionMode.SYNTHETIC_DIAGNOSTIC and self.manifest.kind not in (
            DatasetKind.SYNTHETIC,
            DatasetKind.FIXTURE,
        ):
            issues.append(
                GateIssue(
                    code="synthetic_mode_with_real_data",
                    severity=GateSeverity.ERROR,
                    message=(
                        "a synthetic_diagnostic run requires a synthetic or "
                        f"fixture dataset; the manifest describes {self.manifest.kind!r} data"
                    ),
                    required_action="correct the mode or select the synthetic dataset",
                )
            )
        return issues

    def _check_features(self) -> list[GateIssue]:
        issues: list[GateIssue] = []
        assert self.manifest is not None
        required = (
            tuple(self.schema.feature_names) if self.schema is not None else tuple()
        )
        for name in required:
            feature = self.manifest.features.get(name)
            if feature is None:
                self._feature_status(name, "absent_from_manifest")
                issues.append(
                    GateIssue(
                        code="feature_absent",
                        severity=GateSeverity.ERROR
                        if self.mode.requires_real_data
                        else GateSeverity.WARNING,
                        message=(
                            f"feature {name!r} has no entry in the provenance manifest"
                        ),
                        required_action=(
                            f"record the source of {name!r} in the manifest, or "
                            "remove it from the schema"
                        ),
                    )
                )
                continue
            status = "verified" if feature.verified else "unverified"
            self._feature_status(name, status)
            if not feature.verified:
                issues.append(
                    GateIssue(
                        code="feature_unverified",
                        severity=GateSeverity.ERROR
                        if self.mode.requires_real_data
                        else GateSeverity.WARNING,
                        message=(
                            f"feature {name!r} is not verified: source="
                            f"{feature.source_file or '<none>'}, column="
                            f"{feature.source_column or '<none>'}, documented="
                            f"{feature.documented}"
                        ),
                        required_action=(
                            f"verify the source of {name!r} against the dataset's "
                            "official documentation and record it in the manifest"
                        ),
                    )
                )
        return issues

    def _feature_status(self, name: str, status: str) -> None:
        # The report is built after evaluation, so the status map is filled
        # on the gate's transient report; see `evaluate`.
        if not hasattr(self, "_feature_statuses"):
            self._feature_statuses: dict[str, str] = {}
        self._feature_statuses[name] = status

    def _check_target(self) -> list[GateIssue]:
        issues: list[GateIssue] = []
        assert self.manifest is not None
        outcome_name = self.manifest.outcome_name
        if not outcome_name:
            self._target_status = "absent"
            issues.append(
                GateIssue(
                    code="outcome_absent",
                    severity=GateSeverity.ERROR
                    if self.mode.requires_real_data
                    else GateSeverity.WARNING,
                    message="the manifest records no outcome instrument",
                    required_action="record the outcome instrument in the manifest",
                )
            )
            return issues

        if self.schema is not None and self.schema.outcome is not None:
            outcome = self.schema.outcome
            horizon_ok = outcome.min_horizon_days >= 1
            independent = outcome.independently_measured
            if self.mode.requires_real_data and not horizon_ok:
                self._target_status = "contemporaneous"
                issues.append(
                    GateIssue(
                        code="target_not_a_forecast",
                        severity=GateSeverity.ERROR,
                        message=(
                            "the outcome's minimum horizon is zero, so the target "
                            "is contemporaneous with the input window rather than "
                            "a future measurement"
                        ),
                        required_action=(
                            "use an outcome with a minimum horizon of at least one "
                            "day (the PHQ-4 protocol uses 7)"
                        ),
                    )
                )
            elif self.mode.requires_real_data and not independent:
                self._target_status = "not_independently_measured"
                issues.append(
                    GateIssue(
                        code="target_not_independent",
                        severity=GateSeverity.ERROR,
                        message=(
                            "the outcome is not marked as independently measured"
                        ),
                        required_action=(
                            "use an independently administered instrument, or mark "
                            "the run as exploratory"
                        ),
                    )
                )
            else:
                self._target_status = "valid_future_outcome"
        else:
            self._target_status = "valid_future_outcome"
        return issues

    def _check_split(self) -> list[GateIssue]:
        issues: list[GateIssue] = []
        if self.mode in (ExecutionMode.UNIT_TEST, ExecutionMode.SYNTHETIC_DIAGNOSTIC):
            self._split_status = "not_required"
            return issues
        if self.split_manifest is None:
            self._split_status = "missing"
            issues.append(
                GateIssue(
                    code="split_manifest_missing",
                    severity=GateSeverity.ERROR
                    if self.mode.requires_real_data
                    else GateSeverity.WARNING,
                    message="no split manifest was supplied",
                    required_action=(
                        "write the split manifest with "
                        "`python -m neura_twin.cli split` and pass it to the run"
                    ),
                )
            )
            return issues
        try:
            self.split_manifest.verify()
        except Exception as exc:
            self._split_status = "invalid"
            issues.append(
                GateIssue(
                    code="split_manifest_invalid",
                    severity=GateSeverity.ERROR,
                    message=f"the split manifest is invalid: {exc}",
                    required_action="regenerate the split manifest",
                )
            )
            return issues
        self._split_status = "valid"
        return issues

    def _check_fingerprint(self) -> list[GateIssue]:
        if not self.expected_dataset_fingerprint:
            return []
        assert self.manifest is not None
        if self.manifest.fingerprint != self.expected_dataset_fingerprint:
            return [
                GateIssue(
                    code="dataset_fingerprint_mismatch",
                    severity=GateSeverity.ERROR,
                    message=(
                        "the selected dataset's fingerprint "
                        f"{self.manifest.fingerprint!r} does not match the "
                        f"expected {self.expected_dataset_fingerprint!r}"
                    ),
                    required_action=(
                        "select the dataset the experiment was configured against, "
                        "or re-run the audit and re-freeze the configuration"
                    ),
                )
            ]
        return []

    def _check_mode_specific(self) -> list[GateIssue]:
        issues: list[GateIssue] = []
        if self.mode.requires_real_data and self.manifest is not None:
            if self.manifest.kind != DatasetKind.REAL:
                issues.append(
                    GateIssue(
                        code="synthetic_fixture_in_primary_run",
                        severity=GateSeverity.ERROR,
                        message=(
                            f"a {self.mode.value} run requires real data; the "
                            f"manifest describes {self.manifest.kind!r} data"
                        ),
                        required_action=(
                            "supply the authorised dataset, or run the experiment "
                            "as synthetic_diagnostic and label the output"
                        ),
                    )
                )
            if self.manifest.schema_version and self.schema is not None:
                if self.manifest.schema_version != self.schema.version:
                    issues.append(
                        GateIssue(
                            code="schema_version_mismatch",
                            severity=GateSeverity.ERROR,
                            message=(
                                f"the manifest was produced against schema "
                                f"{self.manifest.schema_version!r} but the run uses "
                                f"{self.schema.version!r}"
                            ),
                            required_action=(
                                "re-audit the data under the current schema, or use "
                                "the schema the manifest was produced with"
                            ),
                        )
                    )
        if self.mode.requires_frozen_protocol:
            if not self.protocol_hash:
                issues.append(
                    GateIssue(
                        code="protocol_not_frozen",
                        severity=GateSeverity.ERROR,
                        message="a final evaluation requires a frozen protocol hash",
                        required_action=(
                            "freeze the protocol (docs/EXPERIMENT_PROTOCOL.md) and "
                            "record its hash on the run"
                        ),
                    )
                )
            if not self.evaluation_partition:
                issues.append(
                    GateIssue(
                        code="no_evaluation_partition",
                        severity=GateSeverity.ERROR,
                        message=(
                            "a final evaluation requires an eligible held-out "
                            "partition"
                        ),
                        required_action="name the evaluation partition on the run",
                    )
                )
            if not self.checkpoint_selection:
                issues.append(
                    GateIssue(
                        code="no_checkpoint_selection",
                        severity=GateSeverity.ERROR,
                        message=(
                            "a final evaluation requires a declared "
                            "checkpoint-selection procedure"
                        ),
                        required_action=(
                            "declare the selection rule (for example: "
                            "validation MAE, earliest epoch on a tie)"
                        ),
                    )
                )
            if not self.run_metadata_complete:
                issues.append(
                    GateIssue(
                        code="incomplete_run_metadata",
                        severity=GateSeverity.ERROR,
                        message=(
                            "a final evaluation requires complete run metadata "
                            "(seeds, configuration, split and environment)"
                        ),
                        required_action=(
                            "record the seeds, configuration hash, split "
                            "fingerprint and environment capture with the run"
                        ),
                    )
                )
        return issues

    # ------------------------------------------------------------------
    def evaluate(self) -> ProvenanceReport:
        """Evaluate every applicable check and return the structured result."""
        self._feature_statuses = {}
        self._target_status = "not_checked"
        self._split_status = "not_checked"
        report = ProvenanceReport(passed=True, mode=self.mode)
        if self.schema is not None:
            report.schema_version = self.schema.version
        if self.manifest is not None:
            report.dataset_id = self.manifest.dataset_id
            report.dataset_version = self.manifest.dataset_version
            report.dataset_kind = self.manifest.kind
            report.dataset_fingerprint = self.manifest.fingerprint

        issues: list[GateIssue] = []
        issues.extend(self._check_manifest_present())
        if self.manifest is not None:
            issues.extend(self._check_manifest_valid())
            issues.extend(self._check_features())
            issues.extend(self._check_target())
            issues.extend(self._check_split())
            issues.extend(self._check_fingerprint())
        issues.extend(self._check_mode_specific())

        report.feature_provenance_status = dict(self._feature_statuses)
        report.target_validity_status = self._target_status
        report.split_manifest_status = self._split_status
        report.issues = issues
        report.passed = not any(i.severity is GateSeverity.ERROR for i in issues)
        return report


def gate_report_to_json(report: ProvenanceReport) -> str:
    """Serialise a gate report."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=True)

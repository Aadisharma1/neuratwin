"""The provenance manifest: the record of what the data actually is.

A manifest is the only thing that can license a primary experiment. It
states the dataset's identity, version, kind, content fingerprint, and —
per feature — where the value came from, whether that source is documented,
and whether it has been verified.

An absent manifest is **not** a verified manifest. Every consumer must
distinguish "no manifest" from "a manifest that says everything is fine",
and the provenance gate does exactly that.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from neura_twin.utils.integrity import hash_json


class DatasetKind:
    """The kinds of dataset the project can legitimately be given."""

    REAL = "real"
    SYNTHETIC = "synthetic"
    FIXTURE = "fixture"

    ALL = (REAL, SYNTHETIC, FIXTURE)


class ProvenanceError(ValueError):
    """Raised when a manifest is malformed or self-contradictory."""


@dataclass
class FeatureProvenance:
    """Where one feature's values come from, and how far that is verified."""

    name: str
    source_file: str | None = None
    source_column: str | None = None
    units: str | None = None
    documented: bool = False
    verified: bool = False
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "source_file": self.source_file,
            "source_column": self.source_column,
            "units": self.units,
            "documented": self.documented,
            "verified": self.verified,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "FeatureProvenance":
        return cls(
            name=str(payload["name"]),
            source_file=payload.get("source_file"),
            source_column=payload.get("source_column"),
            units=payload.get("units"),
            documented=bool(payload.get("documented", False)),
            verified=bool(payload.get("verified", False)),
            notes=str(payload.get("notes", "")),
        )


@dataclass
class DatasetProvenance:
    """The identity and provenance of one dataset."""

    dataset_id: str
    dataset_version: str
    kind: str
    fingerprint: str
    schema_version: str
    features: dict[str, FeatureProvenance] = field(default_factory=dict)
    outcome_name: str | None = None
    outcome_instrument: str | None = None
    licence: str | None = None
    n_participants: int | None = None
    n_observations: int | None = None
    notes: str = ""

    def validate(self) -> None:
        if not self.dataset_id:
            raise ProvenanceError("dataset_id must not be empty")
        if not self.dataset_version:
            raise ProvenanceError("dataset_version must not be empty")
        if self.kind not in DatasetKind.ALL:
            raise ProvenanceError(
                f"dataset kind must be one of {DatasetKind.ALL}; got {self.kind!r}"
            )
        if not self.fingerprint:
            raise ProvenanceError(
                "fingerprint must not be empty; a dataset with no content hash "
                "cannot be checked against a later selection"
            )
        if not self.schema_version:
            raise ProvenanceError("schema_version must not be empty")

    @property
    def is_real(self) -> bool:
        return self.kind == DatasetKind.REAL

    def unverified_features(self) -> list[str]:
        return sorted(
            name for name, feature in self.features.items() if not feature.verified
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "dataset_version": self.dataset_version,
            "kind": self.kind,
            "fingerprint": self.fingerprint,
            "schema_version": self.schema_version,
            "features": {k: v.to_dict() for k, v in sorted(self.features.items())},
            "outcome_name": self.outcome_name,
            "outcome_instrument": self.outcome_instrument,
            "licence": self.licence,
            "n_participants": self.n_participants,
            "n_observations": self.n_observations,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "DatasetProvenance":
        features = {
            name: FeatureProvenance.from_dict(value)
            for name, value in (payload.get("features") or {}).items()
        }
        return cls(
            dataset_id=str(payload.get("dataset_id", "")),
            dataset_version=str(payload.get("dataset_version", "")),
            kind=str(payload.get("kind", "")),
            fingerprint=str(payload.get("fingerprint", "")),
            schema_version=str(payload.get("schema_version", "")),
            features=features,
            outcome_name=payload.get("outcome_name"),
            outcome_instrument=payload.get("outcome_instrument"),
            licence=payload.get("licence"),
            n_participants=payload.get("n_participants"),
            n_observations=payload.get("n_observations"),
            notes=str(payload.get("notes", "")),
        )


def manifest_fingerprint(manifest: DatasetProvenance) -> str:
    """The content hash of a manifest, used to detect tampering."""
    return hash_json(manifest.to_dict())


def load_provenance_manifest(path: Path | str) -> DatasetProvenance:
    """Load and validate a manifest from disk.

    Raises :class:`FileNotFoundError` when it is absent — the caller must
    treat that as "unlicensed", not as "verified".
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(
            f"no provenance manifest at {file_path}. A primary experiment "
            "requires a manifest that records the dataset's identity, "
            "fingerprint, and per-feature sources."
        )
    payload = json.loads(file_path.read_text(encoding="utf-8"))
    manifest = DatasetProvenance.from_dict(payload)
    manifest.validate()
    return manifest


def save_provenance_manifest(
    path: Path | str, manifest: DatasetProvenance
) -> Path:
    """Write a manifest atomically."""
    from neura_twin.utils.integrity import write_json_atomic

    manifest.validate()
    return write_json_atomic(Path(path), manifest.to_dict())


def build_manifest_from_audit(
    audit_report: Mapping[str, Any],
    *,
    dataset_id: str,
    dataset_version: str,
    kind: str,
    fingerprint: str,
    schema_version: str,
    outcome_name: str | None = None,
    outcome_instrument: str | None = None,
    licence: str | None = None,
) -> DatasetProvenance:
    """Build a manifest from the report produced by ``scripts/audit_data.py``.

    The audit reports what it *found*; the manifest records what a human has
    *verified*. A feature is verified only when the audit found a matching
    column in a documented file, so the two cannot drift apart silently.
    """
    features: dict[str, FeatureProvenance] = {}
    per_feature = (audit_report.get("feature_provenance") or {}).get("per_feature", {})
    for name, info in per_feature.items():
        features[name] = FeatureProvenance(
            name=name,
            source_file=info.get("source_id"),
            source_column=name if info.get("column_found_in_supplied_files") else None,
            units=info.get("unit"),
            documented=info.get("status") in ("verified", "documentation_missing"),
            verified=info.get("status") == "verified",
            notes=f"audit status: {info.get('status')}",
        )
    return DatasetProvenance(
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        kind=kind,
        fingerprint=fingerprint,
        schema_version=schema_version,
        features=features,
        outcome_name=outcome_name,
        outcome_instrument=outcome_instrument,
        licence=licence,
        n_participants=(audit_report.get("validation") or {}).get("n_participants"),
        n_observations=(audit_report.get("validation") or {}).get("n_observations"),
        notes="built from the data audit report",
    )

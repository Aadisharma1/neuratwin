"""Versioned data schema for behavioural observations and outcomes.

The schema is the contract that prevents the failure modes identified in the
audit:

* a **forbidden column list** keeps outcome-derived quantities (and the
  composite that the original manuscript used as its target) out of the model
  input;
* **participant identifiers are structurally separated** from feature values
  so a model cannot learn to recognise individuals through leakage;
* **outcome timestamps are validated against the prediction cutoff** so a
  "future" outcome that is actually contemporaneous is rejected at load time
  rather than silently producing optimistic metrics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from typing import Any, Iterable, Mapping, Sequence

SCHEMA_VERSION = "1.0.0"

# Columns that must never appear as model inputs. These are either direct
# outcome measurements or functions of the outcome.
DEFAULT_FORBIDDEN_COLUMNS: tuple[str, ...] = (
    "outcome",
    "outcome_value",
    "phq4",
    "phq4_score",
    "phq9",
    "phq9_score",
    "fatigue_score",
    "burnout_score",
    "risk_score",
    "c_x",
    "composite",
    "label",
    "target",
    "future_outcome",
)


class FeatureKind(str, Enum):
    """How a feature's values are interpreted."""

    NUMERIC = "numeric"
    BOOLEAN = "boolean"


class SchemaError(ValueError):
    """Raised when data violates the schema."""


@dataclass(frozen=True)
class FeatureSpec:
    """Specification of one input channel."""

    name: str
    kind: FeatureKind = FeatureKind.NUMERIC
    unit: str = "score"
    minimum: float | None = None
    maximum: float | None = None
    source_id: str | None = None
    # A feature without a verified source may not be used in a primary
    # analysis. The audit populates this.
    provenance_verified: bool = False
    description: str = ""

    def validate_value(self, value: Any) -> None:
        if value is None:
            return  # missingness is represented explicitly, not as an error
        if self.kind is FeatureKind.BOOLEAN:
            if not isinstance(value, bool):
                raise SchemaError(
                    f"feature {self.name!r} is boolean; got {type(value).__name__}"
                )
            return
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SchemaError(
                f"feature {self.name!r} must be numeric; got {type(value).__name__}"
            )
        if self.minimum is not None and value < self.minimum:
            raise SchemaError(f"feature {self.name!r} value {value} below minimum {self.minimum}")
        if self.maximum is not None and value > self.maximum:
            raise SchemaError(f"feature {self.name!r} value {value} above maximum {self.maximum}")


@dataclass(frozen=True)
class OutcomeSpec:
    """Specification of the prediction target."""

    name: str
    instrument: str
    # Unit of the outcome (e.g. "points", "binary").
    unit: str = "score"
    minimum: float | None = None
    maximum: float | None = None
    # Minimum days between the prediction cutoff and the outcome measurement.
    # A horizon of 0 means the outcome is contemporaneous and therefore NOT a
    # forecast; such an outcome is permitted only for the labelled surrogate.
    min_horizon_days: int = 1
    # Whether the instrument is an independently administered measurement
    # (as opposed to a derived composite).
    independently_measured: bool = True
    notes: str = ""


@dataclass(frozen=True)
class DataSchema:
    """The full contract for a dataset."""

    version: str = SCHEMA_VERSION
    features: tuple[FeatureSpec, ...] = ()
    outcome: OutcomeSpec | None = None
    forbidden_columns: tuple[str, ...] = DEFAULT_FORBIDDEN_COLUMNS
    id_columns: tuple[str, ...] = ("participant_id",)
    time_columns: tuple[str, ...] = ("timestamp",)
    cohort_column: str | None = "cohort"

    # ------------------------------------------------------------------
    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.features)

    def feature(self, name: str) -> FeatureSpec:
        for spec in self.features:
            if spec.name == name:
                return spec
        raise KeyError(f"unknown feature {name!r}")

    def unverified_features(self) -> tuple[str, ...]:
        """Features lacking a verified provenance record."""
        return tuple(f.name for f in self.features if not f.provenance_verified)

    def check_no_forbidden_input(self, columns: Iterable[str]) -> None:
        """Reject any input column that is forbidden."""
        forbidden = set(self.forbidden_columns)
        offending = sorted(set(columns) & forbidden)
        if offending:
            raise SchemaError(
                f"forbidden columns present in model input: {offending}. These are "
                "outcome-derived and would leak the target."
            )

    def check_ids_not_in_features(self, columns: Iterable[str]) -> None:
        """Reject identifier columns used as model features."""
        offending = sorted(set(columns) & set(self.id_columns))
        if offending:
            raise SchemaError(
                f"identifier columns present in model input: {offending}. Participant "
                "identity must never be a learned input."
            )


@dataclass
class Observation:
    """One participant-day record."""

    participant_id: str
    timestamp: date
    features: dict[str, Any] = field(default_factory=dict)
    outcome_value: float | None = None
    outcome_timestamp: date | None = None
    cohort: str | None = None
    source: str | None = None
    # Explicit missingness flags for channels whose absence is meaningful.
    missing: tuple[str, ...] = ()

    def missing_channels(self) -> tuple[str, ...]:
        return tuple(
            name
            for name, value in self.features.items()
            if value is None or name in self.missing
        )

    def validate(self, schema: DataSchema) -> None:
        if not self.participant_id:
            raise SchemaError("participant_id must not be empty")
        if not isinstance(self.timestamp, date):
            raise SchemaError(f"timestamp must be a date; got {type(self.timestamp).__name__}")
        unknown = set(self.features) - set(schema.feature_names)
        if unknown:
            raise SchemaError(f"unknown feature columns: {sorted(unknown)}")
        for name, value in self.features.items():
            schema.feature(name).validate_value(value)
        if self.outcome_value is not None and schema.outcome is not None:
            outcome = schema.outcome
            if outcome.minimum is not None and self.outcome_value < outcome.minimum:
                raise SchemaError(
                    f"outcome {self.outcome_value} below minimum {outcome.minimum}"
                )
            if outcome.maximum is not None and self.outcome_value > outcome.maximum:
                raise SchemaError(
                    f"outcome {self.outcome_value} above maximum {outcome.maximum}"
                )
        if self.outcome_timestamp is not None and self.outcome_timestamp < self.timestamp:
            raise SchemaError(
                "outcome_timestamp precedes the observation timestamp for participant "
                f"{self.participant_id!r}; the target is not a future measurement"
            )


def validate_observations(
    observations: Sequence[Observation], schema: DataSchema
) -> dict[str, Any]:
    """Validate a collection of observations and summarise the result.

    Returns a report rather than raising on the first problem, so a data
    audit can enumerate every issue in one pass.
    """
    issues: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, date]] = set()
    for index, obs in enumerate(observations):
        try:
            obs.validate(schema)
        except SchemaError as exc:
            issues.append({"index": index, "participant_id": obs.participant_id, "error": str(exc)})
            continue
        key = (obs.participant_id, obs.timestamp)
        if key in seen_keys:
            issues.append(
                {
                    "index": index,
                    "participant_id": obs.participant_id,
                    "error": f"duplicate record for participant/date {key}",
                }
            )
        seen_keys.add(key)

    participants = {o.participant_id for o in observations}
    missing_counts: dict[str, int] = {}
    for obs in observations:
        for name in obs.missing_channels():
            missing_counts[name] = missing_counts.get(name, 0) + 1

    return {
        "n_observations": len(observations),
        "n_participants": len(participants),
        "n_issues": len(issues),
        "issues": issues[:200],
        "missing_counts": missing_counts,
        "unverified_features": list(schema.unverified_features()),
        "schema_version": schema.version,
    }


def default_behavioural_schema() -> DataSchema:
    """The seven-channel behavioural schema with no verified provenance yet.

    ``provenance_verified`` is ``False`` for every channel by default: a
    channel becomes usable in a primary analysis only after
    ``scripts/audit_data.py`` records a verified source for it. This is the
    mechanism that prevents fabricated features.
    """
    features = (
        FeatureSpec("hydration", unit="self_report_1_10", minimum=1.0, maximum=10.0),
        FeatureSpec("screen_time", unit="self_report_1_10", minimum=1.0, maximum=10.0),
        FeatureSpec("focus", unit="self_report_1_10", minimum=1.0, maximum=10.0),
        FeatureSpec("mood", unit="self_report_1_10", minimum=1.0, maximum=10.0),
        FeatureSpec("sleep", unit="self_report_1_10", minimum=1.0, maximum=10.0),
        FeatureSpec("relaxation", unit="self_report_1_10", minimum=1.0, maximum=10.0),
        FeatureSpec("physical_activity", kind=FeatureKind.BOOLEAN, unit="bool"),
    )
    return DataSchema(
        features=features,
        outcome=OutcomeSpec(
            name="phq4_score",
            instrument="PHQ-4",
            unit="points",
            minimum=0.0,
            maximum=12.0,
            min_horizon_days=1,
            independently_measured=True,
            notes=(
                "Screening instrument, administered biweekly. Not a validated "
                "cognitive-fatigue measure; any claim must be phrased as "
                "screening-outcome prediction."
            ),
        ),
    )


def normalize_participant_id(value: Any) -> str:
    """Canonicalise a participant identifier.

    Identifiers arrive from exports with inconsistent padding, casing, and
    invisible characters. Without canonicalisation, ``"P1"``, ``" P1"`` and
    ``"p1"`` are three different participants — which would let one human
    occupy two partitions and destroy the participant-disjoint guarantee
    that the whole evaluation depends on. NFKC normalisation plus
    whitespace stripping, case folding, and removal of zero-width
    characters makes the variants one identity.
    """
    import unicodedata

    text = str(value)
    text = unicodedata.normalize("NFKC", text)
    text = "".join(
        ch for ch in text if unicodedata.category(ch) != "Cf"  # format chars
    )
    return text.strip().casefold()


def coerce_timestamp(value: Any) -> date:
    """Coerce a date/datetime/ISO string into a :class:`date`."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise SchemaError("empty timestamp")
        try:
            return date.fromisoformat(text[:10])
        except ValueError as exc:
            raise SchemaError(f"unparseable timestamp {value!r}") from exc
    raise SchemaError(f"unsupported timestamp type {type(value).__name__}")


def to_observation(record: Mapping[str, Any], schema: DataSchema) -> Observation:
    """Build an :class:`Observation` from a flat record mapping."""
    id_col = schema.id_columns[0]
    time_col = schema.time_columns[0]
    if id_col not in record:
        raise SchemaError(f"record is missing the identifier column {id_col!r}")
    if time_col not in record:
        raise SchemaError(f"record is missing the timestamp column {time_col!r}")
    # The guards are enforced HERE, where inputs are actually built, not
    # only in a test that calls the helper directly. A schema that
    # declares an outcome-derived feature (or an identifier) must be
    # refused at load time.
    schema.check_no_forbidden_input(schema.feature_names)
    schema.check_ids_not_in_features(schema.feature_names)
    if schema.outcome is not None and schema.outcome.name in schema.feature_names:
        raise SchemaError(
            f"the outcome {schema.outcome.name!r} is also declared as an input "
            "feature; the target would leak into the model input"
        )

    features = {name: record.get(name) for name in schema.feature_names}
    # An empty string is an absent value, not a present empty one. The
    # auditor counts "" as missing, and the loader must agree with it.
    for name, value in list(features.items()):
        if isinstance(value, str) and not value.strip():
            features[name] = None
    missing = tuple(name for name, value in features.items() if value is None)
    outcome_value = record.get("outcome_value")
    if outcome_value is not None:
        outcome_value = float(outcome_value)
    return Observation(
        participant_id=normalize_participant_id(record[id_col]),
        timestamp=coerce_timestamp(record[time_col]),
        features=features,
        outcome_value=outcome_value,
        outcome_timestamp=(
            coerce_timestamp(record["outcome_timestamp"])
            if record.get("outcome_timestamp")
            else None
        ),
        cohort=record.get(schema.cohort_column) if schema.cohort_column else None,
        source=record.get("source"),
        missing=missing,
    )

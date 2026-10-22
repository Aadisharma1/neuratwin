"""Prediction-time-safe preprocessing.

Three rules are enforced here, each of which corresponds to a defect found in
the audit:

1. **Causal imputation.** A missing day is filled only from an *earlier*
   observation. The original implementation back-filled leading gaps from the
   earliest in-window observation, which let a later value stand in for an
   earlier one.
2. **Train-only fitting.** Fallback values and scaling statistics are learned
   from the training partition only. Test rows cannot influence them, not
   even indirectly through the scaler.
3. **Explicit missingness.** Missingness indicators are preserved so the
   model can distinguish "a low value" from "no value".

The fitted state is a plain dataclass that is serialised into the run
manifest, so inference uses exactly the frozen training configuration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Mapping, Sequence

from neura_twin.data.schema import DataSchema, Observation

# Marker used for a channel that has no value and no earlier value to copy.
IMPUTED = "__imputed__"


class PreprocessingError(ValueError):
    """Raised when preprocessing would violate a safety invariant."""


@dataclass
class ChannelState:
    """Frozen per-channel preprocessing state learned from training data."""

    name: str
    median: float
    minimum: float
    maximum: float
    mean: float = 0.0
    std: float = 1.0
    n_observed: int = 0
    is_binary: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "median": self.median,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "mean": self.mean,
            "std": self.std,
            "n_observed": self.n_observed,
            "is_binary": self.is_binary,
        }


@dataclass
class Preprocessor:
    """A fitted, serialisable preprocessing pipeline.

    Instances are created by :func:`fit_preprocessor` and are immutable in
    practice: the state is only read during :meth:`transform`.
    """

    channels: dict[str, ChannelState]
    feature_names: tuple[str, ...]
    schema_version: str
    # Whether the scaler maps to [0, 1] (min-max) or standardises.
    scaling: str = "minmax"
    # Fallback used when a channel has no observed training value at all.
    global_fallback: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "channels": {k: v.to_dict() for k, v in sorted(self.channels.items())},
            "feature_names": list(self.feature_names),
            "schema_version": self.schema_version,
            "scaling": self.scaling,
            "global_fallback": self.global_fallback,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Preprocessor":
        channels = {
            name: ChannelState(**state) for name, state in payload["channels"].items()
        }
        return cls(
            channels=channels,
            feature_names=tuple(payload["feature_names"]),
            schema_version=payload["schema_version"],
            scaling=payload.get("scaling", "minmax"),
            global_fallback=float(payload.get("global_fallback", 0.0)),
            metadata=dict(payload.get("metadata", {})),
        )

    # ------------------------------------------------------------------
    def _fallback(self, name: str) -> float:
        state = self.channels.get(name)
        if state is None:
            return self.global_fallback
        return state.median

    def impute_and_scale(
        self, records: Sequence[Observation]
    ) -> tuple[list[list[float]], list[list[float]]]:
        """Impute, then scale, a chronologically ordered record sequence.

        Returns ``(scaled_values, missing_indicators)``. Both are aligned
        with the input order. Imputation looks only at records that precede
        the record being filled, so the result never depends on future data.
        """
        values: list[list[float]] = []
        indicators: list[list[float]] = []
        # Last observed value per channel, updated as we walk forward.
        last_seen: dict[str, float] = {}
        # The participant the walk is currently inside. The carry-over state
        # is reset at every participant boundary: without this, a missing
        # value for one participant would inherit the previous
        # participant's value, which is a cross-participant leak and a
        # direct violation of participant-disjoint evaluation.
        current_participant: str | None = None

        for record in records:
            participant = getattr(record, "participant_id", None)
            if participant != current_participant:
                last_seen = {}
                current_participant = participant
            # A channel can be absent in two ways: its value is None, or the
            # record names it in its `missing` tuple. Both mean absent, and
            # the window builder already treats them the same way; the
            # inconsistency between the two paths is what let a flagged
            # channel keep its value.
            flagged = set(getattr(record, "missing", ()) or ())
            row: list[float] = []
            missing_row: list[float] = []
            for name in self.feature_names:
                raw = record.features.get(name)
                if raw is None or name in flagged:
                    missing_row.append(1.0)
                    source = last_seen.get(name)
                    if source is None:
                        # No earlier observation exists: use the frozen
                        # train-fitted fallback.
                        row.append(self._fallback(name))
                    else:
                        row.append(source)
                else:
                    missing_row.append(0.0)
                    value = float(raw)
                    row.append(value)
                    last_seen[name] = value
            values.append(row)
            indicators.append(missing_row)

        return self._scale_rows(values), indicators

    def _scale_rows(self, rows: list[list[float]]) -> list[list[float]]:
        scaled: list[list[float]] = []
        for row in rows:
            new_row: list[float] = []
            for name, value in zip(self.feature_names, row):
                state = self.channels.get(name)
                if state is None:
                    new_row.append(value)
                    continue
                if state.is_binary:
                    new_row.append(1.0 if value >= 0.5 else 0.0)
                    continue
                if self.scaling == "standardize":
                    std = state.std if state.std > 1e-12 else 1.0
                    new_row.append((value - state.mean) / std)
                else:
                    span = state.maximum - state.minimum
                    if span <= 1e-12:
                        new_row.append(0.0)
                    else:
                        # Clip: a value outside the fitted range would
                        # otherwise leave the documented [0, 1] interval.
                        # (The scalar is named `unit`, not `scaled`: the
                        # latter is the list being built.)
                        unit = (value - state.minimum) / span
                        new_row.append(min(1.0, max(0.0, unit)))
            scaled.append(new_row)
        return scaled


def fit_preprocessor(
    training_records: Sequence[Observation],
    schema: DataSchema,
    *,
    scaling: str = "minmax",
) -> Preprocessor:
    """Learn preprocessing state from the training partition only.

    ``training_records`` must be the training rows and nothing else. The
    function is intentionally not given a "fit on anything" mode: the audit's
    leakage tests rely on there being exactly one way to produce a fitted
    preprocessor.
    """
    if scaling not in ("minmax", "standardize"):
        raise PreprocessingError(f"unknown scaling {scaling!r}")
    observed: dict[str, list[float]] = {name: [] for name in schema.feature_names}
    for record in training_records:
        for name, value in record.features.items():
            if value is None or name in record.missing:
                continue
            spec = schema.feature(name)
            if isinstance(value, bool):
                observed.setdefault(name, []).append(1.0 if value else 0.0)
                continue
            try:
                numeric = float(value)
            except (TypeError, ValueError) as exc:
                raise PreprocessingError(
                    f"channel {name!r} holds a non-numeric value {value!r}; "
                    "the value must be numeric or absent"
                ) from exc
            # A single out-of-range value would otherwise stretch the fitted
            # range and flatten every legitimate value in the channel to
            # near-zero, silently destroying the feature for the whole
            # corpus. The schema's declared range is the contract.
            if spec.minimum is not None and numeric < spec.minimum:
                raise PreprocessingError(
                    f"channel {name!r} value {numeric} is below the declared "
                    f"minimum {spec.minimum}; refusing to fit a corrupted channel"
                )
            if spec.maximum is not None and numeric > spec.maximum:
                raise PreprocessingError(
                    f"channel {name!r} value {numeric} is above the declared "
                    f"maximum {spec.maximum}; refusing to fit a corrupted channel"
                )
            observed.setdefault(name, []).append(numeric)

    channels: dict[str, ChannelState] = {}
    for name in schema.feature_names:
        values = observed.get(name, [])
        spec = schema.feature(name)
        is_binary = spec.kind.value == "boolean"
        if values:
            minimum = min(values)
            maximum = max(values)
            median = _median(values)
            mean = sum(values) / len(values)
            variance = sum((v - mean) ** 2 for v in values) / max(len(values) - 1, 1)
            std = math.sqrt(variance)
        else:
            minimum = maximum = median = mean = 0.0
            std = 1.0
        channels[name] = ChannelState(
            name=name,
            median=float(median),
            minimum=float(minimum),
            maximum=float(maximum),
            mean=float(mean),
            std=float(std) if std > 1e-12 else 1.0,
            n_observed=len(values),
            is_binary=is_binary,
        )

    return Preprocessor(
        channels=channels,
        feature_names=schema.feature_names,
        schema_version=schema.version,
        scaling=scaling,
        metadata={
            "n_training_records": len(training_records),
            "n_participants": len({r.participant_id for r in training_records}),
        },
    )


def _median(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def group_by_participant(
    observations: Sequence[Observation],
) -> dict[str, list[Observation]]:
    """Group observations per participant, sorted chronologically.

    Sorting matters: the causal imputation walks the timeline forward, so an
    unsorted input would produce a different (and wrong) result.
    """
    grouped: dict[str, list[Observation]] = {}
    for obs in observations:
        grouped.setdefault(obs.participant_id, []).append(obs)
    for records in grouped.values():
        records.sort(key=lambda o: (o.timestamp, o.source or ""))
    return grouped


def forward_fill_audit(
    records: Sequence[Observation], feature_names: Sequence[str]
) -> dict[str, Any]:
    """Report how each channel would be imputed, without imputing it.

    Used by ``scripts/audit_data.py`` to quantify how much of a participant's
    history is imputed rather than observed — a number that belongs in any
    paper making claims about that history.
    """
    grouped = group_by_participant(records)
    observed_counts = {name: 0 for name in feature_names}
    imputed_counts = {name: 0 for name in feature_names}
    fallback_counts = {name: 0 for name in feature_names}
    for participant_records in grouped.values():
        last_seen: dict[str, float] = {}
        for record in participant_records:
            for name in feature_names:
                value = record.features.get(name)
                if value is not None and name not in record.missing:
                    observed_counts[name] += 1
                    last_seen[name] = float(value)
                elif name in last_seen:
                    imputed_counts[name] += 1
                else:
                    fallback_counts[name] += 1
    return {
        "observed": observed_counts,
        "forward_filled": imputed_counts,
        "train_fallback": fallback_counts,
        "n_participants": len(grouped),
    }


def check_no_future_leakage(
    records: Sequence[Observation],
    *,
    cutoff: date,
    feature_names: Sequence[str],
) -> None:
    """Assert that no record after the cutoff is present in an input window.

    This is the executable form of the audit requirement that "changing
    future observations cannot change an already defined input window".

    The check is about the *input window's contents*: a record dated after
    the cutoff is leakage. A record dated before the cutoff may legitimately
    carry an outcome that was measured in the past — that is a historical
    measurement, not the target. (The earlier version of this function
    rejected exactly that case, and was never called from production.)
    """
    for record in records:
        if record.timestamp > cutoff:
            raise PreprocessingError(
                f"record dated {record.timestamp} is after the prediction cutoff "
                f"{cutoff}; future information must not enter the input window"
            )


def feature_matrix(
    records: Sequence[Observation],
    preprocessor: Preprocessor,
) -> tuple[list[list[float]], list[list[float]]]:
    """Convenience wrapper: impute+scale a record sequence."""
    return preprocessor.impute_and_scale(records)

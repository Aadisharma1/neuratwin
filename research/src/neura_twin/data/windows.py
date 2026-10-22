"""Window construction with an explicit prediction cutoff and outcome horizon.

A window is the unit of supervised learning. Its definition fixes the three
things the audit found missing in the original design:

* **Prediction cutoff** — the last day whose behaviour may be used.
* **Lookback window** — the number of days of history considered.
* **Outcome horizon** — the minimum number of days between the cutoff and the
  measurement of the target.

A window is emitted only when a valid future outcome exists. Windows without
one are *excluded with a recorded reason* rather than dropped silently, so
the denominator of every evaluation is reconstructible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Iterable, Sequence

from neura_twin.data.preprocessing import Preprocessor, group_by_participant
from neura_twin.data.schema import DataSchema, Observation

#: The value stored in a window cell whose channel was not reported. It is
#: the midpoint of the 1-10 capture scale, i.e. the neutral value, and it
#: matches the convention used by the target definition.
NEUTRAL_MISSING_VALUE = 5.5

#: The fraction of a day's channels that must be present for the day to
#: count as observed history. With seven channels, 0.7 requires at least
#: five of them.
MIN_CHANNEL_COVERAGE = 0.7


@dataclass
class SampleWindow:
    """One supervised example."""

    participant_id: str
    cutoff: date
    window_start: date
    window_end: date
    # Raw (unscaled) feature values, oldest → newest, length == window_days.
    values: list[list[float]]
    # Per-cell missingness indicators, same shape as values.
    missing: list[list[float]]
    # Target value, or None when no valid future outcome exists.
    target: float | None = None
    target_timestamp: date | None = None
    # Number of days in the window with at least one observed channel.
    n_observed_days: int = 0
    # Excluded windows keep their reason so the denominator is auditable.
    excluded: bool = False
    exclusion_reason: str | None = None
    cohort: str | None = None

    @property
    def window_days(self) -> int:
        return len(self.values)

    def to_dict(self) -> dict[str, Any]:
        return {
            "participant_id": self.participant_id,
            "cutoff": self.cutoff.isoformat(),
            "window_start": self.window_start.isoformat(),
            "window_end": self.window_end.isoformat(),
            "n_observed_days": self.n_observed_days,
            "target": self.target,
            "target_timestamp": self.target_timestamp.isoformat() if self.target_timestamp else None,
            "excluded": self.excluded,
            "exclusion_reason": self.exclusion_reason,
            "cohort": self.cohort,
        }


def build_windows(
    observations: Sequence[Observation],
    schema: DataSchema,
    *,
    window_days: int = 14,
    horizon_days: int = 14,
    min_history_days: int = 7,
) -> list[SampleWindow]:
    """Build all candidate windows for a dataset.

    Parameters mirror :class:`neura_twin.config.DataConfig`. The function is
    deterministic and depends only on its arguments and the input records.
    """
    if window_days < 1:
        raise ValueError("window_days must be >= 1")
    if horizon_days < 0:
        raise ValueError("horizon_days must be >= 0")
    if min_history_days < 1 or min_history_days > window_days:
        raise ValueError("min_history_days must be in [1, window_days]")

    # The schema contract is enforced here, not merely documented: a
    # duplicate participant/date row would silently overwrite one of the
    # two records (and could change the training label), and an unknown
    # column could carry an outcome-derived value into the model input.
    seen: set[tuple[str, date]] = set()
    for record in observations:
        record.validate(schema)
        key = (record.participant_id, record.timestamp)
        if key in seen:
            raise ValueError(
                f"duplicate record for participant {record.participant_id!r} on "
                f"{record.timestamp.isoformat()}; resolve the duplicate before "
                "building windows (a duplicate can silently change a target)"
            )
        seen.add(key)

    # The schema's outcome specification is read here, not merely
    # declared: `min_horizon_days` is a hard requirement, and
    # `independently_measured` must be true for a prospective task.
    if schema.outcome is not None and schema.outcome.independently_measured:
        # The minimum horizon binds only for an outcome that is an
        # independent future measurement. A contemporaneous proxy (a
        # constructed score) legitimately has a horizon of zero.
        if schema.outcome.min_horizon_days > horizon_days:
            raise ValueError(
                f"the outcome requires a horizon of at least "
                f"{schema.outcome.min_horizon_days} days; {horizon_days} was requested"
            )
        if horizon_days < 1:
            raise ValueError(
                "an independently measured outcome requires a horizon of at "
                "least one day"
            )

    grouped = group_by_participant(observations)
    windows: list[SampleWindow] = []

    for participant_id, records in sorted(grouped.items()):
        # Earliest record with an outcome, used to locate future targets.
        for index, record in enumerate(records):
            cutoff = record.timestamp
            window_start = cutoff - timedelta(days=window_days - 1)
            in_window = [
                r
                for r in records
                if window_start <= r.timestamp <= cutoff
            ]
            if not in_window:
                continue
            values, missing = _raw_matrix(in_window, schema, window_start, cutoff)
            # A day counts toward observed history when enough of its
            # channels are present. All-or-nothing was too strict (a single
            # missing channel disqualified a day, so with ordinary
            # cell-level missingness no window ever qualified); any-channel
            # was too permissive (a day with one of seven channels counted
            # as a fully observed day, letting a window pass the history
            # gate with ~7 real cells out of 98).
            n_observed = sum(
                1
                for row_missing in missing
                if (len(row_missing) - sum(row_missing)) / len(row_missing)
                >= MIN_CHANNEL_COVERAGE
            )
            target, target_timestamp = _find_future_outcome(
                records, index, cutoff, horizon_days
            )
            window = SampleWindow(
                participant_id=participant_id,
                cutoff=cutoff,
                window_start=window_start,
                window_end=cutoff,
                values=values,
                missing=missing,
                target=target,
                target_timestamp=target_timestamp,
                n_observed_days=n_observed,
                cohort=record.cohort,
            )
            if n_observed < min_history_days:
                window.excluded = True
                window.exclusion_reason = (
                    f"insufficient history: {n_observed} observed days < "
                    f"min_history_days={min_history_days}"
                )
            elif target is None:
                window.excluded = True
                window.exclusion_reason = (
                    f"no outcome measured at or after cutoff+{horizon_days}d"
                )
            windows.append(window)

    return windows


def _raw_matrix(
    in_window: Sequence[Observation],
    schema: DataSchema,
    window_start: date,
    window_end: date,
) -> tuple[list[list[float]], list[list[float]]]:
    """Materialise a dense [W, F] matrix with explicit missingness.

    Days without a record become all-missing rows rather than being dropped,
    so the temporal grid is regular and the model cannot infer position from
    row count.
    """
    by_date = {record.timestamp: record for record in in_window}
    values: list[list[float]] = []
    missing: list[list[float]] = []
    for offset in range((window_end - window_start).days + 1):
        day = window_start + timedelta(days=offset)
        record = by_date.get(day)
        row: list[float] = []
        row_missing: list[float] = []
        for name in schema.feature_names:
            raw = None if record is None else record.features.get(name)
            if raw is None or (record is not None and name in record.missing):
                # A missing cell is stored as the scale midpoint, not as
                # zero: zero is a real (if extreme) value, and storing it
                # would make the window disagree with the target
                # definition, which treats an absent channel as neutral.
                # The missingness indicator records that the cell is
                # imputed; the production preprocessor may substitute a
                # train-fitted value for it later.
                row.append(NEUTRAL_MISSING_VALUE)
                row_missing.append(1.0)
            else:
                row.append(1.0 if raw is True else 0.0 if raw is False else float(raw))
                row_missing.append(0.0)
        values.append(row)
        missing.append(row_missing)
    return values, missing


#: How far beyond the stated horizon an outcome may be measured and
#: still count. The default of 0 makes the horizon exact: an outcome
#: measured later belongs to a different period and is not used.
max_horizon_slack_days = 0


def _find_future_outcome(
    records: Sequence[Observation],
    index: int,
    cutoff: date,
    horizon_days: int,
) -> tuple[float | None, date | None]:
    """Find the earliest outcome measured at or after ``cutoff + horizon``.

    Returns ``(None, None)`` when no such outcome exists, which is the
    normal case for the most recent records of every participant.
    """
    earliest_allowed = cutoff + timedelta(days=horizon_days)
    # The horizon is a bound, not merely a lower limit: an outcome measured
    # far beyond the stated horizon summarises a different period, and
    # pooling it with the on-horizon outcomes would silently mix lead
    # times inside one metric.
    latest_allowed = cutoff + timedelta(days=horizon_days + max_horizon_slack_days)
    for record in records[index + 1 :]:
        if record.outcome_value is None:
            continue
        measured_at = record.outcome_timestamp or record.timestamp
        if measured_at >= earliest_allowed:
            if measured_at > latest_allowed:
                # Too late: this outcome is outside the stated horizon.
                continue
            return float(record.outcome_value), measured_at
    return None, None


def apply_preprocessor(
    windows: Sequence[SampleWindow], preprocessor: Preprocessor
) -> list[SampleWindow]:
    """Impute causally, then scale, with a frozen preprocessor.

    The imputation policy is the one the statistical plan specifies:

    * a missing cell inherits the last **earlier observed** value of the
      same channel within the window (causal forward-fill);
    * a leading gap — no earlier observation exists — uses the frozen
      train-fitted channel median;
    * every cell, imputed or not, is then scaled with the **same** fitted
      transformation, so the matrix is on one scale.

    The window's missingness matrix is preserved unchanged, so the caller
    can always tell an imputed cell from an observed one.
    """
    scaled: list[SampleWindow] = []
    for window in windows:
        # Raw values, causally imputed, oldest day first.
        raw_rows: list[list[float]] = []
        last_seen: dict[str, float] = {}
        for row, row_missing in zip(window.values, window.missing):
            new_row: list[float] = []
            for name, value, is_missing in zip(
                preprocessor.feature_names, row, row_missing
            ):
                if is_missing:
                    previous = last_seen.get(name)
                    if previous is None:
                        # Leading gap: the frozen train-fitted fallback.
                        previous = preprocessor._fallback(name)  # noqa: SLF001
                    new_row.append(previous)
                else:
                    new_row.append(value)
                    last_seen[name] = value
            raw_rows.append(new_row)

        new_values: list[list[float]] = []
        for row in raw_rows:
            new_row = []
            for name, value in zip(preprocessor.feature_names, row):
                state = preprocessor.channels.get(name)
                if state is None:
                    new_row.append(value)
                elif state.is_binary:
                    new_row.append(1.0 if value >= 0.5 else 0.0)
                elif preprocessor.scaling == "standardize":
                    std = state.std if state.std > 1e-12 else 1.0
                    new_row.append((value - state.mean) / std)
                else:
                    span = state.maximum - state.minimum
                    new_row.append(0.0 if span <= 1e-12 else (value - state.minimum) / span)
            new_values.append(new_row)
        copy = SampleWindow(
            participant_id=window.participant_id,
            cutoff=window.cutoff,
            window_start=window.window_start,
            window_end=window.window_end,
            values=new_values,
            missing=window.missing,
            target=window.target,
            target_timestamp=window.target_timestamp,
            n_observed_days=window.n_observed_days,
            excluded=window.excluded,
            exclusion_reason=window.exclusion_reason,
            cohort=window.cohort,
        )
        scaled.append(copy)
    return scaled


def usable_windows(windows: Iterable[SampleWindow]) -> list[SampleWindow]:
    """Windows that are not excluded."""
    return [w for w in windows if not w.excluded]


def exclusion_summary(windows: Sequence[SampleWindow]) -> dict[str, int]:
    """Counts of exclusion reasons — the denominator audit trail."""
    summary: dict[str, int] = {}
    for window in windows:
        if window.excluded:
            key = (window.exclusion_reason or "unknown").split(":")[0]
            summary[key] = summary.get(key, 0) + 1
    return summary


def count_distinct_outcomes(windows: Sequence[SampleWindow]) -> int:
    """The number of DISTINCT outcome measurements behind a set of windows.

    One physical measurement can serve many cutoffs, so the number of
    windows overstates the information content of the evaluation set by the
    reuse factor. This is the same arithmetic error the audit recorded
    against the original manuscript (C-11/C-12), and it must be reported
    alongside every window count.
    """
    return len(
        {
            (w.participant_id, w.target_timestamp)
            for w in windows
            if w.target_timestamp is not None
        }
    )


def window_reuse_factor(windows: Sequence[SampleWindow]) -> float:
    """How many windows each distinct outcome measurement serves."""
    distinct = count_distinct_outcomes(windows)
    if not distinct:
        return float("nan")
    return len([w for w in windows if w.target_timestamp is not None]) / distinct


def to_arrays(
    windows: Sequence[SampleWindow],
) -> tuple[Any, Any, list[str]]:
    """Convert usable windows to ``(X, y, participants)`` numpy arrays."""
    import numpy as np

    usable = usable_windows(windows)
    if not usable:
        return (
            np.zeros((0, 0, 0), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            [],
        )
    x = np.asarray([w.values for w in usable], dtype=np.float32)
    y = np.asarray([float(w.target) for w in usable], dtype=np.float32)
    participants = [w.participant_id for w in usable]
    return x, y, participants

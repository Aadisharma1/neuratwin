"""Digital-Twin windowing: dense stride-1 windows with autoregressive state.

Formulation amendment v2. The v1 windower (``data/windows.py``) built
sparse 14-in/14-out windows for the cold-start estimand and stays
untouched for the comparison arm. This module builds the twin's windows:

- lookback W = 7 days, horizon H ∈ {1, 3}, stride 1 — every valid
  (lookback, future-target) pair becomes a window;
- input channels per day: the 8 verified behavioural channels
  (forward-filled causally within the window) + one missingness mask per
  channel + lagged target values (y_{t-1..3}) + rolling 3-day means and
  standard deviations of the behavioural channels;
- the target is the twin's cumulative burnout index (or risk label) at
  the horizon day — strictly in the participant's future;
- split: per-participant chronological 70/15/15 (calibration /
  validation / test). This is the personalisation estimand: the twin is
  calibrated on the participant's own past and evaluated on their own
  future. It is a DIFFERENT estimand from v1's cross-participant
  cold-start, and results are labelled as such.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Mapping, Sequence

LOOKBACK_DAYS = 7
HORIZON_CHOICES = (1, 3)
LAGS = (1, 2, 3)
ROLLING_WINDOW = 3

# Feature layout: raw channels (forward-filled) + one missingness mask
# per channel + lagged targets + rolling mean/std per channel.
FEATURE_BLOCKS = ("channel", "mask", "target_lag", "roll_mean", "roll_std")


@dataclass
class TwinWindow:
    """One stride-1 twin window (partition is assigned by the temporal
    split, so the record is mutable by design)."""

    participant_id: str
    cutoff: date
    horizon_days: int
    features: list[float]  # flat: day-major, feature-block-minor
    feature_names: tuple[str, ...]
    y_regression: float | None
    y_classification: bool | None
    y_last_lag: float | None  # the persistence baseline anchor
    partition: str = ""  # filled by the temporal split

    def to_dict(self) -> dict[str, Any]:
        return {
            "participant_id": self.participant_id,
            "cutoff": self.cutoff.isoformat(),
            "horizon_days": self.horizon_days,
            "n_features": len(self.feature_names),
            "y_regression": self.y_regression,
            "y_classification": self.y_classification,
            "y_last_lag": self.y_last_lag,
            "partition": self.partition,
        }


def feature_names(channels: Sequence[str], window: int = LOOKBACK_DAYS) -> tuple[str, ...]:
    """The flat feature order for a set of behavioural channels.

    The channel and mask blocks are CHANNEL-MAJOR — one block of
    ``window`` days per channel — matching the flat vector the builder
    emits. With C channels the y_{t-1} anchor sits at index
    ``2 * window * C``.
    """
    names: list[str] = []
    for day in range(window):
        for channel in channels:
            names.append(f"day{day}__{channel}")
    for day in range(window):
        for channel in channels:
            names.append(f"day{day}__{channel}_missing")
    for lag in LAGS:
        names.append(f"target_lag__y_t-{lag}")
    for channel in channels:
        names.append(f"roll{ROLLING_WINDOW}__{channel}_mean")
    for channel in channels:
        names.append(f"roll{ROLLING_WINDOW}__{channel}_std")
    return tuple(names)


def _forward_fill(values: Sequence[float | None]) -> list[float | None]:
    filled: list[float | None] = []
    carried: float | None = None
    for value in values:
        if value is not None:
            carried = value
        filled.append(carried)
    return filled


def _rolling(values: Sequence[float], window: int, statistic: str) -> float:
    """Rolling statistic over the last `window` available (non-None) values."""
    recent = [v for v in values[-window:] if v is not None]
    if not recent:
        return 0.0
    if statistic == "mean":
        return sum(recent) / len(recent)
    if statistic == "std":
        if len(recent) < 2:
            return 0.0
        mean = sum(recent) / len(recent)
        return (
            sum((v - mean) ** 2 for v in recent) / (len(recent) - 1)
        ) ** 0.5
    raise ValueError(f"unknown statistic {statistic!r}")


def build_twin_windows(
    timelines: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    channels: Sequence[str],
    targets: Mapping[tuple[str, date], Mapping[str, Any]],
    horizon_days: int = 1,
    lookback: int = LOOKBACK_DAYS,
) -> list[TwinWindow]:
    """Build all valid stride-1 windows for every participant's timeline.

    ``timelines``: participant → day-ordered rows, each row carrying the
    channel values (``None`` allowed) keyed by channel name. ``targets``:
    (participant, day) → mapping with ``burnout_index``/``burnout_risk``.
    """
    if horizon_days not in HORIZON_CHOICES:
        raise ValueError(
            f"horizon must be one of {HORIZON_CHOICES}; got {horizon_days}"
        )
    names = feature_names(channels)
    windows: list[TwinWindow] = []

    for participant in sorted(timelines):
        rows = sorted(timelines[participant], key=lambda r: r["timestamp"])
        days = [r["timestamp"] for r in rows]
        day_index = {day: i for i, day in enumerate(days)}

        filled: dict[str, list[float | None]] = {
            channel: _forward_fill(
                [r.get(channel) for r in rows]
            )
            for channel in channels
        }

        for i in range(lookback, len(days)):
            # The horizon target day is `horizon_days` steps AFTER the
            # last lookback day (cutoff = days[i - 1]).
            cutoff = days[i - 1]
            target_key_day = cutoff + timedelta(days=horizon_days)
            if target_key_day not in day_index:
                continue  # gap in the timeline: no honest target exists
            target = targets.get((participant, target_key_day))
            if target is None or target["burnout_index"] is None:
                continue

            window_rows = rows[i - lookback : i]
            flat: list[float] = []
            # Channels, forward-filled (leading gaps stay missing).
            for channel in channels:
                for value in filled[channel][i - lookback : i]:
                    flat.append(float(value) if value is not None else 0.0)
            # Missingness masks over the RAW (pre-fill) values.
            for channel in channels:
                for r in window_rows:
                    flat.append(0.0 if r.get(channel) is not None else 1.0)
            # Lagged targets: y_{t-1}, y_{t-2}, y_{t-3} relative to cutoff.
            y_last: float | None = None
            for lag in LAGS:
                lag_key = cutoff - timedelta(days=lag - 1)
                lag_target = targets.get((participant, lag_key))
                value = (
                    float(lag_target["burnout_index"])
                    if lag_target is not None
                    and lag_target["burnout_index"] is not None
                    else (y_last if y_last is not None else 0.0)
                )
                if lag == 1:
                    y_last = value
                flat.append(value)
            # Rolling statistics over the lookback channels.
            for channel in channels:
                series = filled[channel][i - lookback : i]
                flat.append(_rolling(series, ROLLING_WINDOW, "mean"))
            for channel in channels:
                series = filled[channel][i - lookback : i]
                flat.append(_rolling(series, ROLLING_WINDOW, "std"))

            windows.append(
                TwinWindow(
                    participant_id=participant,
                    cutoff=cutoff,
                    horizon_days=horizon_days,
                    features=flat,
                    feature_names=names,
                    y_regression=float(target["burnout_index"]),
                    y_classification=target["burnout_risk"],
                    y_last_lag=y_last,
                )
            )
    return windows


def temporal_calibration_split(
    windows: Sequence[TwinWindow],
    *,
    train: float = 0.70,
    validation: float = 0.15,
    test: float = 0.15,
) -> dict[str, int]:
    """Assign each window's partition by its position in its OWNER's
    timeline: first `train` of each participant's days calibrate, next
    `validation` validate, last `test` test. Mutates ``partition``.
    """
    if abs(train + validation + test - 1.0) > 1e-9:
        raise ValueError("fractions must sum to 1")

    cutoffs_by_participant: dict[str, list[date]] = {}
    for window in windows:
        cutoffs_by_participant.setdefault(window.participant_id, []).append(
            window.cutoff
        )
    boundaries: dict[str, tuple[date, date]] = {}
    for participant, cutoffs in cutoffs_by_participant.items():
        ordered = sorted(set(cutoffs))
        n = len(ordered)
        cal_idx = max(1, int(round(train * n)))
        val_idx = min(n - 1, cal_idx + max(1, int(round(validation * n))))
        boundaries[participant] = (ordered[cal_idx - 1], ordered[val_idx - 1])

    counts = {"train": 0, "validation": 0, "test": 0}
    for window in windows:
        cal_end, val_end = boundaries[window.participant_id]
        if window.cutoff <= cal_end:
            window.partition = "train"
        elif window.cutoff <= val_end:
            window.partition = "validation"
        else:
            window.partition = "test"
        counts[window.partition] += 1
    return counts

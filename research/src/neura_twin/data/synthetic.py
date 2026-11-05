"""Synthetic fixture data with a known generating function.

This module is an **oracle harness**, not a dataset. It exists so that the
training and evaluation pipeline can be verified end-to-end without real
data, and so that the leakage tests have a ground truth to recover.

Everything produced here is labelled ``synthetic`` in the run registry and
must never be described as evidence about people. The generating function is
stated explicitly below and is the same kind of function the audit found
being (mis)used as a real-data target in the original manuscript — here it is
used only where that is legitimate: to check that the pipeline can recover a
known function.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Mapping, Sequence

from neura_twin.data.schema import Observation

# Generating weights, in the canonical channel order
# (hydration, screen_time, focus, mood, sleep, relaxation, physical_activity).
# Sign convention: negative = protective.
ORACLE_WEIGHTS: dict[str, float] = {
    "hydration": -0.60,
    "screen_time": 1.70,
    "focus": -1.00,
    "mood": -1.40,
    "sleep": -2.20,
    "relaxation": -1.20,
    "physical_activity": -0.90,
}
CENTER = 5.5
HALF_RANGE = 4.5
GAIN = 0.55
BIAS = -0.15
RECENCY_HALF_LIFE_DAYS = 5.0


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def daily_logit(metrics: Mapping[str, Any]) -> float:
    """The logit-level risk contribution of one day.

    A channel that is missing (``None``) is treated as **absent**, not as
    zero: the generator draws missingness for the *raw* features, and a
    zero-valued channel would silently mean "the worst possible value"
    rather than "not reported". The neutral value (the scale midpoint) is
    used instead, which is the same convention the production imputer
    applies.
    """
    total = 0.0
    for name, weight in ORACLE_WEIGHTS.items():
        value = metrics.get(name)
        if value is None:
            value = CENTER
        value = float(value)
        if name == "physical_activity":
            total += weight * (value - 0.5) / 0.5
        else:
            total += weight * ((value - CENTER) / HALF_RANGE)
    return total


def window_logit(window: Sequence[Mapping[str, Any]]) -> float:
    """Recency-weighted logit for a window (the oracle's ground truth)."""
    if not window:
        return 0.0
    n = len(window)
    weights = [2.0 ** (-(n - 1 - index) / RECENCY_HALF_LIFE_DAYS) for index in range(n)]
    total = sum(weights)
    weights = [w / total for w in weights]
    return sum(w * daily_logit(day) for w, day in zip(weights, window))


def oracle_target(window: Sequence[Mapping[str, Any]]) -> float:
    """The oracle's target value in (0, 1)."""
    return min(0.98, max(0.02, _sigmoid(GAIN * (window_logit(window) + BIAS))))


@dataclass
class SyntheticConfig:
    """Parameters of the synthetic generator."""

    n_participants: int = 40
    n_days: int = 120
    start_date: date = date(2026, 1, 1)
    # Probability that a participant's outcome is recorded on a given day.
    # The default is 1.0 (daily) so that EVERY cutoff has an outcome
    # measured exactly ``horizon_days`` later, and the value of that outcome
    # is the oracle of the window the model is shown. With a sparse
    # schedule the "earliest outcome at or after cutoff+horizon" can land
    # on a different fortnight than the input window, which makes the
    # target unrecoverable by construction.
    outcome_rate: float = 1.0
    # The gap between the prediction cutoff and the outcome measurement.
    horizon_days: int = 14
    # Probability that a channel is missing on an observed day.
    missing_rate: float = 0.05
    seed: int = 20261022
    # Whether the outcome is recorded as an independent future measurement.
    # When False, the outcome is the oracle function of the SAME day, which
    # is a contemporaneous (non-forecast) relationship by construction.
    outcome_is_future: bool = True


def generate_synthetic_observations(config: SyntheticConfig) -> list[Observation]:
    """Generate a participant-level synthetic dataset.

    Each participant has a stable personal baseline, AR(1) day-to-day noise,
    a 14-day lookback, and a future outcome recorded on a sparse schedule.
    """
    import random

    # The label-alignment invariant depends on an outcome being measured on
    # EVERY day. With a sparse schedule the data layer would pick the first
    # outcome at or after the cutoff plus the horizon, and that outcome
    # belongs to a *different* fortnight than the input window -- the exact
    # misalignment that made the oracle unrecoverable (R² = -0.33). The
    # condition is therefore enforced rather than assumed.
    if config.outcome_is_future and config.outcome_rate < 1.0:
        raise ValueError(
            "SyntheticConfig(outcome_is_future=True) requires outcome_rate "
            f"= 1.0, got {config.outcome_rate}. A sparse outcome schedule "
            "misaligns the label with the input window: the data layer takes "
            "the first outcome at or after cutoff+horizon, and that outcome "
            "was computed from a later fortnight. Either record an outcome "
            "every day, or set outcome_is_future=False for a "
            "contemporaneous (non-forecast) fixture."
        )

    rng = random.Random(config.seed)
    channels = [
        "hydration",
        "screen_time",
        "focus",
        "mood",
        "sleep",
        "relaxation",
    ]
    observations: list[Observation] = []

    for participant_index in range(config.n_participants):
        pid = f"P{participant_index:04d}"
        baselines = {c: rng.gauss(5.5, 1.4) for c in channels}
        activity_rate = rng.uniform(0.25, 0.75)
        noise = {c: 0.0 for c in channels}
        history: list[dict[str, Any]] = []

        for day_index in range(config.n_days):
            day = config.start_date + timedelta(days=day_index)
            metrics: dict[str, Any] = {}
            missing: list[str] = []
            for channel in channels:
                shock = rng.gauss(0.0, 0.8)
                noise[channel] = 0.5 * noise[channel] + shock
                value = baselines[channel] + noise[channel]
                if rng.random() < config.missing_rate:
                    missing.append(channel)
                    metrics[channel] = None
                else:
                    metrics[channel] = round(min(10.0, max(1.0, value)), 2)
            metrics["physical_activity"] = rng.random() < activity_rate
            history.append(dict(metrics))

            # Outcome: a future measurement when configured, else the
            # contemporaneous oracle value.
            #
            # The outcome recorded on day D is the oracle of the window
            # ENDING AT D - horizon_days. A model shown the window
            # [cutoff-13, cutoff] therefore has an exactly recoverable
            # target at cutoff + horizon_days: the alignment between the
            # input window and the label is exact, not approximate.
            outcome_value: float | None = None
            outcome_timestamp: date | None = None
            if config.outcome_is_future:
                if rng.random() < config.outcome_rate:
                    lookback = history[-(14 + config.horizon_days) : -config.horizon_days]
                    if not lookback:
                        lookback = history[:1]
                    outcome_value = oracle_target(lookback)
                    outcome_timestamp = day
            else:
                outcome_value = oracle_target(history[-14:])

            observations.append(
                Observation(
                    participant_id=pid,
                    timestamp=day,
                    features=metrics,
                    outcome_value=outcome_value,
                    outcome_timestamp=outcome_timestamp,
                    cohort="synthetic",
                    source="synthetic.fixture",
                    missing=tuple(missing),
                )
            )

    return observations


def describe_oracle() -> dict[str, Any]:
    """Machine-readable description of the generating function."""
    return {
        "kind": "synthetic_oracle",
        "is_real_data": False,
        "weights": dict(ORACLE_WEIGHTS),
        "center": CENTER,
        "half_range": HALF_RANGE,
        "gain": GAIN,
        "bias": BIAS,
        "recency_half_life_days": RECENCY_HALF_LIFE_DAYS,
        "target_range": [0.02, 0.98],
        "description": (
            "Target = sigmoid(gain * (recency_weighted_mean_logit + bias)) where "
            "each day's logit is a fixed linear function of the seven channels "
            "and physical_activity is z-scored on its own 0/1 scale."
        ),
    }

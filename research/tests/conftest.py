"""Shared fixtures for the test suite.

The fixtures here are small, deterministic, and synthetic. They exist to
exercise code paths; they are never evidence for a research claim.
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from neura_twin.data.schema import (  # noqa: E402
    DataSchema,
    FeatureKind,
    FeatureSpec,
    Observation,
    OutcomeSpec,
)


@pytest.fixture(scope="session")
def schema() -> DataSchema:
    """A minimal, fully specified schema."""
    return DataSchema(
        features=(
            FeatureSpec("hydration", minimum=1.0, maximum=10.0),
            FeatureSpec("screen_time", minimum=1.0, maximum=10.0),
            FeatureSpec("focus", minimum=1.0, maximum=10.0),
            FeatureSpec("mood", minimum=1.0, maximum=10.0),
            FeatureSpec("sleep", minimum=1.0, maximum=10.0),
            FeatureSpec("relaxation", minimum=1.0, maximum=10.0),
            FeatureSpec("physical_activity", kind=FeatureKind.BOOLEAN),
        ),
        outcome=OutcomeSpec(
            name="outcome",
            instrument="test-instrument",
            minimum=0.0,
            maximum=12.0,
            min_horizon_days=1,
        ),
    )


def make_observation(
    participant: str,
    day_offset: int,
    *,
    base: float = 5.0,
    outcome: float | None = None,
    outcome_offset: int | None = None,
    missing: tuple[str, ...] = (),
    start: date = date(2026, 1, 1),
) -> Observation:
    """Build one observation with deterministic values."""
    # Every value is clamped into the schema's declared 1-10 range: a
    # fixture that violates the contract is correctly rejected by the
    # production validator, but that is not what these tests measure.
    def _clamp(value: float) -> float:
        return round(min(10.0, max(1.0, value)), 2)

    features: dict[str, object] = {
        "hydration": _clamp(base),
        "screen_time": _clamp(base + 1),
        "focus": _clamp(base - 1),
        "mood": _clamp(base),
        "sleep": _clamp(base + 2),
        "relaxation": _clamp(base - 0.5),
        "physical_activity": day_offset % 2 == 0,
    }
    for name in missing:
        features[name] = None
    timestamp = start + timedelta(days=day_offset)
    return Observation(
        participant_id=participant,
        timestamp=timestamp,
        features=features,
        outcome_value=outcome,
        outcome_timestamp=(
            timestamp + timedelta(days=outcome_offset) if outcome_offset is not None else None
        ),
        cohort="test",
        source="fixture",
        missing=missing,
    )


@pytest.fixture
def observations() -> list[Observation]:
    """Three participants with 40 days of history each."""
    result: list[Observation] = []
    for index in range(3):
        participant = f"P{index:03d}"
        for day in range(40):
            outcome = None
            outcome_offset = None
            if day >= 14 and day % 7 == 0:
                outcome = float(index + day % 5)
                outcome_offset = 7
            result.append(
                make_observation(
                    participant,
                    day,
                    base=4.0 + (day % 6),
                    outcome=outcome,
                    outcome_offset=outcome_offset,
                    missing=("hydration",) if day % 11 == 0 else (),
                )
            )
    return result

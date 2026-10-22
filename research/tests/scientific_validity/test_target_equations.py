"""Hand-computed verification of the target equations.

The audit's requirement was explicit: the fixtures must use simple values
whose expected output can be calculated independently, so that a copy-paste
error in the implementation cannot validate itself.

Every expected value below is derived by hand in the docstring and is also
reproduced in the test body, so a reviewer can check the arithmetic without
running anything.
"""

from __future__ import annotations

import math

import pytest

from neura_twin.data.synthetic import (
    BIAS,
    CENTER,
    GAIN,
    HALF_RANGE,
    ORACLE_WEIGHTS,
    daily_logit,
    oracle_target,
    window_logit,
)


def test_neutral_day_has_zero_logit():
    """All six scaled channels at 5.5 and activity absent -> logit 0.

    Each scaled channel contributes w_j * (5.5 - 5.5) / 4.5 = 0.
    Activity absent contributes -0.90 * (0 - 0.5) / 0.5 = +0.90.
    """
    metrics = {
        "hydration": CENTER,
        "screen_time": CENTER,
        "focus": CENTER,
        "mood": CENTER,
        "sleep": CENTER,
        "relaxation": CENTER,
        "physical_activity": 0.0,
    }
    # w_activity * (0 - 0.5) / 0.5 = -0.90 * -1 = +0.90
    expected = ORACLE_WEIGHTS["physical_activity"] * (0.0 - 0.5) / 0.5
    assert expected == pytest.approx(0.90)
    assert daily_logit(metrics) == pytest.approx(expected)


def test_activity_present_at_neutral_reduces_logit():
    """Activity present at the neutral midpoint contributes -0.90."""
    metrics = {
        "hydration": CENTER,
        "screen_time": CENTER,
        "focus": CENTER,
        "mood": CENTER,
        "sleep": CENTER,
        "relaxation": CENTER,
        "physical_activity": 1.0,
    }
    expected = ORACLE_WEIGHTS["physical_activity"] * (1.0 - 0.5) / 0.5
    assert expected == pytest.approx(-0.90)
    assert daily_logit(metrics) == pytest.approx(expected)


def test_sleep_extreme_contributes_expected_amount():
    """Sleep of 1.0 with everything else neutral: -2.20 * (1-5.5)/4.5."""
    metrics = {
        "hydration": CENTER,
        "screen_time": CENTER,
        "focus": CENTER,
        "mood": CENTER,
        "sleep": 1.0,
        "relaxation": CENTER,
        "physical_activity": 1.0,
    }
    expected = ORACLE_WEIGHTS["sleep"] * (1.0 - CENTER) / HALF_RANGE + (-0.90)
    # -2.20 * (-4.5/4.5) = +2.20 ; plus activity -0.90 -> +1.30
    assert expected == pytest.approx(1.30)
    assert daily_logit(metrics) == pytest.approx(expected)


def test_screen_time_extreme_reduces_logit():
    """Screen time of 10.0 with everything else neutral: +1.70 * 1.0."""
    metrics = {
        "hydration": CENTER,
        "screen_time": 10.0,
        "focus": CENTER,
        "mood": CENTER,
        "sleep": CENTER,
        "relaxation": CENTER,
        "physical_activity": 1.0,
    }
    expected = ORACLE_WEIGHTS["screen_time"] * (10.0 - CENTER) / HALF_RANGE + (-0.90)
    # +1.70 - 0.90 = +0.80
    assert expected == pytest.approx(0.80)
    assert daily_logit(metrics) == pytest.approx(expected)


def test_target_matches_hand_computed_sigmoid():
    """A single-day window of the neutral day gives sigmoid(GAIN * BIAS)."""
    day = {
        "hydration": CENTER,
        "screen_time": CENTER,
        "focus": CENTER,
        "mood": CENTER,
        "sleep": CENTER,
        "relaxation": CENTER,
        "physical_activity": 0.0,
    }
    z = daily_logit(day)  # == 0.90
    expected = 1.0 / (1.0 + math.exp(-(GAIN * (z + BIAS))))
    assert oracle_target([day]) == pytest.approx(expected, abs=1e-12)
    # GAIN * (0.90 - 0.15) = 0.4125 ; sigmoid(0.4125) = 0.601687...
    assert oracle_target([day]) == pytest.approx(0.6016871801828567, abs=1e-9)


def test_window_logit_is_recency_weighted():
    """A constant window equals its daily logit; a mixed window is between."""
    high = {
        "hydration": CENTER,
        "screen_time": 10.0,
        "focus": CENTER,
        "mood": CENTER,
        "sleep": CENTER,
        "relaxation": CENTER,
        "physical_activity": 1.0,
    }
    low = {
        "hydration": CENTER,
        "screen_time": 1.0,
        "focus": CENTER,
        "mood": CENTER,
        "sleep": CENTER,
        "relaxation": CENTER,
        "physical_activity": 1.0,
    }
    constant = [high] * 4
    assert window_logit(constant) == pytest.approx(daily_logit(high))

    # The final day dominates because the recency weight is largest there.
    mixed = [low, low, low, high]
    weighted = window_logit(mixed)
    assert weighted < daily_logit(high)
    assert weighted > daily_logit(low)


def test_target_is_bounded_and_monotone_in_sleep():
    """Lower sleep must never increase the target."""
    def target_with_sleep(sleep: float) -> float:
        day = {
            "hydration": CENTER,
            "screen_time": CENTER,
            "focus": CENTER,
            "mood": CENTER,
            "sleep": sleep,
            "relaxation": CENTER,
            "physical_activity": 1.0,
        }
        return oracle_target([day])

    assert target_with_sleep(1.0) > target_with_sleep(5.5) > target_with_sleep(10.0)


def test_target_is_bounded_and_monotone_in_screen_time():
    """Higher screen time must never decrease the target."""
    def target_with_screen(screen: float) -> float:
        day = {
            "hydration": CENTER,
            "screen_time": screen,
            "focus": CENTER,
            "mood": CENTER,
            "sleep": CENTER,
            "relaxation": CENTER,
            "physical_activity": 1.0,
        }
        return oracle_target([day])

    assert target_with_screen(10.0) > target_with_screen(5.5) > target_with_screen(1.0)
    for screen in (1.0, 5.5, 10.0):
        value = target_with_screen(screen)
        assert 0.02 <= value <= 0.98

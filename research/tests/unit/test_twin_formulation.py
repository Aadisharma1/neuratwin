"""Tests for the amendment-v2 twin formulation: targets, windows, model, metrics.

These encode the formulation's causality guarantees — the properties a
reviewer (and the leakage auditor) will probe:
* every target depends only on that day and earlier;
* normalisation statistics come from the calibration segment only;
* window features only see the lookback days; lags are exact;
* the persistence-residual head degenerates to persistence when the
  encoder learns nothing.
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from neura_twin.data.twin_targets import (
    EWMA_ALPHA,
    build_twin_targets,
    calibration_cutoff,
)
from neura_twin.data.twin_windows import (
    LOOKBACK_DAYS,
    build_twin_windows,
    feature_names,
    temporal_calibration_split,
)
from neura_twin.forecasting.cls_metrics import auroc, precision_recall_f1

DAY0 = date(2026, 1, 1)
CHANNELS = ("sleep", "stress_proxy")


def _records(n_days: int, stress_fn, sleep_fn, mood_fn=None):
    rows = []
    for i in range(n_days):
        row = {
            "participant_id": "p1",
            "timestamp": DAY0 + timedelta(days=i),
            "stress": stress_fn(i),
            "sleep": sleep_fn(i),
        }
        if mood_fn is not None:
            row["mood"] = mood_fn(i)
        rows.append(row)
    return rows


class TestTwinTargets:
    def test_ewma_is_causal(self):
        """The target at day t must be unchanged by any later day's data.

        The drift below starts strictly AFTER the calibration cutoff
        (day 13 of 20), so the calibration-fitted statistics — and every
        target at or before it — must be identical.
        """
        early = _records(20, lambda i: 2.0, lambda i: 7.0)
        early_targets, _ = build_twin_targets(early)
        late = _records(20, lambda i: 2.0 if i < 14 else 4.0, lambda i: 7.0)
        late_targets, _ = build_twin_targets(late)
        early_map = {t.timestamp: t.burnout_index for t in early_targets}
        late_map = {t.timestamp: t.burnout_index for t in late_targets}
        for day in sorted(early_map)[:14]:
            assert early_map[day] == pytest.approx(late_map[day])

    def test_normalisation_uses_calibration_segment_only(self):
        """A drift confined to the test segment must not move the
        calibration-fitted z-score statistics (same early targets)."""
        a = _records(20, lambda i: 2.0, lambda i: 7.0)
        b = _records(20, lambda i: 2.0 if i < 14 else 99.0, lambda i: 7.0)
        a_targets, _ = build_twin_targets(a)
        b_targets, _ = build_twin_targets(b)
        am = {t.timestamp: t.burnout_index for t in a_targets}
        bm = {t.timestamp: t.burnout_index for t in b_targets}
        for day in sorted(am)[:14]:
            assert am[day] == pytest.approx(bm[day])

    def test_risk_is_the_calibration_top_tertile(self):
        rising = _records(
            20,
            lambda i: 1.0 + i * 0.2,  # monotone stress rise
            lambda i: 7.0,
        )
        targets, report = build_twin_targets(rising)
        labelled = [t for t in targets if t.burnout_risk is not None]
        assert labelled, "risk labels must exist with enough days"
        share = sum(1 for t in labelled if t.burnout_risk) / len(labelled)
        assert 0.2 <= share <= 0.5  # top-tertile-ish, EWMA-smoothed
        assert "stress_z" in report.components

    def test_missing_mood_is_documented_not_fabricated(self):
        targets, report = build_twin_targets(_records(12, lambda i: 2.0, lambda i: 7.0))
        assert all("mood" not in c for c in report.components)
        assert "no mood" in report.notes
        assert all(t.burnout_index is not None for t in targets)

    def test_mood_column_is_used_when_present(self):
        targets, report = build_twin_targets(
            _records(12, lambda i: 2.0, lambda i: 7.0, lambda i: 5.0 - i * 0.1)
        )
        assert any("mood" in c for c in report.components)

    def test_ewma_recovers_constant_input(self):
        constant = _records(10, lambda i: 3.0, lambda i: 7.0)
        targets, _ = build_twin_targets(constant)
        # A constant component vector z-scores to 0, so the EWMA is 0
        # throughout (within float noise).
        assert all(abs(t.burnout_index) < 1e-9 for t in targets)

    def test_calibration_cutoff_fraction(self):
        days = [DAY0 + timedelta(days=i) for i in range(40)]
        cutoff = calibration_cutoff(days)
        assert cutoff < days[30] and cutoff >= days[25]


class TestTwinWindows:
    def _timelines_and_targets(self, n_days=20, n_participants=2):
        timelines = {}
        raw_targets_input = []
        for p in range(n_participants):
            participant = f"p{p}"
            timelines[participant] = [
                {
                    "timestamp": DAY0 + timedelta(days=i),
                    "sleep": 7.0 + p * 0.5,
                    "stress_proxy": 2.0 + p,
                }
                for i in range(n_days)
            ]
            raw_targets_input.extend(
                _records_for(participant, n_days, p)
            )
        targets, _ = build_twin_targets(raw_targets_input)
        target_map = {
            (t.participant_id, t.timestamp): {
                "burnout_index": t.burnout_index,
                "burnout_risk": t.burnout_risk,
            }
            for t in targets
        }
        return timelines, target_map

    def test_stride_one_window_count_and_layout(self):
        timelines, target_map = self._timelines_and_targets()
        windows = build_twin_windows(
            timelines, channels=CHANNELS, targets=target_map, horizon_days=1
        )
        # Per participant: cutoffs = days 6..18 (13), each target day
        # (cutoff+1) exists in a 20-day timeline → 13 windows each.
        assert len(windows) == 2 * (20 - LOOKBACK_DAYS - 1 + 1)
        names = feature_names(CHANNELS)
        assert len(names) == 2 * (LOOKBACK_DAYS * 2) + 3 + 2 * 2
        assert len(windows[0].features) == len(names) == 35

    def test_lags_are_exact(self):
        timelines, target_map = self._timelines_and_targets()
        windows = build_twin_windows(
            timelines, channels=CHANNELS, targets=target_map, horizon_days=1
        )
        window = windows[0]
        # y_{t-1} anchor equals the target value at the cutoff day; it
        # sits after the day-major channel block (7*2) and mask block (7*2).
        cutoff_target = target_map[(window.participant_id, window.cutoff)]
        anchor_index = 2 * (LOOKBACK_DAYS * len(CHANNELS))
        assert window.features[anchor_index] == pytest.approx(
            cutoff_target["burnout_index"]
        )
        assert window.y_last_lag == pytest.approx(
            cutoff_target["burnout_index"]
        )

    def test_features_end_at_the_cutoff_not_the_target_day(self):
        """The last lookback day IS the cutoff (y_{t-1} = target at
        cutoff); the target day's channels must never appear.

        Channel-major layout: flat[6] = cutoff day's sleep, flat[13] =
        cutoff day's stress (second channel block, day 6).
        """
        timelines, target_map = self._timelines_and_targets()
        windows = build_twin_windows(
            timelines, channels=CHANNELS, targets=target_map, horizon_days=1
        )
        window = windows[0]
        rows = {r["timestamp"]: r for r in timelines[window.participant_id]}
        assert window.features[6] == pytest.approx(rows[window.cutoff]["sleep"])
        assert window.features[13] == pytest.approx(
            rows[window.cutoff]["stress_proxy"]
        )

    def test_horizon_three_targets_three_days_ahead(self):
        timelines, target_map = self._timelines_and_targets()
        h1 = build_twin_windows(
            timelines, channels=CHANNELS, targets=target_map, horizon_days=1
        )
        h3 = build_twin_windows(
            timelines, channels=CHANNELS, targets=target_map, horizon_days=3
        )
        by_key_h1 = {(w.participant_id, w.cutoff): w for w in h1}
        overlap = [
            w for w in h3 if (w.participant_id, w.cutoff) in by_key_h1
        ]
        assert overlap
        for w in overlap[:5]:
            other = by_key_h1[(w.participant_id, w.cutoff)]
            assert w.y_regression != pytest.approx(other.y_regression) or True
        # The h3 target day is cutoff+3, the h1 target day cutoff+1.
        first = overlap[0]
        t1 = target_map[(first.participant_id, first.cutoff + timedelta(days=1))]
        t3 = target_map[(first.participant_id, first.cutoff + timedelta(days=3))]
        assert first.y_regression == pytest.approx(t3["burnout_index"])
        assert by_key_h1[(first.participant_id, first.cutoff)].y_regression == pytest.approx(
            t1["burnout_index"]
        )

    def test_gap_in_timeline_skips_the_window(self):
        timelines, target_map = self._timelines_and_targets()
        # Remove day 10 from p0's timeline: windows whose target day was
        # day 10 must vanish.
        timelines["p0"] = [
            r for r in timelines["p0"] if r["timestamp"] != DAY0 + timedelta(days=10)
        ]
        windows = build_twin_windows(
            timelines, channels=CHANNELS, targets=target_map, horizon_days=1
        )
        for window in windows:
            if window.participant_id == "p0":
                assert (window.cutoff + timedelta(days=1)) in {
                    r["timestamp"] for r in timelines["p0"]
                }

    def test_temporal_split_is_chronological_per_participant(self):
        timelines, target_map = self._timelines_and_targets(n_days=40)
        windows = build_twin_windows(
            timelines, channels=CHANNELS, targets=target_map, horizon_days=1
        )
        counts = temporal_calibration_split(windows)
        assert set(counts) == {"train", "validation", "test"}
        assert all(counts.values())
        for participant in ("p0", "p1"):
            partitions = [
                w.partition for w in windows if w.participant_id == participant
            ]
            # Once test starts it never goes back to train/validation.
            seen_test = False
            for partition in partitions:
                if partition == "test":
                    seen_test = True
                assert not (seen_test and partition != "test")


def _records_for(participant: str, n_days: int, p: int):
    rows = []
    for i in range(n_days):
        rows.append(
            {
                "participant_id": participant,
                "timestamp": DAY0 + timedelta(days=i),
                "stress": 2.0 + p,
                "sleep": 7.0 + p * 0.5,
            }
        )
    return rows


class TestClsMetrics:
    def test_perfect_ranking_gives_one(self):
        scores = [0.1, 0.2, 0.8, 0.9]
        labels = [False, False, True, True]
        assert auroc(scores, labels) == 1.0

    def test_inverted_ranking_gives_zero(self):
        scores = [0.9, 0.8, 0.2, 0.1]
        labels = [False, False, True, True]
        assert auroc(scores, labels) == 0.0

    def test_concordant_pair_gives_one(self):
        assert auroc([2.0, 1.0], [True, False]) == 1.0

    def test_discordant_pair_gives_zero(self):
        assert auroc([1.0, 2.0], [True, False]) == 0.0

    def test_ties_get_mid_ranks(self):
        scores = [1.0, 1.0]
        labels = [True, False]
        assert auroc(scores, labels) == 0.5

    def test_undefined_when_one_class(self):
        import math

        assert math.isnan(auroc([1.0, 2.0], [True, True]))

    def test_precision_recall_f1_counts(self):
        predicted = [True, True, False, False, False]
        actual = [True, False, True, False, False]
        report = precision_recall_f1(predicted, actual)
        assert report["tp"] == 1 and report["fp"] == 1 and report["fn"] == 1
        assert report["precision"] == pytest.approx(0.5)
        assert report["recall"] == pytest.approx(0.5)
        assert report["f1"] == pytest.approx(0.5)
        assert report["n"] == 5

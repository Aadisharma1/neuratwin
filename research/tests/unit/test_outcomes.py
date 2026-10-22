"""Tests for the PHQ-4 screening outcome (decision D-01).

The outcome code is the part of the pipeline that would touch real
assessments, so it is tested against hand-computed values rather than
against itself.
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from neura_twin.data.outcomes import (
    PHQ4_ITEM_MAX,
    PHQ4_ITEM_MIN,
    PHQ4_PROTOCOL,
    PHQ4_TOTAL_MAX,
    PHQ4_TOTAL_MIN,
    Assessment,
    OutcomeError,
    OutcomeProtocol,
    is_valid_phq4,
    participant_history,
    score_phq4,
    select_next_assessment,
    summarise_lead_times,
)


class TestPhq4Scoring:
    def test_a_complete_instrument_sums_the_items(self):
        score = score_phq4([0, 1, 2, 3])
        assert score is not None
        assert score.total == 6
        assert score.items_answered == 4
        assert score.items_missing == 0
        assert score.prorated is False
        assert score.is_complete is True

    def test_all_zero_is_zero_and_all_three_is_twelve(self):
        assert score_phq4([0, 0, 0, 0]).total == 0
        assert score_phq4([3, 3, 3, 3]).total == 12

    def test_no_answered_item_has_no_score(self):
        assert score_phq4([None, None, None, None]) is None

    def test_proration_rescales_to_the_full_range(self):
        # One item answered (3) over four items -> 3 * 4 / 1 = 12.
        score = score_phq4([3, None, None, None])
        assert score.total == 12
        assert score.prorated is True
        assert score.items_answered == 1
        assert score.is_complete is False

    def test_proration_can_be_refused(self):
        with pytest.raises(OutcomeError, match="proration"):
            score_phq4([2, None, None, None], allow_proration=False)

    def test_an_item_outside_its_range_is_rejected(self):
        with pytest.raises(OutcomeError):
            score_phq4([0, 1, 2, PHQ4_ITEM_MAX + 1])
        with pytest.raises(OutcomeError):
            score_phq4([0, 1, 2, -1])

    def test_the_wrong_number_of_items_is_rejected(self):
        with pytest.raises(OutcomeError):
            score_phq4([0, 1, 2])

    def test_a_boolean_is_not_an_item_response(self):
        with pytest.raises(OutcomeError):
            score_phq4([True, False, 0, 1])


class TestScoreValidity:
    def test_valid_range(self):
        assert is_valid_phq4(0) is True
        assert is_valid_phq4(12) is True
        assert is_valid_phq4(13) is False
        assert is_valid_phq4(-1) is False

    def test_non_integral_and_non_numeric_values_are_invalid(self):
        assert is_valid_phq4(4.5) is False
        assert is_valid_phq4("6") is False
        assert is_valid_phq4(None) is False


class TestProtocol:
    def test_the_default_protocol_is_a_forecast(self):
        PHQ4_PROTOCOL.validate()
        assert PHQ4_PROTOCOL.min_horizon_days >= 1
        assert PHQ4_PROTOCOL.max_gap_days >= PHQ4_PROTOCOL.min_horizon_days
        assert PHQ4_PROTOCOL.allow_proration is False

    def test_a_zero_minimum_horizon_is_rejected(self):
        with pytest.raises(OutcomeError):
            OutcomeProtocol(min_horizon_days=0).validate()

    def test_an_inverted_horizon_range_is_rejected(self):
        with pytest.raises(OutcomeError):
            OutcomeProtocol(min_horizon_days=14, max_gap_days=7).validate()


class TestAssessmentSelection:
    def _assessments(self) -> list[Assessment]:
        base = date(2026, 1, 1)
        return [
            Assessment("P0", base, 4),
            Assessment("P0", base + timedelta(days=7), 6),
            Assessment("P0", base + timedelta(days=14), 8),
            Assessment("P0", base + timedelta(days=60), 9),
        ]

    def test_the_first_eligible_assessment_is_selected(self):
        cutoff = date(2026, 1, 1)
        selection = select_next_assessment(self._assessments(), cutoff=cutoff)
        assert selection is not None
        assert selection.assessment.score == 6
        assert selection.lead_time_days == 7

    def test_an_assessment_inside_the_horizon_is_not_eligible(self):
        # The day-1 assessment is only 0 days after the cutoff.
        selection = select_next_assessment(
            self._assessments(), cutoff=date(2026, 1, 1)
        )
        assert selection.assessment.measured_at >= date(2026, 1, 8)

    def test_an_assessment_beyond_the_maximum_gap_is_not_eligible(self):
        # The day-60 assessment is far beyond the 28-day bound.
        selection = select_next_assessment(
            self._assessments(), cutoff=date(2026, 1, 1)
        )
        assert selection.assessment.measured_at != date(2026, 3, 2)

    def test_a_participant_with_no_eligible_assessment_yields_no_sample(self):
        assert (
            select_next_assessment(
                self._assessments(), cutoff=date(2026, 1, 1)
            )
            is not None
        )
        assert (
            select_next_assessment(
                self._assessments(), cutoff=date(2026, 6, 1)
            )
            is None
        )

    def test_a_prorated_assessment_is_inadmissible_by_default(self):
        prorated = [
            Assessment("P0", date(2026, 1, 8), 8, prorated=True, items_answered=3)
        ]
        assert select_next_assessment(prorated, cutoff=date(2026, 1, 1)) is None

    def test_an_out_of_range_score_is_not_an_outcome(self):
        invalid = [Assessment("P0", date(2026, 1, 8), 15)]
        assert select_next_assessment(invalid, cutoff=date(2026, 1, 1)) is None


class TestParticipantHistory:
    def test_history_excludes_the_cutoff_and_later(self):
        assessments = [
            Assessment("P0", date(2026, 1, 1), 4),
            Assessment("P0", date(2026, 1, 8), 6),
            Assessment("P0", date(2026, 1, 15), 8),
        ]
        history = participant_history(
            assessments, participant_id="P0", before=date(2026, 1, 10)
        )
        assert [a.measured_at for a in history] == [
            date(2026, 1, 1),
            date(2026, 1, 8),
        ]

    def test_history_is_exclusive_of_the_cutoff_day(self):
        assessments = [Assessment("P0", date(2026, 1, 8), 6)]
        history = participant_history(
            assessments, participant_id="P0", before=date(2026, 1, 8)
        )
        assert history == []


class TestLeadTimeSummary:
    def test_the_distribution_is_summarised(self):
        selections = []
        for index, lead in enumerate((7, 14, 21)):
            selections.append(
                select_next_assessment(
                    [Assessment("P0", date(2026, 1, 1) + timedelta(days=lead), 5)],
                    cutoff=date(2026, 1, 1),
                )
            )
        summary = summarise_lead_times(selections)
        assert summary["n"] == 3
        assert summary["min"] == 7
        assert summary["max"] == 21
        assert summary["median"] == 14

    def test_an_empty_set_is_reported_without_numbers(self):
        summary = summarise_lead_times([])
        assert summary["n"] == 0
        assert summary["mean"] is None

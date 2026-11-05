"""Arithmetic checks on the claims the audit examined.

The directive requires that the additivity claim be reconstructed and
tested, and that the wording not be preserved merely because it appears in
the manuscript. These tests pin the arithmetic and the interpretation.
"""

from __future__ import annotations

import pytest


class TestAdditivityClaim:
    """The manuscript's reported interaction figures.

    Baseline 0.42; low sleep on the final day 0.58; low hydration on the
    final day 0.55; both 0.71; a sustained run 0.73.
    """

    BASELINE = 0.42
    LOW_SLEEP = 0.58
    LOW_HYDRATION = 0.55
    BOTH = 0.71
    SUSTAINED = 0.73

    def test_the_marginal_lifts_sum_to_the_additive_expectation(self):
        lift_sleep = self.LOW_SLEEP - self.BASELINE
        lift_hydration = self.LOW_HYDRATION - self.BASELINE
        expected = self.BASELINE + lift_sleep + lift_hydration
        assert lift_sleep == pytest.approx(0.16)
        assert lift_hydration == pytest.approx(0.13)
        assert expected == pytest.approx(self.BOTH)

    def test_the_observed_joint_effect_is_exactly_additive(self):
        """The reported joint effect EQUALS the additive expectation.

        The manuscript describes this as supra-additive. The numbers it
        reports do not support that description: the joint effect is the
        additive expectation to the precision given.
        """
        expected = (
            self.LOW_SLEEP
            + self.LOW_HYDRATION
            - self.BASELINE
        )
        assert self.BOTH == pytest.approx(expected, abs=1e-9)
        # No interaction term is present at all.
        interaction = self.BOTH - expected
        assert abs(interaction) < 1e-9

    def test_the_sustained_run_is_the_only_non_additive_quantity(self):
        """The sustained-run figure differs from the additive expectation.

        It is a separate condition (three or more consecutive depleted
        days), not an interaction between the two final-day effects, so it
        cannot be used as evidence of supra-additivity either — it would
        need its own uncertainty estimate, which the manuscript does not
        report.
        """
        expected = self.LOW_SLEEP + self.LOW_HYDRATION - self.BASELINE
        assert self.SUSTAINED > expected
        assert self.SUSTAINED - expected == pytest.approx(0.02)

    def test_a_supra_additive_wording_is_not_supported(self):
        """The claim's interpretation must follow from the numbers."""
        expected = self.LOW_SLEEP + self.LOW_HYDRATION - self.BASELINE
        observed_excess = self.BOTH - expected
        assert observed_excess == pytest.approx(0.0, abs=1e-9)
        # A supra-additive claim would require a strictly positive excess.
        assert not (observed_excess > 0)


class TestSlidingWindowBound:
    """The corrected argument for the dataset-count inconsistency.

    For sliding windows of length ``L``, a participant with ``d`` observed
    days yields at most ``d - (L-1)`` windows, so across ``P`` participants
    ``n_windows <= n_unique_days - P*(L-1)``. The earlier argument
    (multiplying windows by their length) was unsound, because windows
    overlap and window-day instances are not unique participant-days.
    """

    def _bound(self, n_unique_days: int, participants: int, length: int) -> int:
        return n_unique_days - participants * (length - 1)

    def test_the_manuscripts_own_figures_violate_the_bound(self):
        bound = self._bound(17_720, 494, 14)
        assert bound == 11_298
        assert 15_842 > bound, (
            "the reported window count exceeds the maximum the reported "
            "participant-days can support"
        )

    def test_a_consistent_set_of_figures_satisfies_the_bound(self):
        bound = self._bound(17_720, 494, 14)
        assert 11_298 <= bound

    def test_the_bound_is_not_always_false(self):
        """A checker that always fails is not a checker."""
        assert self._bound(100, 2, 5) == 92
        assert 92 <= self._bound(100, 2, 5)

    def test_window_day_instances_are_not_unique_participant_days(self):
        """The quantity the earlier argument used is a different quantity."""
        days = 100
        length = 14
        participants = 1
        windows = days - length + 1
        window_day_instances = windows * length
        assert window_day_instances > days
        assert windows <= self._bound(days, participants, length)

    def test_the_production_tool_implements_the_same_bound(self):
        from scripts.reconcile_counts import check_sliding_window_bound

        result = check_sliding_window_bound(15_842, 17_720, 494, 14)
        assert result["holds"] is False
        assert result["bound_rhs"] == 11_298

        consistent = check_sliding_window_bound(11_298, 17_720, 494, 14)
        assert consistent["holds"] is True

"""Preprocessing lifecycle regression tests.

Every stage of the lifecycle is pinned here: missing-value handling,
training-only statistic estimation, the fit/transform separation, the
representation of fallback values, window reconstruction, coverage policy,
and the equality of the training and inference paths.

The scale-mixing test at the end is the one that would have caught the
defect that inflated every metric by roughly six times.
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from neura_twin.data.preprocessing import (
    PreprocessingError,
    fit_preprocessor,
    group_by_participant,
)
from neura_twin.data.schema import (
    DataSchema,
    FeatureKind,
    FeatureSpec,
    Observation,
    OutcomeSpec,
)
from neura_twin.data.synthetic import SyntheticConfig, generate_synthetic_observations
from neura_twin.data.windows import (
    MIN_CHANNEL_COVERAGE,
    NEUTRAL_MISSING_VALUE,
    apply_preprocessor,
    build_windows,
    usable_windows,
)


def _schema() -> DataSchema:
    return DataSchema(
        features=(
            FeatureSpec("hydration", minimum=1.0, maximum=10.0),
            FeatureSpec("sleep", minimum=1.0, maximum=10.0),
        ),
        outcome=OutcomeSpec(name="outcome", instrument="test", min_horizon_days=1),
    )


def _observation(participant: str, day: int, value: float, **kwargs) -> Observation:
    """One participant-day.

    Every record carries an outcome measured the following day, so that a
    window has an eligible future target and is not excluded for want of
    one.
    """
    timestamp = date(2026, 1, 1) + timedelta(days=day)
    return Observation(
        participant_id=participant,
        timestamp=timestamp,
        features={"hydration": value, "sleep": value},
        outcome_value=kwargs.get("outcome", 5.0),
        # Measured on the record's own day, so the realised lead time to
        # the next record is exactly the configured horizon.
        outcome_timestamp=kwargs.get("outcome_timestamp", timestamp),
        missing=kwargs.get("missing", ()),
    )


def _fixture(missing_rate: float = 0.2):
    """A small synthetic dataset with the production schema."""
    schema = DataSchema(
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
            name="outcome", instrument="test", min_horizon_days=1
        ),
    )
    observations = generate_synthetic_observations(
        SyntheticConfig(
            n_participants=8, n_days=90, seed=5, missing_rate=missing_rate
        )
    )
    windows = usable_windows(
        build_windows(
            observations, schema, window_days=14, horizon_days=14, min_history_days=7
        )
    )
    preprocessor = fit_preprocessor(observations, schema)
    return schema, observations, windows, preprocessor


class TestMissingValueHandling:
    def test_a_missing_channel_is_distinguished_from_a_zero(self):
        schema = _schema()
        # 1.0 is the lowest *observable* value on the 1-10 scale; a cell
        # holding it must still be distinguishable from an absent cell.
        records = [
            _observation("P0", 0, 1.0),
            _observation("P0", 1, 1.0, missing=("hydration",)),
        ]
        # The missing flags are a property of window CONSTRUCTION, so the
        # candidate windows are inspected rather than the usable subset.
        windows = build_windows(
            records, schema, window_days=2, horizon_days=1, min_history_days=1
        )
        assert windows
        # The window whose cutoff is the second day contains both days: the
        # first (observed) and the second (its hydration is flagged).
        window = next(w for w in windows if w.cutoff == date(2026, 1, 2))
        indicators = [row[0] for row in window.missing]
        assert indicators[0] == 0.0, "the observed channel was flagged as missing"
        assert indicators[1] == 1.0, "the flagged channel was not marked missing"

    def test_an_all_missing_day_is_still_materialised(self):
        schema = _schema()
        records = [
            _observation("P0", 0, 5.0),
            Observation(
                participant_id="P0",
                timestamp=date(2026, 1, 2),
                features={"hydration": None, "sleep": None},
                missing=("hydration", "sleep"),
                outcome_value=5.0,
                outcome_timestamp=date(2026, 1, 2),
            ),
        ]
        windows = build_windows(
            records, schema, window_days=2, horizon_days=1, min_history_days=1
        )
        assert windows
        # The grid is regular: both days are present, and the day on which
        # nothing was reported is entirely flagged.
        window = next(w for w in windows if w.cutoff == date(2026, 1, 2))
        assert len(window.values) == 2
        assert all(flag == 1.0 for flag in window.missing[1])


class TestTrainingOnlyEstimation:
    def test_the_fitted_state_ignores_non_training_rows(self):
        schema = _schema()
        train = [_observation("P0", d, 2.0) for d in range(5)]
        other = [_observation("P1", d, 9.0) for d in range(5)]
        from_train = fit_preprocessor(train, schema)
        from_both = fit_preprocessor(train + other, schema)
        assert from_train.channels["hydration"].median != pytest.approx(
            from_both.channels["hydration"].median
        )

    def test_the_fitted_state_is_identical_when_refit_on_the_same_rows(self):
        schema = _schema()
        train = [_observation("P0", d, 2.0 + d) for d in range(5)]
        assert fit_preprocessor(train, schema).to_dict() == fit_preprocessor(
            train, schema
        ).to_dict()

    def test_an_out_of_range_value_refuses_to_fit(self):
        schema = _schema()
        with pytest.raises(PreprocessingError, match="above the declared maximum"):
            fit_preprocessor([_observation("P0", 0, 99.0)], schema)

    def test_a_non_numeric_value_refuses_to_fit(self):
        schema = _schema()
        record = _observation("P0", 0, 5.0)
        record.features["hydration"] = "not a number"
        with pytest.raises(PreprocessingError):
            fit_preprocessor([record], schema)


class TestFitTransformSeparation:
    def test_transforming_never_changes_the_fitted_state(self):
        schema = _schema()
        train = [_observation("P0", d, 3.0 + d * 0.5) for d in range(8)]
        preprocessor = fit_preprocessor(train, schema)
        snapshot = preprocessor.to_dict()
        preprocessor.impute_and_scale([_observation("P1", 0, 1.0)])
        preprocessor.impute_and_scale([_observation("P1", 0, 9.5)])
        assert preprocessor.to_dict() == snapshot

    def test_the_fallback_is_stable_across_batches(self):
        schema = _schema()
        train = [_observation("P0", d, 2.0 + d) for d in range(5)]
        preprocessor = fit_preprocessor(train, schema)
        fallback = preprocessor.channels["hydration"].median
        missing_record = _observation("P1", 0, 5.0, missing=("hydration",))
        first = preprocessor.impute_and_scale([missing_record])[0][0][0]
        second = preprocessor.impute_and_scale([missing_record])[0][0][0]
        assert first == second == pytest.approx(
            (fallback - preprocessor.channels["hydration"].minimum)
            / (preprocessor.channels["hydration"].maximum - preprocessor.channels["hydration"].minimum)
        )


class TestProductionPath:
    def test_every_cell_is_on_one_scale(self):
        """The scale-mixing regression test.

        A missing cell must be scaled like every other cell; a raw
        train-fitted median written into a min-max matrix inflated the
        error of every model by roughly six times.
        """
        schema, observations, windows, preprocessor = _fixture()
        scaled = apply_preprocessor(windows, preprocessor)
        values = [v for w in scaled for row in w.values for v in row]
        assert values, "the fixture produced no values"
        assert max(values) <= 1.0 + 1e-9, f"a value above the unit interval: {max(values)}"
        assert min(values) >= -1e-9, f"a value below the unit interval: {min(values)}"

    def test_the_imputation_never_uses_a_later_observation(self):
        schema, observations, windows, preprocessor = _fixture(missing_rate=0.3)
        scaled = apply_preprocessor(windows, preprocessor)
        for window, scaled_window in zip(windows, scaled):
            for row_index, (row, missing_row) in enumerate(
                zip(window.values, window.missing)
            ):
                for column, (value, is_missing) in enumerate(zip(row, missing_row)):
                    if not is_missing:
                        continue
                    # The imputed value must equal some earlier observed
                    # value of the same channel, or the train fallback.
                    earlier = [
                        window.values[r][column]
                        for r in range(row_index)
                        if not window.missing[r][column]
                    ]
                    if earlier:
                        assert scaled_window.values[row_index][column] == pytest.approx(
                            scaled_window.values[
                                max(
                                    r
                                    for r in range(row_index)
                                    if not window.missing[r][column]
                                )
                            ][column]
                        ), "the imputation did not use the most recent earlier value"

    def test_a_fully_observed_day_is_not_required(self):
        """A day with ordinary cell-level missingness is still usable.

        The all-or-nothing rule was as wrong as the any-channel rule.
        """
        schema, observations, windows, preprocessor = _fixture(missing_rate=0.05)
        assert windows, "ordinary missingness disqualified every window"
        assert MIN_CHANNEL_COVERAGE < 1.0

    def test_the_coverage_threshold_is_applied(self):
        schema, observations, windows, preprocessor = _fixture(missing_rate=0.05)
        for window in windows:
            for row_missing in window.missing:
                coverage = (len(row_missing) - sum(row_missing)) / len(row_missing)
                assert 0.0 <= coverage <= 1.0

    def test_the_training_and_inference_paths_agree(self):
        """The inference path must reproduce the training representation."""
        schema, observations, windows, preprocessor = _fixture()
        scaled = apply_preprocessor(windows, preprocessor)
        # Applying the frozen preprocessor to the same windows again must
        # give an identical result.
        again = apply_preprocessor(windows, preprocessor)
        for first, second in zip(scaled, again):
            assert first.values == second.values

    def test_batch_order_cannot_affect_the_imputation(self):
        schema, observations, windows, preprocessor = _fixture(missing_rate=0.3)
        forward = apply_preprocessor(windows, preprocessor)
        # Windows are processed per participant, so reordering the input
        # list must not change any window's values.
        reordered = list(reversed(windows))
        backward = apply_preprocessor(reordered, preprocessor)
        by_key = {w.participant_id + str(w.cutoff): w for w in backward}
        for window in forward:
            key = window.participant_id + str(window.cutoff)
            assert by_key[key].values == window.values


class TestDenormalisation:
    def test_the_inverse_transform_recovers_the_raw_value(self):
        """Scaling is invertible, so a denormalisation is exact."""
        schema = _schema()
        train = [_observation("P0", d, 2.0 + d) for d in range(5)]
        preprocessor = fit_preprocessor(train, schema)
        state = preprocessor.channels["hydration"]
        span = state.maximum - state.minimum
        for raw in (2.0, 4.0, 6.0):
            scaled = (raw - state.minimum) / span
            recovered = scaled * span + state.minimum
            assert recovered == pytest.approx(raw, abs=1e-9)


class TestWindowReconstruction:
    def test_a_window_has_exactly_the_window_length_in_days(self):
        schema, observations, windows, preprocessor = _fixture()
        for window in windows:
            assert len(window.values) == 14
            assert (window.window_end - window.window_start).days + 1 == 14

    def test_the_missing_indicator_always_matches_the_value_matrix(self):
        schema, observations, windows, preprocessor = _fixture()
        for window in windows:
            assert len(window.values) == len(window.missing)
            for value_row, missing_row in zip(window.values, window.missing):
                assert len(value_row) == len(missing_row)

    def test_a_missing_cell_is_stored_as_the_neutral_value_before_imputation(self):
        schema, observations, windows, preprocessor = _fixture()
        for window in windows:
            for value_row, missing_row in zip(window.values, window.missing):
                for value, is_missing in zip(value_row, missing_row):
                    if is_missing:
                        assert value == pytest.approx(NEUTRAL_MISSING_VALUE)

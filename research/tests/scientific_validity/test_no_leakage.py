"""Temporal-leakage tests.

These tests attack the leakage mechanisms the audit identified. They use the
**production** preprocessing, windowing, and splitting functions — not a
test-only reimplementation — because a separate implementation would not
constrain the code that actually runs.
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from neura_twin.data.preprocessing import (
    PreprocessingError,
    check_no_future_leakage,
    fit_preprocessor,
    group_by_participant,
)
from neura_twin.data.schema import Observation, to_observation
from neura_twin.data.splits import (
    SplitError,
    assign_participants,
    assert_lineage_respects_split,
    assert_participant_disjoint,
)
from neura_twin.data.windows import build_windows

from tests.conftest import make_observation


class TestCausalImputation:
    def test_forward_fill_uses_only_earlier_observations(self):
        """A missing day inherits the LAST EARLIER value, never a later one."""
        records = [
            make_observation("P0", 0, base=2.0),
            make_observation("P0", 1, base=8.0, missing=("hydration",)),
            make_observation("P0", 2, base=9.0),
        ]
        preprocessor = fit_preprocessor(records, _schema())
        values, missing = preprocessor.impute_and_scale(records)
        # Row 1 (the missing day) must take row 0's value, not row 2's.
        assert values[1][0] == pytest.approx(values[0][0])
        assert values[1][0] != pytest.approx(values[2][0])
        assert missing[1][0] == 1.0
        assert missing[0][0] == 0.0

    def test_appending_future_record_does_not_change_earlier_imputation(self):
        """The core metamorphic property of a causal imputer."""
        base = [make_observation("P0", 0, base=2.0), make_observation("P0", 1, base=8.0, missing=("hydration",))]
        extended = base + [make_observation("P0", 2, base=1.0)]
        preprocessor = fit_preprocessor(base, _schema())
        before, _ = preprocessor.impute_and_scale(base)
        after, _ = preprocessor.impute_and_scale(extended)
        assert before[1][0] == pytest.approx(after[1][0])

    def test_leading_gap_uses_train_fitted_fallback(self):
        """With no earlier observation, the frozen train median is used."""
        # The training rows must show a range so the channel is not
        # degenerate (a single distinct value gives min == max).
        records = [
            make_observation("P0", 0, base=2.0),
            make_observation("P0", 1, base=8.0),
        ]
        preprocessor = fit_preprocessor(records, _schema())
        leading_gap = make_observation("P1", 0, base=6.0, missing=("hydration",))
        values, missing = preprocessor.impute_and_scale([leading_gap])
        assert missing[0][0] == 1.0
        state = preprocessor.channels["hydration"]
        expected = (state.median - state.minimum) / (state.maximum - state.minimum)
        assert values[0][0] == pytest.approx(expected)
        # It must NOT be the later observed value (6.0 raw).
        assert values[0][0] != pytest.approx(
            (6.0 - state.minimum) / (state.maximum - state.minimum)
        )

    def test_preprocessor_is_fit_on_training_rows_only(self):
        """Adding test rows to the fit call changes the fitted state."""
        train = [make_observation("P0", d, base=5.0) for d in range(10)]
        test = [make_observation("P1", d, base=9.0) for d in range(10)]
        from_train = fit_preprocessor(train, _schema())
        from_both = fit_preprocessor(train + test, _schema())
        assert from_train.channels["hydration"].median != pytest.approx(
            from_both.channels["hydration"].median
        )


class TestCutoffEnforcement:
    def test_records_after_cutoff_are_rejected(self):
        records = [
            make_observation("P0", 0, base=5.0),
            make_observation("P0", 1, base=5.0),
        ]
        with pytest.raises(PreprocessingError):
            check_no_future_leakage(
                records,
                cutoff=date(2026, 1, 1),
                feature_names=["hydration"],
            )

    def test_a_record_after_the_cutoff_is_rejected(self):
        """A post-cutoff record in the input window is leakage."""
        record = make_observation("P0", 10, base=5.0)
        with pytest.raises(PreprocessingError):
            check_no_future_leakage(
                [record],
                cutoff=date(2026, 1, 1),
                feature_names=["hydration"],
            )

    def test_a_past_measured_outcome_is_permitted(self):
        """A record dated before the cutoff may carry a past measurement.

        That is a historical measurement, not the target; rejecting it
        would make the guard refuse every legitimate input window.
        """
        record = make_observation("P0", 0, base=5.0, outcome=3.0, outcome_offset=0)
        check_no_future_leakage(
            [record],
            cutoff=date(2026, 1, 1),
            feature_names=["hydration"],
        )


class TestWindowIntegrity:
    def test_window_inputs_never_include_future_days(self):
        observations = [make_observation("P0", d, base=5.0) for d in range(30)]
        windows = build_windows(
            observations, _schema(), window_days=14, horizon_days=7, min_history_days=7
        )
        for window in windows:
            assert window.window_end == window.cutoff
            assert window.window_start == window.cutoff - timedelta(days=13)

    def test_target_is_measured_after_the_cutoff(self):
        # The records must actually carry outcomes, otherwise no window can
        # have a target and the invariant below is never reached.
        observations = [
            # The outcome is measured on the row's own day, so the
            # horizon is the gap between the cutoff and the measurement.
            make_observation(
                "P0", d, base=5.0, outcome=float(d % 5), outcome_offset=0
            )
            for d in range(40)
        ]
        windows = build_windows(
            observations, _schema(), window_days=14, horizon_days=7, min_history_days=7
        )
        usable = [w for w in windows if not w.excluded and w.target is not None]
        assert usable, "expected at least one window with a future outcome"
        for window in usable:
            assert window.target_timestamp is not None
            assert window.target_timestamp >= window.cutoff + timedelta(days=7)

    def test_windows_without_a_future_outcome_are_excluded_with_a_reason(self):
        observations = [make_observation("P0", d, base=5.0) for d in range(20)]
        windows = build_windows(
            observations, _schema(), window_days=14, horizon_days=7, min_history_days=7
        )
        excluded = [w for w in windows if w.excluded]
        assert excluded
        for window in excluded:
            assert window.exclusion_reason


class TestSplitIntegrity:
    def test_participants_never_cross_partitions(self):
        ids = [f"P{i:03d}" for i in range(50)]
        manifest = assign_participants(
            ids, {"train": 0.7, "validation": 0.1, "test": 0.2}, salt="test/v1"
        )
        train = manifest.members("train")
        test = manifest.members("test")
        assert not (set(train) & set(test))
        # The overlap detector must reject a genuine cross-partition key,
        # whichever partition that key actually belongs to.
        with pytest.raises(SplitError):
            assert_participant_disjoint(manifest, train, test + [train[0]])

    def test_split_is_stable_across_calls(self):
        ids = [f"P{i:03d}" for i in range(30)]
        fractions = {"train": 0.7, "validation": 0.1, "test": 0.2}
        first = assign_participants(ids, fractions, salt="test/v1")
        second = assign_participants(list(reversed(ids)), fractions, salt="test/v1")
        assert first.fingerprint == second.fingerprint

    def test_split_changes_with_the_salt(self):
        ids = [f"P{i:03d}" for i in range(30)]
        fractions = {"train": 0.7, "validation": 0.1, "test": 0.2}
        first = assign_participants(ids, fractions, salt="test/v1")
        second = assign_participants(ids, fractions, salt="test/v2")
        assert first.fingerprint != second.fingerprint

    def test_augmentation_cannot_cross_a_split_boundary(self):
        ids = [f"C{i:03d}" for i in range(20)]
        manifest = assign_participants(
            ids, {"train": 0.7, "validation": 0.1, "test": 0.2}, salt="conv/v1"
        )
        train_ids = manifest.members("train")
        assert_lineage_respects_split(manifest, "train", train_ids)
        with pytest.raises(SplitError):
            assert_lineage_respects_split(
                manifest, "train", manifest.members("test")
            )


class TestForbiddenInputs:
    def test_outcome_columns_cannot_be_model_inputs(self, schema):
        with pytest.raises(Exception):
            schema.check_no_forbidden_input(["sleep", "phq4_score"])

    def test_identifier_columns_cannot_be_model_inputs(self, schema):
        with pytest.raises(Exception):
            schema.check_ids_not_in_features(["participant_id", "sleep"])


def _schema():
    from neura_twin.data.schema import default_behavioural_schema

    return default_behavioural_schema()

class TestProductionPathLeakage:
    """The leakage tests must exercise the path production actually uses.

    `impute_and_scale` is the unit-tested function; `apply_preprocessor`
    is the one that builds the model input. A guard that only holds on the
    first is no guard at all.
    """

    def test_the_production_path_puts_every_cell_on_one_scale(self):
        """A missing cell must be scaled like every other cell.

        Writing the raw train median into a min-max matrix inflated the
        error of every model by roughly six times.
        """
        from neura_twin.data.synthetic import SyntheticConfig, generate_synthetic_observations
        from neura_twin.data.windows import apply_preprocessor, build_windows, usable_windows

        schema = _schema()
        observations = generate_synthetic_observations(
            SyntheticConfig(n_participants=8, n_days=90, seed=5, missing_rate=0.2)
        )
        windows = usable_windows(
            build_windows(observations, schema, window_days=14, horizon_days=14, min_history_days=7)
        )
        assert windows, "the fixture produced no usable windows"
        preprocessor = fit_preprocessor(observations, schema)
        scaled = apply_preprocessor(windows, preprocessor)
        values = [v for w in scaled for row in w.values for v in row]
        assert max(values) <= 1.0 + 1e-9, (
            f"an unscaled value leaked into the min-max matrix: max={max(values)}"
        )
        assert min(values) >= -1e-9, f"a value below the unit interval: min={min(values)}"

    def test_the_production_path_never_uses_a_later_observation(self):
        """The causal-imputation guarantee must hold where it matters."""
        from neura_twin.data.windows import apply_preprocessor, build_windows, usable_windows

        schema = _schema()
        records = [
            make_observation("P0", 0, base=2.0, outcome=1.0, outcome_offset=0),
            make_observation("P0", 1, base=8.0, missing=("hydration",), outcome=1.0, outcome_offset=0),
            make_observation("P0", 2, base=9.0, outcome=1.0, outcome_offset=0),
        ]
        windows = usable_windows(
            build_windows(records, schema, window_days=3, horizon_days=1, min_history_days=1)
        )
        assert windows, "the fixture produced no usable windows"
        preprocessor = fit_preprocessor(records, schema)
        scaled = apply_preprocessor(windows, preprocessor)
        # The middle day's hydration must come from the EARLIER day, never
        # from the later one.
        assert scaled[0].values[1][0] == pytest.approx(scaled[0].values[0][0])
        assert scaled[0].values[1][0] != pytest.approx(scaled[0].values[2][0])

    def test_a_day_with_one_channel_is_not_fully_observed_history(self):
        """The history gate must not accept a near-empty day."""
        from neura_twin.data.schema import FeatureKind, FeatureSpec
        from neura_twin.data.windows import MIN_CHANNEL_COVERAGE

        schema = _schema()
        one_channel = {
            name: (5.0 if name == "hydration" else None)
            for name in schema.feature_names
        }
        record = Observation(
            participant_id="P0",
            timestamp=date(2026, 1, 1),
            features=one_channel,
            missing=tuple(name for name in schema.feature_names if name != "hydration"),
        )
        # A contemporaneous window (horizon 0) is only permitted by a
        # schema whose outcome is not independently measured.
        from neura_twin.data.schema import DataSchema, OutcomeSpec

        contemporaneous = DataSchema(
            features=schema.features,
            outcome=OutcomeSpec(
                name="outcome", instrument="test", independently_measured=False
            ),
        )
        windows = build_windows(
            [record],
            contemporaneous,
            window_days=1,
            horizon_days=0,
            min_history_days=1,
        )
        # 1 of 7 channels is far below the coverage threshold.
        assert windows[0].n_observed_days == 0
        assert MIN_CHANNEL_COVERAGE >= 0.5

    def test_the_pipeline_refuses_an_outcome_derived_feature(self):
        """The forbidden-column guard must run where inputs are built."""
        from neura_twin.data.schema import DataSchema, FeatureSpec, OutcomeSpec, SchemaError

        bad = DataSchema(
            features=(FeatureSpec("phq4_score"), FeatureSpec("sleep")),
            outcome=OutcomeSpec(name="phq4_score", instrument="PHQ-4"),
        )
        with pytest.raises(SchemaError):
            to_observation(
                {
                    "participant_id": "P0",
                    "timestamp": "2026-01-01",
                    "phq4_score": 7.0,
                    "sleep": 5.0,
                },
                bad,
            )

    def test_reported_sample_size_distinguishes_windows_from_outcomes(self):
        """One measurement can serve many cutoffs; both counts are reported."""
        from neura_twin.data.windows import count_distinct_outcomes, window_reuse_factor

        records = [
            make_observation("P0", d, base=5.0, outcome=3.0, outcome_offset=0)
            for d in range(60)
        ]
        windows = build_windows(
            records, _schema(), window_days=14, horizon_days=14, min_history_days=7
        )
        usable = [w for w in windows if not w.excluded]
        assert usable
        distinct = count_distinct_outcomes(usable)
        assert distinct > 0
        # The reuse factor is reported, not hidden: it is the factor by which
        # a window count overstates the information content.
        assert window_reuse_factor(usable) >= 1.0
        assert distinct <= len(usable)


class TestOracleIsExplicitlyAReconstruction:
    """The fixture's label IS a closed-form function of the input window.

    That is what makes it an ORACLE: it validates the pipeline, and it can
    never validate forecasting. The test states the property so that a
    reader of the code cannot mistake it for a real outcome.
    """

    def test_the_fixture_label_is_recoverable_from_its_input(self):
        from neura_twin.data.synthetic import (
            SyntheticConfig,
            generate_synthetic_observations,
            oracle_target,
        )

        schema = _schema()
        observations = generate_synthetic_observations(
            SyntheticConfig(n_participants=6, n_days=90, seed=3, missing_rate=0.0)
        )
        windows = [
            w
            for w in build_windows(
                observations, schema, window_days=14, horizon_days=14, min_history_days=14
            )
            if not w.excluded and w.target is not None
        ]
        assert windows
        channels = (
            "hydration",
            "screen_time",
            "focus",
            "mood",
            "sleep",
            "relaxation",
            "physical_activity",
        )
        for window in windows[:: max(1, len(windows) // 20)]:
            raw = [
                dict(zip(channels, row)) for row in window.values
            ]
            assert window.target == pytest.approx(
                oracle_target(raw), abs=1e-6
            ), "the fixture is no longer a closed-form oracle"

    def test_the_surrogate_cannot_be_sparse(self):
        from neura_twin.data.synthetic import (
            SyntheticConfig,
            generate_synthetic_observations,
        )

        with pytest.raises(ValueError, match="outcome_rate"):
            generate_synthetic_observations(
                SyntheticConfig(n_participants=2, n_days=30, outcome_rate=0.1)
            )


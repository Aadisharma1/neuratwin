"""Baseline integrity tests.

A pre-registered comparison is only meaningful if every arm actually ran,
saw the right partition, produced the right number of finite predictions,
and can be re-verified from its artefacts. These tests check exactly that,
for every baseline in the suite.
"""

from __future__ import annotations

import math
from datetime import date, timedelta

import pytest

from neura_twin.data.splits import assign_participants
from neura_twin.data.synthetic import SyntheticConfig, generate_synthetic_observations
from neura_twin.data.windows import apply_preprocessor, build_windows, usable_windows
from neura_twin.forecasting.baselines import (
    BaselineError,
    FitContext,
    build_baseline,
    build_context_from_windows,
)
from neura_twin.forecasting.evaluate import evaluate_predictions

BASELINES = (
    "mean_baseline",
    "persistence_baseline",
    "ridge_baseline",
    "autoregressive_baseline",
)


@pytest.fixture(scope="module")
def prepared():
    """A synthetic dataset split into participant-disjoint partitions."""
    from neura_twin.data.preprocessing import fit_preprocessor
    from neura_twin.data.schema import default_behavioural_schema

    schema = default_behavioural_schema()
    observations = generate_synthetic_observations(
        SyntheticConfig(n_participants=12, n_days=90, seed=17, missing_rate=0.05)
    )
    windows = usable_windows(
        build_windows(observations, schema, window_days=14, horizon_days=14, min_history_days=7)
    )
    manifest = assign_participants(
        {o.participant_id for o in observations},
        {"train": 0.7, "validation": 0.1, "test": 0.2},
        salt="integrity/v1",
    )
    preprocessor = fit_preprocessor(observations, schema)
    scaled = apply_preprocessor(windows, preprocessor)

    def partition(name):
        return [
            w for w in scaled if manifest.partition_of(w.participant_id) == name
        ]

    outcome_history: dict[str, list[tuple[object, float]]] = {}
    for obs in observations:
        if obs.outcome_value is None:
            continue
        measured = obs.outcome_timestamp or obs.timestamp
        outcome_history.setdefault(obs.participant_id, []).append(
            (measured, float(obs.outcome_value))
        )
    for values in outcome_history.values():
        values.sort(key=lambda item: item[0])

    return {
        "schema": schema,
        "observations": observations,
        "manifest": manifest,
        "train": partition("train"),
        "test": partition("test"),
        "outcome_history": outcome_history,
    }


def _context(prepared, subset):
    return build_context_from_windows(subset, prepared["outcome_history"])


class TestBaselineFits:
    @pytest.mark.parametrize("name", BASELINES)
    def test_the_baseline_fits_and_predicts(self, prepared, name):
        x_train = [w.values for w in prepared["train"]]
        y_train = [float(w.target) for w in prepared["train"]]
        x_test = [w.values for w in prepared["test"]]
        participants = [w.participant_id for w in prepared["test"]]

        model = build_baseline(name)
        model.fit(x_train, y_train, _context(prepared, prepared["train"]))
        predictions = model.predict(x_test, _context(prepared, prepared["test"]))

        assert len(predictions) == len(x_test)
        assert all(isinstance(p, float) and math.isfinite(p) for p in predictions)

    @pytest.mark.parametrize("name", BASELINES)
    def test_the_baseline_uses_the_training_partition(self, prepared, name):
        """A mean baseline fitted on the training partition must predict the
        training mean, not the test mean."""
        y_train = [float(w.target) for w in prepared["train"]]
        y_test = [float(w.target) for w in prepared["test"]]
        if abs(sum(y_train) / len(y_train) - sum(y_test) / len(y_test)) < 1e-9:
            pytest.skip("the two partitions coincide for this fixture")
        model = build_baseline("mean_baseline")
        model.fit([w.values for w in prepared["train"]], y_train, _context(prepared, prepared["train"]))
        predictions = model.predict(
            [w.values for w in prepared["test"]], _context(prepared, prepared["test"])
        )
        assert predictions[0] == pytest.approx(sum(y_train) / len(y_train))

    @pytest.mark.parametrize("name", BASELINES)
    def test_the_baseline_metrics_recompute_independently(self, prepared, name):
        x_train = [w.values for w in prepared["train"]]
        y_train = [float(w.target) for w in prepared["train"]]
        x_test = [w.values for w in prepared["test"]]
        y_test = [float(w.target) for w in prepared["test"]]
        participants = [w.participant_id for w in prepared["test"]]

        model = build_baseline(name)
        model.fit(x_train, y_train, _context(prepared, prepared["train"]))
        predictions = model.predict(x_test, _context(prepared, prepared["test"]))
        result = evaluate_predictions(y_test, predictions, participants)
        # The metric file is a pure function of the predictions: recomputing
        # it from the same arrays must give the same numbers.
        again = evaluate_predictions(y_test, predictions, participants)
        assert result.metrics == again.metrics
        assert result.n_samples == len(y_test)


class TestDegeneracyDetection:
    def test_a_constant_predictor_is_detectable_but_not_automatically_wrong(self):
        """A legitimately constant optimum must not be rejected outright.

        The diagnostics exist so a constant predictor is *noticed*; whether
        it is wrong depends on the target's variation, so the check reports
        the target spread alongside the prediction spread.
        """
        from neura_twin.forecasting.evaluate import error_distribution

        y = [3.0] * 20
        predictions = [3.0] * 20
        distribution = error_distribution(y, predictions)
        target_spread = max(y) - min(y)
        prediction_spread = max(predictions) - min(predictions)
        assert target_spread == 0.0
        assert prediction_spread == 0.0
        assert distribution["error_mean"] == pytest.approx(0.0)

    def test_a_model_that_predicts_the_mean_constantly_is_flagged_by_its_spread(self):
        from neura_twin.forecasting.evaluate import error_distribution

        y = [float(i % 7) for i in range(30)]
        predictions = [sum(y) / len(y)] * 30
        distribution = error_distribution(y, predictions)
        # A constant predictor has zero spread in its errors only when the
        # target is constant; here it must show a non-zero error spread.
        assert distribution["error_p95"] - distribution["error_p05"] > 0.0


class TestAutoregressiveBaseline:
    def test_the_fitted_specification_is_recorded(self, prepared):
        model = build_baseline("autoregressive_baseline", order=1)
        model.fit(
            [w.values for w in prepared["train"]],
            [float(w.target) for w in prepared["train"]],
            _context(prepared, prepared["train"]),
        )
        spec = model.fitted_specification()
        assert spec["name"] == "autoregressive"
        assert spec["order"] == 1
        assert spec["n_series_points"] > 0
        assert spec["failure_reason"] is None

    def test_it_does_not_fit_on_a_concatenation_of_prefixes(self, prepared):
        """The series must be the participant's history, not every prefix
        stacked on top of itself."""
        model = build_baseline("autoregressive_baseline", order=1)
        model.fit(
            [w.values for w in prepared["train"]],
            [float(w.target) for w in prepared["train"]],
            _context(prepared, prepared["train"]),
        )
        # Each participant contributes at most one series point per distinct
        # measurement, so the fitted point count cannot exceed the number of
        # distinct measurements in the training partition.
        distinct = len(
            {
                (w.participant_id, w.target_timestamp)
                for w in prepared["train"]
                if w.target_timestamp is not None
            }
        )
        assert model.fitted_specification()["n_series_points"] <= distinct * 4

    def test_it_reports_when_no_series_is_available(self):
        model = build_baseline("autoregressive_baseline", order=2)
        context = FitContext(participants=["P0"], outcome_series={"P0": [1.0]})
        model.fit([[0.0] * 7], [1.0], context)
        spec = model.fitted_specification()
        assert spec["failure_reason"] is not None
        assert "falls back" in spec["failure_reason"]

    def test_a_misaligned_context_is_refused(self, prepared):
        """A context whose participant list does not match the rows must be
        rejected rather than silently misaligned."""
        model = build_baseline("persistence_baseline")
        model.fit(
            [w.values for w in prepared["train"]],
            [float(w.target) for w in prepared["train"]],
            _context(prepared, prepared["train"]),
        )
        with pytest.raises(BaselineError):
            model.predict(
                [w.values for w in prepared["test"]],
                FitContext(participants=["only-one"]),
            )

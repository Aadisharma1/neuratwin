"""Unit tests for the models, baselines, losses, and metrics."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from neura_twin.forecasting.baselines import (  # noqa: E402
    BaselineError,
    FitContext,
    build_baseline,
)
from neura_twin.forecasting.evaluate import (  # noqa: E402
    evaluate_predictions,
    mean_absolute_error,
    r_squared,
    root_mean_squared_error,
    spearman_correlation,
)
from neura_twin.forecasting.losses import (  # noqa: E402
    LossError,
    compute_loss,
    describe_loss,
    loss_for_target,
)
from neura_twin.forecasting.models import (  # noqa: E402
    ModelConfig,
    build_model,
    expected_parameter_count,
)
from neura_twin.forecasting.uncertainty import (  # noqa: E402
    aggregate_seeds,
    cluster_bootstrap_interval,
    metric_by_participant,
    paired_cluster_bootstrap_difference,
)


class TestModels:
    def test_tst_parameter_count_matches_the_audited_value(self):
        assert expected_parameter_count("tst") == 604_417

    def test_tst_forward_shape_and_range(self):
        model = build_model("tst", ModelConfig()).eval()
        x = torch.rand(4, 14, 7)
        y = model(x)
        assert y.shape == (4,)
        assert torch.isfinite(y).all()

    def test_tst_rejects_wrong_shapes(self):
        model = build_model("tst", ModelConfig())
        with pytest.raises(ValueError):
            model(torch.rand(4, 14, 6))
        with pytest.raises(ValueError):
            model(torch.rand(14, 7))

    def test_batch_of_one_works(self):
        model = build_model("tst", ModelConfig()).eval()
        assert model(torch.rand(1, 14, 7)).shape == (1,)

    @pytest.mark.parametrize("name", ["gru", "lstm", "dlinear"])
    def test_every_model_produces_the_right_shape(self, name):
        model = build_model(name, ModelConfig()).eval()
        assert model(torch.rand(3, 14, 7)).shape == (3,)

    def test_unknown_model_is_rejected(self):
        with pytest.raises(KeyError):
            build_model("transformer-xl")

    def test_models_are_deterministic_in_eval_mode(self):
        model = build_model("tst", ModelConfig()).eval()
        x = torch.rand(2, 14, 7)
        with torch.no_grad():
            assert torch.equal(model(x), model(x))


class TestBaselines:
    def _data(self):
        x = [[float(i % 7), float(i % 5)] for i in range(40)]
        y = [float(i % 3) for i in range(40)]
        return x, y

    def test_mean_baseline_predicts_the_training_mean(self):
        x, y = self._data()
        model = build_baseline("mean_baseline")
        model.fit(x, y, FitContext())
        predictions = model.predict([[0.0, 0.0]] * 3, FitContext())
        assert all(p == pytest.approx(sum(y) / len(y)) for p in predictions)

    def test_mean_baseline_refuses_to_predict_before_fitting(self):
        with pytest.raises(BaselineError):
            build_baseline("mean_baseline").predict([[0.0]], FitContext())

    def test_persistence_baseline_uses_the_last_observed_outcome(self):
        model = build_baseline("persistence_baseline")
        model.fit([[0.0]], [1.0, 2.0, 3.0], FitContext())
        predictions = model.predict(
            [[0.0], [0.0]],
            FitContext(participants=["A", "B"], last_outcome={"A": 2.5}),
        )
        assert predictions[0] == pytest.approx(2.5)
        assert predictions[1] == pytest.approx(2.0)  # global mean fallback

    def test_ridge_baseline_fits_an_exact_linear_relationship(self):
        x = [[float(i), 0.0] for i in range(30)]
        y = [3.0 + 2.0 * i for i in range(30)]
        model = build_baseline("ridge_baseline", alpha=1e-8)
        model.fit(x, y, FitContext())
        predictions = model.predict([[10.0, 0.0]], FitContext())
        assert predictions[0] == pytest.approx(23.0, abs=1e-2)

    def test_tree_baseline_requires_sklearn_or_explains_itself(self):
        model = build_baseline("tree_baseline")
        try:
            model.fit([[0.0], [1.0], [2.0]], [0.0, 1.0, 2.0], FitContext())
        except BaselineError as exc:
            assert "scikit-learn" in str(exc)

    def test_unknown_baseline_is_rejected(self):
        with pytest.raises(BaselineError):
            build_baseline("transformer")


class TestCheckpointRoundTrip:
    def test_checkpoint_restores_a_non_default_architecture(self, tmp_path):
        """A checkpoint must carry the architecture it was trained with."""
        from neura_twin.forecasting.models import ModelConfig, load_tst_checkpoint
        from neura_twin.utils.checkpoints import save_checkpoint

        config = ModelConfig(d_model=64, n_layers=1, dropout=0.1)
        model = build_model("tst", config).eval()
        path = tmp_path / "ckpt.pt"
        save_checkpoint(
            path,
            model_state=model.state_dict(),
            model_config={
                "feature_dim": config.feature_dim,
                "window_size": config.window_size,
                "d_model": config.d_model,
                "n_heads": config.n_heads,
                "n_layers": config.n_layers,
                "d_ff": config.d_ff,
                "dropout": config.dropout,
                "drop_features": config.drop_features,
            },
            epoch=1,
            global_step=1,
        )
        restored = load_tst_checkpoint(path)
        assert restored.config.d_model == 64
        assert restored.config.n_layers == 1
        assert restored.parameter_count() == model.parameter_count()


class TestLosses:
    def test_mse_matches_the_manual_computation(self):
        predictions = torch.tensor([1.0, 2.0])
        targets = torch.tensor([1.0, 4.0])
        expected = (0.0 + 4.0) / 2
        assert float(compute_loss("mse", predictions, targets)) == pytest.approx(expected)

    def test_soft_score_loss_is_labelled_as_score_reproduction(self):
        semantics = describe_loss("soft_score_reproduction_bce")
        assert "CONSTRUCTED CONTINUOUS SCORE" in semantics
        # Polarity matters: the sentence must deny probability status.
        assert "NOT a calibrated probability" in semantics

    def test_loss_selection_follows_the_target_kind(self):
        assert loss_for_target("continuous") == "huber"
        assert loss_for_target("binary") == "binary_event_bce"
        assert (
            loss_for_target("continuous", prefer_soft_label=True)
            == "soft_score_reproduction_bce"
        )
        # The two objectives must not share a name: a manifest recording
        # only the loss name must be able to tell them apart.
        assert loss_for_target("binary") != loss_for_target(
            "continuous", prefer_soft_label=True
        )

    def test_unknown_loss_is_rejected(self):
        with pytest.raises(LossError):
            compute_loss("hinge", torch.tensor([1.0]), torch.tensor([1.0]))

    def test_shape_mismatch_is_rejected(self):
        with pytest.raises(LossError):
            compute_loss("mse", torch.tensor([1.0, 2.0]), torch.tensor([1.0]))


class TestMetrics:
    def test_metric_values_on_a_worked_example(self):
        y = [1.0, 2.0, 3.0]
        p = [1.5, 2.0, 2.0]
        assert mean_absolute_error(y, p) == pytest.approx((0.5 + 0.0 + 1.0) / 3)
        assert root_mean_squared_error(y, p) == pytest.approx(((0.25 + 0.0 + 1.0) / 3) ** 0.5)
        assert r_squared(y, p) < 1.0

    def test_perfect_prediction(self):
        y = [1.0, 2.0, 3.0]
        assert mean_absolute_error(y, y) == pytest.approx(0.0)
        assert r_squared(y, y) == pytest.approx(1.0)

    def test_evaluation_rejects_empty_and_mismatched_inputs(self):
        with pytest.raises(ValueError):
            evaluate_predictions([], [])
        with pytest.raises(ValueError):
            evaluate_predictions([1.0], [1.0, 2.0])

    def test_evaluation_rejects_non_finite_predictions(self):
        with pytest.raises(ValueError):
            evaluate_predictions([1.0, 2.0], [float("nan"), 1.0])

    def test_per_participant_metrics_are_reported(self):
        result = evaluate_predictions(
            [1.0, 2.0, 3.0, 4.0], [1.1, 2.1, 3.1, 4.1], ["A", "A", "B", "B"]
        )
        assert set(result.per_participant) == {"A", "B"}
        assert result.n_participants == 2

    def test_spearman_handles_a_constant_series(self):
        assert spearman_correlation([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) == 0.0


class TestUncertainty:
    def test_cluster_bootstrap_reports_the_cluster_unit(self):
        clusters = {f"P{i}": [float(i % 5)] for i in range(30)}
        interval = cluster_bootstrap_interval(clusters, n_bootstrap=500, seed=1)
        assert interval.unit == "participant"
        assert interval.n_clusters == 30
        assert interval.low <= interval.point <= interval.high

    def test_participant_clustering_widens_the_interval_versus_windows(self):
        """The whole point of clustering: correlated windows must widen CIs."""
        rng = pytest.importorskip("numpy").random.default_rng(0)
        n_participants = 20
        per_participant = 10
        # Each participant has a constant offset, so windows within a
        # participant are perfectly correlated.
        by_participant = {
            f"P{p}": [float(p) + 0.01 * w for w in range(per_participant)]
            for p in range(n_participants)
        }
        clustered = cluster_bootstrap_interval(by_participant, n_bootstrap=1000, seed=3)
        flattened = {f"W{i}": [value] for i, value in enumerate(
            [v for values in by_participant.values() for v in values]
        )}
        naive = cluster_bootstrap_interval(flattened, n_bootstrap=1000, seed=3)
        assert (clustered.high - clustered.low) > (naive.high - naive.low)

    def test_paired_difference_between_two_models(self):
        a = {f"P{i}": [0.5, 0.4] for i in range(20)}
        b = {f"P{i}": [0.9, 0.8] for i in range(20)}
        interval = paired_cluster_bootstrap_difference(a, b, n_bootstrap=500, seed=2)
        assert interval.point < 0  # model a has the lower error
        assert interval.high < 0

    def test_participant_weighted_bootstrap_differs_from_the_pooled_one(self):
        """Estimand E1 (participant-weighted) differs from E2 (window-pooled)."""
        # One participant has 100 windows; another has 1. The pooled mean is
        # dominated by the first; the participant-weighted mean is not.
        clusters = {"A": [10.0] * 100, "B": [0.0]}
        pooled = cluster_bootstrap_interval(
            clusters, n_bootstrap=200, seed=5, min_clusters=1
        )
        weighted = cluster_bootstrap_interval(
            clusters,
            n_bootstrap=200,
            seed=5,
            participant_weighted=True,
            min_clusters=1,
        )
        assert pooled.point == pytest.approx(1000.0 / 101)
        assert weighted.point == pytest.approx((10.0 + 0.0) / 2)

    def test_metric_by_participant_uses_the_supplied_metric(self):
        clusters = metric_by_participant(
            [1.0, 2.0, 3.0], [1.5, 2.0, 2.0], ["A", "A", "B"], lambda t, p: (t - p) ** 2
        )
        assert clusters["A"] == pytest.approx([0.25, 0.0])
        assert clusters["B"] == pytest.approx([1.0])

    def test_aggregate_seeds_reports_every_value(self):
        per_seed = {0: {"rmse": 0.1}, 1: {"rmse": 0.2}, 2: {"rmse": 0.3}}
        summary = aggregate_seeds(per_seed, "rmse")
        assert summary["n_seeds"] == 3
        assert sorted(summary["values"]) == [0.1, 0.2, 0.3]
        assert summary["mean"] == pytest.approx(0.2)

"""Shortcut and permutation diagnostics.

These tests answer a specific question: *could the pipeline report skill it
does not have?* They are diagnostics, not tuning methods. The held-out
targets are never consulted to select anything.
"""

from __future__ import annotations

import numpy as np
import pytest

from neura_twin.data.splits import assign_participants
from neura_twin.data.synthetic import SyntheticConfig, generate_synthetic_observations
from neura_twin.data.windows import build_windows
from neura_twin.forecasting.baselines import FitContext, build_baseline
from neura_twin.forecasting.evaluate import evaluate_predictions

torch = pytest.importorskip("torch")


def _schema():
    from neura_twin.data.schema import default_behavioural_schema

    return default_behavioural_schema()


def _split_windows(seed: int = 11):
    observations = generate_synthetic_observations(
        SyntheticConfig(n_participants=14, n_days=110, seed=seed, missing_rate=0.0)
    )
    windows = build_windows(
        observations, _schema(), window_days=14, horizon_days=14, min_history_days=14
    )
    usable = [w for w in windows if not w.excluded]
    manifest = assign_participants(
        {o.participant_id for o in observations},
        {"train": 0.7, "validation": 0.1, "test": 0.2},
        salt="perm/v1",
    )
    train = [w for w in usable if manifest.partition_of(w.participant_id) == "train"]
    test = [w for w in usable if manifest.partition_of(w.participant_id) == "test"]
    return train, test


class TestPermutedLabels:
    def test_a_mean_baseline_fits_permuted_labels_to_the_permuted_mean(self):
        """Sanity: the mean baseline tracks whatever labels it is given."""
        train, test = _split_windows()
        x_train = [w.values for w in train]
        y_train = [float(w.target) for w in train]
        rng = np.random.default_rng(0)
        permuted = list(rng.permutation(y_train))

        model = build_baseline("mean_baseline")
        model.fit(x_train, permuted, FitContext())
        predictions = model.predict([w.values for w in test], FitContext())
        assert len(predictions) == len(test)
        assert predictions[0] == pytest.approx(np.mean(permuted), abs=1e-6)

    def test_permuted_training_labels_destroy_predictive_skill(self):
        """The core shortcut check: skill must collapse under permutation.

        A model that retains skill when the training labels are shuffled is
        exploiting something other than the label/input relationship ---
        which is exactly what a leakage bug looks like.
        """
        train, test = _split_windows()
        x_train = np.asarray([w.values for w in train], dtype="float32")
        y_train = np.asarray([float(w.target) for w in train], dtype="float32")
        x_test = np.asarray([w.values for w in test], dtype="float32")
        y_test = [float(w.target) for w in test]
        if len(train) < 32 or len(test) < 8:
            pytest.skip("fixture too small for a neural diagnostic")

        from neura_twin.forecasting.models import ModelConfig, build_model
        from neura_twin.forecasting.train import TrainConfig, train_model

        def run(permuted: bool) -> float:
            model = build_model("tst", ModelConfig(dropout=0.1))
            result = train_model(
                model,
                x_train,
                y_train,
                x_test,
                np.asarray(y_test, dtype="float32"),
                TrainConfig(
                    epochs=3,
                    batch_size=32,
                    learning_rate=1e-3,
                    loss="huber",
                    num_workers=0,
                    patience=3,
                    permute_train_labels=permuted,
                ),
                run_id="permutation-diagnostic",
                output_dir="results/_pytest_permutation",
                device="cpu",
            )
            return result.best_metrics.get("rmse", float("nan"))

        honest = run(False)
        permuted = run(True)
        assert permuted > honest, (
            "permuting the training labels did not degrade performance "
            f"(honest={honest:.4f}, permuted={permuted:.4f}); this suggests "
            "information is reaching the model from outside the training "
            "labels"
        )


class TestPrevalenceBaselines:
    def test_a_prevalence_only_predictor_is_the_reference_floor(self):
        """Any proposed model must beat the training-mean predictor."""
        train, test = _split_windows()
        x_train = [w.values for w in train]
        y_train = [float(w.target) for w in train]
        x_test = [w.values for w in test]
        y_test = [float(w.target) for w in test]

        mean_model = build_baseline("mean_baseline")
        mean_model.fit(x_train, y_train, FitContext())
        mean_predictions = mean_model.predict(x_test, FitContext())
        mean_rmse = evaluate_predictions(y_test, mean_predictions).metrics["rmse"]

        ridge = build_baseline("ridge_baseline")
        ridge.fit(x_train, y_train, FitContext())
        ridge_predictions = ridge.predict(x_test, FitContext())
        ridge_rmse = evaluate_predictions(y_test, ridge_predictions).metrics["rmse"]

        assert ridge_rmse < mean_rmse, (
            "a regularized linear model failed to beat the prevalence "
            f"baseline (ridge={ridge_rmse:.4f}, mean={mean_rmse:.4f})"
        )

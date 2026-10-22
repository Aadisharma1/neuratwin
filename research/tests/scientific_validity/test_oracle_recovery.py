"""Oracle recovery: the pipeline must recover a known generating function.

Passing these tests shows the training and evaluation machinery works under
controlled conditions. It says nothing about whether real people behave the
way the oracle does — that distinction is preserved everywhere in the
reporting layer.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest

from neura_twin.data.splits import assign_participants
from neura_twin.data.synthetic import (
    SyntheticConfig,
    generate_synthetic_observations,
    oracle_target,
)
from neura_twin.data.windows import build_windows
from neura_twin.forecasting.baselines import FitContext, build_baseline
from neura_twin.forecasting.evaluate import evaluate_predictions

torch = pytest.importorskip("torch")


def _dataset(n_participants: int = 16, n_days: int = 120, seed: int = 7):
    schema = _schema()
    observations = generate_synthetic_observations(
        SyntheticConfig(
            n_participants=n_participants, n_days=n_days, seed=seed, missing_rate=0.0
        )
    )
    windows = build_windows(
        observations, schema, window_days=14, horizon_days=14, min_history_days=14
    )
    usable = [w for w in windows if not w.excluded]
    assert usable, "the oracle fixture produced no usable windows"
    return observations, usable


def _schema():
    from neura_twin.data.schema import default_behavioural_schema

    return default_behavioural_schema()


def test_oracle_target_is_recoverable_by_a_regularized_linear_model():
    """A ridge baseline on the flattened window should track the oracle well.

    The oracle is a recency-weighted *linear* function of the inputs, so a
    linear model is the correct tool. A low RMSE here demonstrates that the
    windowing, normalisation, and evaluation code are consistent.
    """
    observations, windows = _dataset()
    fractions = {"train": 0.7, "validation": 0.1, "test": 0.2}
    manifest = assign_participants(
        {o.participant_id for o in observations}, fractions, salt="oracle/v1"
    )
    train = [w for w in windows if manifest.partition_of(w.participant_id) == "train"]
    test = [w for w in windows if manifest.partition_of(w.participant_id) == "test"]
    assert train and test

    x_train = [w.values for w in train]
    y_train = [float(w.target) for w in train]
    x_test = [w.values for w in test]
    y_test = [float(w.target) for w in test]
    participants = [w.participant_id for w in test]

    model = build_baseline("ridge_baseline", alpha=1.0)
    model.fit(x_train, y_train, FitContext())
    predictions = model.predict(x_test, FitContext(participants=participants))
    evaluated = evaluate_predictions(y_test, predictions, participants)

    # The oracle is deterministic and recoverable; the threshold is loose
    # enough to tolerate the min-max scaling but tight enough to catch a
    # broken pipeline (a broken one lands near RMSE 0.1+).
    assert evaluated.metrics["rmse"] < 0.05, evaluated.metrics
    assert evaluated.metrics["r2"] > 0.9, evaluated.metrics


def test_removing_the_dominant_channel_degrades_prediction():
    """Corrupting a high-weight channel must degrade the forecast."""
    observations, windows = _dataset()
    fractions = {"train": 0.7, "validation": 0.1, "test": 0.2}
    manifest = assign_participants(
        {o.participant_id for o in observations}, fractions, salt="oracle/v1"
    )
    train = [w for w in windows if manifest.partition_of(w.participant_id) == "train"]
    test = [w for w in windows if manifest.partition_of(w.participant_id) == "test"]

    def fit_and_rmse(corrupt: bool) -> float:
        def mutate(window):
            values = [list(row) for row in window.values]
            if corrupt:
                # Sleep is index 4 in the canonical order and carries the
                # largest protective weight.
                for row in values:
                    row[4] = 5.5
            return values

        x_train = [mutate(w) for w in train]
        y_train = [float(w.target) for w in train]
        x_test = [mutate(w) for w in test]
        y_test = [float(w.target) for w in test]
        model = build_baseline("ridge_baseline", alpha=1.0)
        model.fit(x_train, y_train, FitContext())
        predictions = model.predict(x_test, FitContext())
        return evaluate_predictions(y_test, predictions).metrics["rmse"]

    assert fit_and_rmse(corrupt=True) > fit_and_rmse(corrupt=False)


def test_label_is_the_oracle_of_the_window_ending_at_the_cutoff():
    """The live regression test for the label-alignment invariant.

    Every target must equal the oracle evaluated on the window the model
    is shown. If this fails, the label belongs to a different fortnight and
    the task is reconstruction-of-something-else rather than forecasting.
    """
    from neura_twin.data.synthetic import oracle_target

    schema = _schema()
    observations = generate_synthetic_observations(
        SyntheticConfig(n_participants=10, n_days=90, seed=21, missing_rate=0.05)
    )
    windows = build_windows(
        observations, schema, window_days=14, horizon_days=14, min_history_days=14
    )
    usable = [w for w in windows if not w.excluded and w.target is not None]
    assert usable, "the fixture produced no usable windows"

    checked = 0
    for window in usable[:: max(1, len(usable) // 40)]:
        # The window values are the raw 1-10 channels, oldest first.
        raw = [
            {
                name: value
                for name, value in zip(
                    (
                        "hydration",
                        "screen_time",
                        "focus",
                        "mood",
                        "sleep",
                        "relaxation",
                        "physical_activity",
                    ),
                    row,
                )
            }
            for row in window.values
        ]
        expected = oracle_target(raw)
        assert window.target == pytest.approx(expected, abs=1e-6), (
            f"the label for the window ending {window.cutoff} is not the "
            "oracle of that window"
        )
        checked += 1
    assert checked >= 10, f"only {checked} windows were checked"

    # The target must also be measured exactly one horizon after the cutoff.
    for window in usable[:20]:
        assert window.target_timestamp == window.cutoff + timedelta(days=14)


def test_a_sparse_outcome_schedule_is_refused():
    """The alignment invariant is enforced, not merely the default."""
    with pytest.raises(ValueError, match="outcome_rate"):
        generate_synthetic_observations(
            SyntheticConfig(
                n_participants=2, n_days=30, outcome_rate=0.1, seed=1
            )
        )


def test_neural_model_reduces_loss_on_the_oracle():
    """A tiny TST must at least fit the oracle better than chance."""
    from neura_twin.forecasting.models import ModelConfig, build_model
    from neura_twin.forecasting.train import TrainConfig, train_model

    observations, windows = _dataset(n_participants=12, n_days=100)
    fractions = {"train": 0.7, "validation": 0.1, "test": 0.2}
    manifest = assign_participants(
        {o.participant_id for o in observations}, fractions, salt="oracle/v1"
    )
    train = [w for w in windows if manifest.partition_of(w.participant_id) == "train"]
    validation = [
        w for w in windows if manifest.partition_of(w.participant_id) == "validation"
    ]
    test = [w for w in windows if manifest.partition_of(w.participant_id) == "test"]
    if len(train) < 32 or len(test) < 8 or len(validation) < 4:
        pytest.skip("fixture too small for a neural smoke run")

    x_train = np.asarray([w.values for w in train], dtype="float32")
    y_train = np.asarray([float(w.target) for w in train], dtype="float32")
    x_val = np.asarray([w.values for w in validation], dtype="float32")
    y_val = np.asarray([float(w.target) for w in validation], dtype="float32")
    x_test = np.asarray([w.values for w in test], dtype="float32")
    y_test = [float(w.target) for w in test]

    model = build_model("tst", ModelConfig(dropout=0.1))
    result = train_model(
        model,
        x_train,
        y_train,
        # The VALIDATION partition selects the checkpoint. Passing the
        # test partition here would contaminate model selection.
        x_val,
        y_val,
        TrainConfig(
            epochs=3,
            batch_size=32,
            learning_rate=1e-3,
            loss="huber",
            num_workers=0,
            patience=3,
        ),
        run_id="oracle-test",
        output_dir="results/_pytest_oracle",
        device="cpu",
    )
    assert result.epochs, "the training loop produced no epoch reports"
    first = result.epochs[0].train_loss
    last = result.epochs[-1].train_loss
    assert last < first, f"training loss did not decrease: {first} -> {last}"

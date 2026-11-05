"""Tests for the twin suite's internal helpers.

These pin the machinery ``experiments/twin_suite.py`` relies on when the
experiments proper are not running:
* ``channel_block_indices`` — a channel's flat indices follow the
  documented layout [C*W channel block (channel-major)][C*W mask block]
  [3 target lags][C rolling means][C rolling stds];
* ``apply_ablation`` — a named group zeroes exactly its channel blocks
  and never the target lags;
* ``_regression_metrics`` — hand-computed metrics plus the degenerate
  cases (perfect predictions, constant truth, all-tied ranks);
* ``_standardise_fit`` / ``_apply_standardise`` — the anchor column
  passes through RAW when skipped (index units, so the
  persistence-residual head can even represent persistence);
* the persistence-residual model degenerates to anchor + bounded delta;
* AUROC with ties spanning both classes is exactly chance.
"""

from __future__ import annotations

import math

import pytest

from neura_twin.data.twin_windows import LOOKBACK_DAYS
from neura_twin.experiments.twin_suite import (
    TwinSuiteError,
    _apply_standardise,
    _regression_metrics,
    _standardise_fit,
    apply_ablation,
    channel_block_indices,
    lag_block_base,
)
from neura_twin.forecasting.cls_metrics import auroc
from neura_twin.forecasting.twin_model import (
    TwinModelConfig,
    build_twin_model,
)

# Generic names for pure layout tests: C = 3 channels, W = 7 days.
CHANNELS = ("a", "b", "c")
N_CHANNELS = len(CHANNELS)
WINDOW = LOOKBACK_DAYS
CW = N_CHANNELS * WINDOW

# Real channel names, so CHANNEL_GROUPS' "sleep" / "screen_phone_usage"
# resolve (apply_ablation looks channels up by name).
ABLATION_CHANNELS = ("sleep", "screen_time", "phone_charge")

# Documented flat layout offsets for C channels and W days.
LAG_BASE = 2 * CW  # also the y_{t-1} anchor index used by the suite
LAG_BLOCK = set(range(LAG_BASE, LAG_BASE + 3))
ROLL_MEAN_BLOCK = set(range(LAG_BASE + 3, LAG_BASE + 3 + N_CHANNELS))
ROLL_STD_BLOCK = set(range(LAG_BASE + 3 + N_CHANNELS, LAG_BASE + 3 + 2 * N_CHANNELS))
ROLL_BLOCK = ROLL_MEAN_BLOCK | ROLL_STD_BLOCK
FEATURE_DIM = 2 * CW + 3 + 2 * N_CHANNELS


def _distinct_row() -> list[float]:
    """One feature row of the exact twin-suite length, value = index."""
    return [float(j) for j in range(FEATURE_DIM)]


def _with_zeroed(row: list[float], expected: set[int]) -> list[float]:
    """The row as apply_ablation should leave it: exactly ``expected``
    replaced by 0.0, everything else untouched."""
    return [0.0 if j in expected else v for j, v in enumerate(row)]


class TestChannelBlockIndices:
    def test_window_slice_is_its_channel_block(self):
        """Channel-major: channel i occupies i*W .. i*W+W-1."""
        ids = channel_block_indices("b", CHANNELS)
        assert set(ids[:WINDOW]) == set(range(1 * WINDOW, 2 * WINDOW))
        assert set(ids[:WINDOW]) == set(range(7, 14))

    def test_mask_slice_follows_the_documented_layout(self):
        """The mask block starts at C*W and repeats the channel-major
        sub-layout, so channel b's masks are C*W + i*W .. +W-1."""
        ids = channel_block_indices("b", CHANNELS)
        assert set(ids[WINDOW : 2 * WINDOW]) == set(range(CW + WINDOW, CW + 2 * WINDOW))
        assert set(ids[WINDOW : 2 * WINDOW]) == set(range(28, 35))

    def test_rolling_mean_and_std_indices(self):
        ids = channel_block_indices("b", CHANNELS)
        assert ids[2 * WINDOW] == LAG_BASE + 3 + 1  # roll mean for "b"
        assert ids[2 * WINDOW + 1] == LAG_BASE + 3 + N_CHANNELS + 1  # roll std

    def test_no_overlap_with_the_lag_block(self):
        for channel in CHANNELS:
            ids = set(channel_block_indices(channel, CHANNELS))
            assert ids & LAG_BLOCK == set()

    def test_window_and_mask_slices_avoid_the_roll_block(self):
        """Neither the window values nor the masks may bleed into the
        rolling-mean / rolling-std blocks."""
        for channel in CHANNELS:
            ids = channel_block_indices(channel, CHANNELS)
            window_and_mask = set(ids[: 2 * WINDOW])
            assert window_and_mask & ROLL_BLOCK == set()

    def test_count_is_two_w_plus_two_per_channel(self):
        """2*W window+mask entries plus one rolling mean and one rolling
        std — with no duplicated index."""
        for channel in CHANNELS:
            ids = channel_block_indices(channel, CHANNELS)
            assert len(ids) == len(set(ids)) == 2 * WINDOW + 2

    def test_exact_expected_set_for_channel_b(self):
        expected = set(range(7, 14)) | set(range(28, 35)) | {46, 49}
        assert set(channel_block_indices("b", CHANNELS)) == expected

    def test_every_channel_matches_the_layout_formula(self):
        for i, channel in enumerate(CHANNELS):
            expected = (
                set(range(i * WINDOW, (i + 1) * WINDOW))
                | set(range(CW + i * WINDOW, CW + (i + 1) * WINDOW))
                | {LAG_BASE + 3 + i, LAG_BASE + 3 + N_CHANNELS + i}
            )
            assert set(channel_block_indices(channel, CHANNELS)) == expected

    def test_lag_block_base_matches_the_layout(self):
        assert lag_block_base(N_CHANNELS) == LAG_BASE == 42


class TestApplyAblation:
    def test_sleep_ablation_zeroes_exactly_the_sleep_indices(self):
        row = _distinct_row()
        ablated = apply_ablation([row], ["sleep"], ABLATION_CHANNELS)[0]
        expected = set(channel_block_indices("sleep", ABLATION_CHANNELS))
        assert expected == set(range(0, 7)) | set(range(21, 28)) | {45, 48}
        assert ablated == _with_zeroed(row, expected)

    def test_sleep_ablation_never_touches_the_target_lags(self):
        """The lags are their own ablation arm ('target_lags'); a channel
        ablation must not silently zero them (that would corrupt the
        persistence null for that arm)."""
        row = _distinct_row()
        ablated = apply_ablation([row], ["sleep"], ABLATION_CHANNELS)[0]
        assert set(channel_block_indices("sleep", ABLATION_CHANNELS)) & LAG_BLOCK == set()
        assert ablated[LAG_BASE : LAG_BASE + 3] == row[LAG_BASE : LAG_BASE + 3]

    def test_target_lags_zeroes_exactly_the_lag_block(self):
        row = _distinct_row()
        ablated = apply_ablation([row], ["target_lags"], ABLATION_CHANNELS)[0]
        assert ablated == _with_zeroed(row, LAG_BLOCK)
        assert LAG_BLOCK == {42, 43, 44}

    def test_unknown_group_raises_twin_suite_error(self):
        row = _distinct_row()
        with pytest.raises(TwinSuiteError):
            apply_ablation([row], ["not_a_group"], ABLATION_CHANNELS)

    def test_multi_channel_group_zeroes_the_union(self):
        row = _distinct_row()
        ablated = apply_ablation([row], ["screen_phone_usage"], ABLATION_CHANNELS)[0]
        expected = set(channel_block_indices("screen_time", ABLATION_CHANNELS)) | set(
            channel_block_indices("phone_charge", ABLATION_CHANNELS)
        )
        assert expected == (
            set(range(7, 21)) | set(range(28, 42)) | {46, 47, 49, 50}
        )
        assert ablated == _with_zeroed(row, expected)

    def test_empty_drop_is_a_no_op(self):
        row = _distinct_row()
        assert apply_ablation([row], [], ABLATION_CHANNELS) == [row]


class TestRegressionMetrics:
    def test_perfect_predictions(self):
        metrics = _regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
        assert metrics["mae"] == 0.0
        assert metrics["rmse"] == 0.0
        assert metrics["r2"] == 1.0
        assert metrics["spearman"] == pytest.approx(1.0)
        assert metrics["n"] == 3

    def test_constant_truth_with_nonzero_error_does_not_raise(self):
        """ss_tot is 0, so R² is undefined: the implementation returns
        nan instead of raising or inventing a number."""
        metrics = _regression_metrics([5.0, 5.0, 5.0], [1.0, 2.0, 4.0])
        assert math.isnan(metrics["r2"])
        assert math.isnan(metrics["spearman"])  # constant truth: no ranking
        assert metrics["mae"] == pytest.approx(8.0 / 3.0)

    def test_hand_computed_small_case(self):
        """y = [1,2,3], pred = [2,2,2]: residuals are (-1, 0, 1), so
        ss_res = 2, mae = 2/3, mse = 2/3, rmse = sqrt(2/3); ss_tot = 2,
        hence R² = 1 - 2/2 = 0. All-equal predictions have var_b = 0, so
        Spearman is nan by the implementation's tie handling."""
        metrics = _regression_metrics([1.0, 2.0, 3.0], [2.0, 2.0, 2.0])
        assert metrics["mae"] == pytest.approx(2.0 / 3.0)
        assert metrics["rmse"] == pytest.approx(math.sqrt(2.0 / 3.0))
        assert metrics["r2"] == pytest.approx(0.0)
        assert math.isnan(metrics["spearman"])


class TestStandardise:
    def _matrix(self) -> list[list[float]]:
        # Column 0 is the constant anchor, column 1 varies.
        return [[5.0, 1.0], [5.0, 2.0], [5.0, 3.0]]

    def test_skip_leaves_the_anchor_raw_and_standardises_other_columns(self):
        mean, std = _standardise_fit(self._matrix())
        assert mean == pytest.approx([5.0, 2.0])
        applied = _apply_standardise(
            self._matrix(), mean, std, skip_indices={0}
        )
        assert [row[0] for row in applied] == [5.0, 5.0, 5.0]  # RAW, index units
        col1 = [row[1] for row in applied]
        assert sum(col1) / len(col1) == pytest.approx(0.0)
        assert sum(v * v for v in col1) / (len(col1) - 1) == pytest.approx(1.0)

    def test_without_skip_all_columns_are_standardised(self):
        mean, std = _standardise_fit(self._matrix())
        applied = _apply_standardise(self._matrix(), mean, std)
        # (v - mean) / std applied to every column, including the anchor.
        assert applied == [[0.0, -1.0], [0.0, 0.0], [0.0, 1.0]]


class TestTwinModelPersistenceResidualSmoke:
    def test_forward_shape_anchor_bounded_and_parameter_count(self):
        """Integration smoke: the twin model built for the suite's shape
        (C=3, W=7, feature_dim 51, anchor at the y_{t-1} index 42) takes
        a batch, returns one scalar per window, and — freshly
        initialised — stays a bounded delta away from the anchor."""
        torch = pytest.importorskip("torch")

        assert FEATURE_DIM == 2 * 3 * 7 + 3 + 2 * 3 == 51
        assert lag_block_base(3) == 42  # the anchor index the suite passes
        model = build_twin_model(
            TwinModelConfig(
                feature_dim=51,
                window_size=7,
                n_channels=3,
                anchor_feature_index=42,
            )
        )
        model.eval()
        assert model.parameter_count() > 0

        batch = 4
        x = torch.zeros(batch, 51)
        x[:, 42] = 5.0  # only the y_{t-1} anchor is nonzero
        with torch.no_grad():
            out = model(x)
        assert out.shape == (batch,)
        assert max(abs(value - 5.0) for value in out.tolist()) < 100


class TestAurocTies:
    def test_all_scores_equal_gives_exactly_chance(self):
        scores = [1.0, 1.0, 1.0, 1.0]
        labels = [True, False, True, False]
        assert auroc(scores, labels) == 0.5

    def test_ties_spanning_both_classes_give_exactly_chance(self):
        """Every positive is tied with a negative, so U is exactly half
        the positive-negative pairs."""
        scores = [1.0, 1.0, 2.0, 2.0]
        labels = [True, False, True, False]
        assert auroc(scores, labels) == 0.5

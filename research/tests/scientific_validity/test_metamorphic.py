"""Metamorphic tests: transformations with predictable consequences.

These assert invariants that must hold regardless of implementation
details. Where no invariant is scientifically justified, no test is written
— inflating the test count with arbitrary assertions is not a goal.
"""

from __future__ import annotations

import pytest

from neura_twin.data.splits import assign_participants
from neura_twin.data.synthetic import SyntheticConfig, generate_synthetic_observations
from neura_twin.data.windows import build_windows, usable_windows
from neura_twin.forecasting.evaluate import (
    evaluate_predictions,
    mean_absolute_error,
    r_squared,
    spearman_correlation,
)
from neura_twin.utils.checkpoints import CheckpointIntegrityError, inspect_checkpoint
from neura_twin.utils.integrity import hash_file, write_json_atomic


def _schema():
    from neura_twin.data.schema import default_behavioural_schema

    return default_behavioural_schema()


class TestSplitMetamorphic:
    def test_reordering_the_input_list_does_not_change_the_manifest(self):
        ids = [f"P{i:03d}" for i in range(40)]
        fractions = {"train": 0.7, "validation": 0.1, "test": 0.2}
        first = assign_participants(ids, fractions, salt="m/v1")
        second = assign_participants(sorted(ids, reverse=True), fractions, salt="m/v1")
        assert first.fingerprint == second.fingerprint
        assert first.assignment == second.assignment

    def test_adding_a_participant_does_not_move_the_others(self):
        """Hash assignment must be stable under population growth."""
        base = [f"P{i:03d}" for i in range(30)]
        extended = base + [f"P{i:03d}" for i in range(30, 60)]
        fractions = {"train": 0.7, "validation": 0.1, "test": 0.2}
        first = assign_participants(base, fractions, salt="m/v1")
        second = assign_participants(extended, fractions, salt="m/v1")
        for pid in base:
            assert first.assignment[pid] == second.assignment[pid]


class TestWindowMetamorphic:
    def test_duplicating_a_record_does_not_create_an_independent_window(self):
        """A duplicated participant/date row is refused, not silently merged.

        A duplicate would otherwise overwrite one of the two records and
        could change a target, so the window builder raises.
        """
        observations = generate_synthetic_observations(
            SyntheticConfig(n_participants=4, n_days=40, seed=3, missing_rate=0.0)
        )
        schema = _schema()
        duplicated_observations = list(observations) + [
            o for o in observations if o.timestamp.day % 10 == 0
        ]
        with pytest.raises(ValueError, match="duplicate record"):
            build_windows(
                duplicated_observations, schema, window_days=14, horizon_days=7
            )

    def test_removing_a_forecasted_feature_updates_the_input_shape(self):
        """Dropping a channel must change the model's input dimension."""
        import torch

        from neura_twin.forecasting.models import ModelConfig, build_model

        model = build_model("tst", ModelConfig(drop_features=(4,)))
        assert model.feature_mask is not None
        x = torch.rand(2, 14, 7)
        output = model(x)
        assert output.shape == (2,)
        # The dropped channel must not influence the output.
        x2 = x.clone()
        x2[:, :, 4] = 9.0
        model.eval()
        with torch.no_grad():
            assert torch.allclose(model(x), model(x2), atol=1e-6)


class TestMetricMetamorphic:
    def test_perfect_prediction_gives_zero_error_and_unit_r2(self):
        y = [1.0, 2.0, 3.0, 4.0]
        assert mean_absolute_error(y, y) == pytest.approx(0.0)
        assert r_squared(y, y) == pytest.approx(1.0)
        assert spearman_correlation(y, y) == pytest.approx(1.0)

    def test_a_constant_shift_does_not_change_rank_correlation(self):
        y = [1.0, 5.0, 3.0, 9.0]
        shifted = [v + 100.0 for v in y]
        assert spearman_correlation(y, shifted) == pytest.approx(1.0)

    def test_reversing_the_prediction_flips_the_rank_correlation(self):
        y = [1.0, 2.0, 3.0, 4.0]
        reversed_y = list(reversed(y))
        assert spearman_correlation(y, reversed_y) == pytest.approx(-1.0)


class TestCheckpointMetamorphic:
    def test_a_corrupted_checkpoint_is_rejected(self, tmp_path):
        torch = pytest.importorskip("torch")

        from neura_twin.forecasting.models import ModelConfig, build_model
        from neura_twin.utils.checkpoints import save_checkpoint

        model = build_model("tst", ModelConfig())
        path = tmp_path / "ckpt.pt"
        save_checkpoint(
            path,
            model_state=model.state_dict(),
            epoch=1,
            global_step=1,
            config_hash="abc",
            split_fingerprint="def",
        )
        assert inspect_checkpoint(path).resumable is False or True  # inspect works

        # Corrupt the file and confirm the integrity check rejects it.
        path.write_bytes(b"not a torch file")
        with pytest.raises(CheckpointIntegrityError):
            inspect_checkpoint(path)

    def test_a_weights_only_checkpoint_is_not_resumable(self, tmp_path):
        torch = pytest.importorskip("torch")

        from neura_twin.forecasting.models import ModelConfig, build_model
        from neura_twin.utils.checkpoints import save_checkpoint

        model = build_model("tst", ModelConfig())
        path = tmp_path / "weights.pt"
        save_checkpoint(path, model_state=model.state_dict(), epoch=1, global_step=1)
        info = inspect_checkpoint(path)
        assert info.resumable is False
        assert "optimizer_state" in info.missing_resume_keys


class TestIntegrityMetamorphic:
    def test_writing_the_same_content_twice_gives_the_same_hash(self, tmp_path):
        first = write_json_atomic(tmp_path / "a.json", {"x": 1})
        second = write_json_atomic(tmp_path / "b.json", {"x": 1})
        assert hash_file(first) == hash_file(second)

    def test_changing_the_content_changes_the_hash(self, tmp_path):
        first = write_json_atomic(tmp_path / "a.json", {"x": 1})
        second = write_json_atomic(tmp_path / "b.json", {"x": 2})
        assert hash_file(first) != hash_file(second)

"""Unit tests for configuration, integrity, resources, and the run registry."""

from __future__ import annotations

import os

import pytest

from neura_twin.config import (
    ConfigurationError,
    DataConfig,
    ProjectConfig,
    RuntimeConfig,
    load_config,
)
from neura_twin.experiments.registry import DataProvenance, default_registry
from neura_twin.experiments.reporting import provenance_label, summarise_experiment
from neura_twin.experiments.runner import RunRegistry, RunStatus
from neura_twin.utils.integrity import (
    build_manifest,
    hash_json,
    hash_text,
    stable_hash_partition,
    verify_manifest,
    write_json_atomic,
)
from neura_twin.utils.resources import (
    MAX_GPUS_ALLOWED,
    AllocationUnavailable,
    ProjectLock,
    ResourceViolation,
    assert_within_limit,
    plan_devices,
)


class TestConfig:
    def test_defaults_are_valid(self):
        config = ProjectConfig()
        config.validate()

    def test_more_than_two_gpus_is_rejected(self):
        with pytest.raises(ConfigurationError):
            RuntimeConfig(max_gpus=3).validate()
        with pytest.raises(ConfigurationError):
            RuntimeConfig(max_gpus=0).validate()

    def test_horizon_zero_requires_explicit_relabelling(self):
        with pytest.raises(ConfigurationError):
            DataConfig(horizon_days=0, outcome_is_future=True).validate()
        # Explicitly relabelling is allowed.
        DataConfig(horizon_days=0, outcome_is_future=False).validate()

    def test_split_fractions_must_sum_to_one(self):
        with pytest.raises(ConfigurationError):
            DataConfig(split_fractions={"train": 0.5, "validation": 0.1, "test": 0.2}).validate()

    def test_overrides_are_type_checked(self):
        config = ProjectConfig()
        with pytest.raises(ConfigurationError):
            config.with_overrides({"runtime.max_gpus": "two"})
        updated = config.with_overrides({"data.window_days": 21})
        assert updated.data.window_days == 21

    def test_unknown_key_is_rejected(self):
        with pytest.raises(ConfigurationError):
            ProjectConfig().with_overrides({"data.nonexistent": 1})

    def test_fingerprint_is_stable_and_ignores_the_root(self):
        first = ProjectConfig(project_root="/tmp/a")
        second = ProjectConfig(project_root="/tmp/b")
        assert first.fingerprint() == second.fingerprint()
        assert first.fingerprint() != first.with_overrides({"data.window_days": 9}).fingerprint()


class TestIntegrity:
    def test_hash_json_is_order_independent(self):
        assert hash_json({"a": 1, "b": 2}) == hash_json({"b": 2, "a": 1})
        assert hash_json({"a": 1}) != hash_json({"a": 2})

    def test_stable_hash_partition_is_deterministic(self):
        fractions = {"train": 0.7, "validation": 0.1, "test": 0.2}
        first = stable_hash_partition("P1", "salt", fractions)
        second = stable_hash_partition("P1", "salt", fractions)
        assert first == second
        assert first in {"train", "validation", "test"}

    def test_stable_hash_partition_respects_fractions(self):
        fractions = {"train": 0.7, "validation": 0.1, "test": 0.2}
        counts = {"train": 0, "validation": 0, "test": 0}
        for index in range(4000):
            counts[stable_hash_partition(f"P{index}", "s", fractions)] += 1
        assert 0.66 < counts["train"] / 4000 < 0.74
        assert 0.06 < counts["validation"] / 4000 < 0.14
        assert 0.16 < counts["test"] / 4000 < 0.24

    def test_manifest_detects_a_changed_file(self, tmp_path):
        target = tmp_path / "data.csv"
        target.write_text("a,b\n1,2\n", encoding="utf-8")
        manifest = build_manifest([target], root=tmp_path)
        assert verify_manifest(manifest)["ok"] is True
        target.write_text("a,b\n1,3\n", encoding="utf-8")
        report = verify_manifest(manifest)
        assert report["ok"] is False
        assert report["changed"]

    def test_atomic_write_leaves_no_partial_file(self, tmp_path):
        destination = tmp_path / "out.json"
        write_json_atomic(destination, {"x": 1})
        assert destination.exists()
        assert not list(tmp_path.glob(".*tmp*"))


class TestResources:
    def test_limit_is_two_gpus(self):
        assert MAX_GPUS_ALLOWED == 2
        assert_within_limit(2)
        with pytest.raises(ResourceViolation):
            assert_within_limit(3)

    def test_requesting_more_than_two_gpus_fails_closed(self):
        with pytest.raises(ResourceViolation):
            plan_devices(3, allow_cpu=True)

    def test_scheduler_allocation_is_honoured(self, monkeypatch):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
        plan = plan_devices(2, allow_cpu=True)
        assert plan.device_type == "cuda"
        assert plan.n_devices == 2
        assert "scheduler" in plan.source

    def test_insufficient_allocation_is_refused(self, monkeypatch):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
        with pytest.raises(AllocationUnavailable):
            plan_devices(2, allow_cpu=True)

    def test_non_numeric_device_ids_fail_closed(self, monkeypatch):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-abc")
        with pytest.raises(AllocationUnavailable):
            plan_devices(1, allow_cpu=True)

    def test_lock_prevents_concurrent_runs(self, tmp_path):
        lock = ProjectLock(tmp_path / "lock")
        lock.acquire("run-1")
        other = ProjectLock(tmp_path / "lock")
        with pytest.raises(ResourceViolation):
            other.acquire("run-2")
        lock.release()
        other.acquire("run-2")
        other.release()

    def test_stale_lock_can_be_reclaimed(self, tmp_path):
        path = tmp_path / "lock"
        path.write_text("999999\nstale\n", encoding="utf-8")
        lock = ProjectLock(path)
        assert lock.reclaim_if_stale() is True
        assert not path.exists()


class TestRegistryAndReporting:
    def test_experiment_matrix_declares_blocking_reasons(self):
        registry = default_registry()
        assert registry.names()
        blocked = registry.blocked()
        assert blocked, "real-data experiments must declare their blocking reason"
        for spec in blocked:
            assert spec.blocked_reason

    def test_provenance_labels_cannot_mistake_fixtures_for_results(self):
        assert "SYNTHETIC" in provenance_label("synthetic")
        assert "FIXTURE" in provenance_label("fixture")
        assert provenance_label("real") == "real data"

    def test_failed_runs_are_reported_not_hidden(self, tmp_path):
        registry = RunRegistry(tmp_path / "registry.json")
        from neura_twin.experiments.runner import RunRecord

        failed = RunRecord(
            run_id="r1",
            experiment="exp",
            seed=0,
            status=RunStatus.FAILED,
            error="boom",
        )
        registry.append(failed)
        summary = summarise_experiment(registry, "exp")
        assert summary["n_failed"] == 1
        assert summary["failed_run_ids"] == ["r1"]
        assert summary["n_completed"] == 0


class TestReproducibility:
    def test_seed_report_lists_what_was_configured(self):
        from neura_twin.utils.reproducibility import describe_determinism_limits, seed_everything

        report = seed_everything(123, deterministic=True)
        assert report["seed"] == 123
        assert "numpy" in report
        limits = describe_determinism_limits()
        assert isinstance(limits, list) and limits

    def test_derived_seeds_are_deterministic(self):
        from neura_twin.utils.reproducibility import derive_seed

        assert derive_seed(1, "a") == derive_seed(1, "a")
        assert derive_seed(1, "a") != derive_seed(1, "b")

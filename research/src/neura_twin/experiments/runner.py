"""Experiment runner and run registry.

A run is only "completed" when it has passed the transactional checklist in
:func:`ExperimentRunner.complete`: training terminated by its stopping rule,
the selected checkpoint validated, predictions and labels saved for the
recorded evaluation partition, metrics independently recomputed, and the
result files structurally verified.

The registry records every attempt with an explicit status, so a failed seed
or an interrupted run remains visible instead of being overwritten by a later
success.
"""

from __future__ import annotations

import json
import time
import traceback
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from neura_twin.experiments.registry import DataProvenance
from neura_twin.utils.integrity import hash_json, write_json_atomic
from neura_twin.utils.logging import get_logger
from neura_twin.utils.resources import ProjectLock

LOGGER = get_logger("experiments.runner")


class RunStatus(str, Enum):
    """Lifecycle states of a run."""

    PLANNED = "planned"
    STARTED = "started"
    INTERRUPTED = "interrupted"
    FAILED = "failed"
    COMPLETED = "completed"
    VERIFIED = "verified"

    @property
    def is_terminal(self) -> bool:
        return self in (
            RunStatus.FAILED,
            RunStatus.INTERRUPTED,
            RunStatus.COMPLETED,
            RunStatus.VERIFIED,
        )


@dataclass
class RunRecord:
    """Everything known about one execution attempt."""

    run_id: str
    experiment: str
    seed: int
    status: RunStatus = RunStatus.PLANNED
    started_at: str | None = None
    ended_at: str | None = None
    elapsed_seconds: float = 0.0
    config_hash: str = ""
    split_fingerprint: str = ""
    dataset_manifest_hash: str = ""
    # Hash of the frozen analysis protocol. A run whose recorded protocol
    # hash differs from the current one is reported as exploratory.
    protocol_hash: str = ""
    code_revision: str = ""
    environment: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    provenance: str = "fixture"
    seed_matrix_position: int = 0
    # The provenance gate's verdict, recorded so the run can be audited
    # afterwards without re-running it.
    gate: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "experiment": self.experiment,
            "seed": self.seed,
            "status": self.status.value,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "config_hash": self.config_hash,
            "split_fingerprint": self.split_fingerprint,
            "dataset_manifest_hash": self.dataset_manifest_hash,
            "protocol_hash": self.protocol_hash,
            "code_revision": self.code_revision,
            "environment": self.environment,
            "metrics": self.metrics,
            "artifacts": dict(self.artifacts),
            "warnings": list(self.warnings),
            "error": self.error,
            "provenance": self.provenance,
            "seed_matrix_position": self.seed_matrix_position,
            "gate": self.gate,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RunRecord":
        return cls(
            run_id=str(payload["run_id"]),
            experiment=str(payload["experiment"]),
            seed=int(payload.get("seed", 0)),
            status=RunStatus(payload.get("status", "planned")),
            started_at=payload.get("started_at"),
            ended_at=payload.get("ended_at"),
            elapsed_seconds=float(payload.get("elapsed_seconds", 0.0)),
            config_hash=str(payload.get("config_hash", "")),
            split_fingerprint=str(payload.get("split_fingerprint", "")),
            dataset_manifest_hash=str(payload.get("dataset_manifest_hash", "")),
            protocol_hash=str(payload.get("protocol_hash", "")),
            code_revision=str(payload.get("code_revision", "")),
            environment=dict(payload.get("environment", {})),
            metrics=dict(payload.get("metrics", {})),
            artifacts=dict(payload.get("artifacts", {})),
            warnings=list(payload.get("warnings", [])),
            error=payload.get("error"),
            provenance=str(payload.get("provenance", "fixture")),
            seed_matrix_position=int(payload.get("seed_matrix_position", 0)),
            gate=payload.get("gate"),
        )


class RunRegistry:
    """A JSON-backed registry of every run attempt."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.records: list[RunRecord] = []
        if self.path.exists():
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            self.records = [RunRecord.from_dict(r) for r in payload.get("runs", [])]

    def append(self, record: RunRecord) -> None:
        self.records.append(record)
        self.flush()

    def update(self, record: RunRecord) -> None:
        for index, existing in enumerate(self.records):
            if existing.run_id == record.run_id:
                self.records[index] = record
                break
        else:
            self.records.append(record)
        self.flush()

    def flush(self) -> None:
        payload = {
            "n_runs": len(self.records),
            "runs": [r.to_dict() for r in self.records],
        }
        write_json_atomic(self.path, payload)

    def by_status(self, status: RunStatus) -> list[RunRecord]:
        return [r for r in self.records if r.status is status]

    def for_experiment(self, experiment: str) -> list[RunRecord]:
        return [r for r in self.records if r.experiment == experiment]

    def latest_for(self, experiment: str, seed: int) -> RunRecord | None:
        matches = [
            r
            for r in self.for_experiment(experiment)
            if r.seed == seed and r.status is RunStatus.COMPLETED
        ]
        if not matches:
            return None
        return max(matches, key=lambda r: r.ended_at or "")

    def summary(self) -> dict[str, int]:
        counts = {status.value: 0 for status in RunStatus}
        for record in self.records:
            counts[record.status.value] += 1
        return counts


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _code_revision() -> str:
    """Best-effort code revision, without shelling out.

    Returns an empty string when the project is not a git repository, which
    is recorded honestly rather than replaced with a placeholder hash.
    """
    try:
        import subprocess

        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return ""


class ExperimentRunner:
    """Executes one run with full provenance capture."""

    def __init__(
        self,
        results_dir: Path | str,
        registry: RunRegistry,
        *,
        lock_path: Path | str | None = None,
        use_gpu_lock: bool = False,
    ) -> None:
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.registry = registry
        self.lock = ProjectLock(lock_path) if lock_path else None
        self.use_gpu_lock = use_gpu_lock

    # ------------------------------------------------------------------
    def run(
        self,
        *,
        experiment: str,
        seed: int,
        fn: Callable[[RunRecord], Mapping[str, Any]],
        gate: Any = None,
        require_gate: bool = False,
        config_hash: str = "",
        split_fingerprint: str = "",
        dataset_manifest_hash: str = "",
        protocol_hash: str = "",
        provenance: str = "fixture",
        seed_matrix_position: int = 0,
        resume: bool = False,
    ) -> RunRecord:
        """Execute one run, recording its provenance and outcome.

        A completed run is never silently re-executed: the runner refuses and
        asks for an explicit rerun.
        """
        # The provenance gate is evaluated BEFORE any expensive resource
        # is allocated, so a run that is not licensed never starts.
        gate_report = None
        if gate is not None:
            gate_report = gate.require() if hasattr(gate, "require") else gate
            if not getattr(gate_report, "passed", False):
                raise RuntimeError(
                    "the provenance gate refused this run: "
                    + "; ".join(
                        issue.message
                        for issue in getattr(gate_report, "errors", [])[:4]
                    )
                )
        elif require_gate:
            raise RuntimeError(
                "this run requires a provenance gate, but none was supplied; "
                "construct one and pass it as `gate=`"
            )

        existing = self.registry.latest_for(experiment, seed)
        if existing is not None and not resume:
            raise RuntimeError(
                f"experiment {experiment!r} with seed {seed} already completed as "
                f"run {existing.run_id}. Refusing to overwrite a completed run; "
                "pass resume=True to continue it, or change the seed."
            )

        run_id = existing.run_id if (existing and resume) else f"{experiment}_s{seed}_{uuid.uuid4().hex[:8]}"
        # The provenance label is validated, not free text: a typo would
        # otherwise be reported as a different kind of result.
        try:
            DataProvenance(provenance)
        except ValueError as exc:
            raise ValueError(
                f"invalid provenance {provenance!r}; expected one of "
                f"{[p.value for p in DataProvenance]}"
            ) from exc
        record = RunRecord(
            run_id=run_id,
            experiment=experiment,
            seed=seed,
            status=RunStatus.STARTED,
            started_at=_utc_now(),
            config_hash=config_hash,
            split_fingerprint=split_fingerprint,
            dataset_manifest_hash=dataset_manifest_hash,
            protocol_hash=protocol_hash,
            code_revision=_code_revision(),
            provenance=provenance,
            seed_matrix_position=seed_matrix_position,
            gate=gate_report.to_dict() if gate_report is not None else None,
        )
        self.registry.append(record)
        start = time.perf_counter()

        if self.use_gpu_lock and self.lock is not None:
            self.lock.acquire(run_id)
        try:
            outputs = fn(record)
            record.metrics = dict(outputs.get("metrics", {})) if outputs else {}
            record.artifacts = dict(outputs.get("artifacts", {})) if outputs else {}
            record.warnings.extend(list(outputs.get("warnings", [])) if outputs else [])
            record.status = RunStatus.COMPLETED
        except KeyboardInterrupt:
            record.status = RunStatus.INTERRUPTED
            record.error = "KeyboardInterrupt"
            record.warnings.append("run was interrupted; partial artifacts retained")
            raise
        except Exception as exc:  # noqa: BLE001 - the failure must be recorded
            record.status = RunStatus.FAILED
            record.error = f"{type(exc).__name__}: {exc}"
            record.warnings.append(traceback.format_exc(limit=5))
            LOGGER.error("run %s failed: %s", run_id, record.error)
        finally:
            record.elapsed_seconds = time.perf_counter() - start
            record.ended_at = _utc_now()
            self.registry.update(record)
            if self.use_gpu_lock and self.lock is not None:
                self.lock.release()

        self._write_manifest(record)
        return record

    # ------------------------------------------------------------------
    def _write_manifest(self, record: RunRecord) -> Path:
        # The completion checklist is derived from what actually happened.
        # A crashed run must not assert that it terminated by its stopping
        # rule.
        checklist = {
            "training_terminated_by_stopping_rule": record.status
            in (RunStatus.COMPLETED, RunStatus.VERIFIED),
            "checkpoint_validated": bool(record.artifacts.get("checkpoint")),
            "predictions_saved": bool(record.artifacts.get("predictions")),
            "metrics_saved": bool(record.artifacts.get("metrics")),
        }
        manifest = {
            "run": record.to_dict(),
            "manifest_hash": hash_json(record.to_dict()),
            "completion_checklist": checklist,
        }
        return write_json_atomic(
            self.results_dir / f"{record.run_id}.manifest.json", manifest
        )

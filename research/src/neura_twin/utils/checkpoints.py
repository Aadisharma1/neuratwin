"""Atomic checkpoints with integrity verification and honest resume.

A checkpoint is *resumable* only when every state component needed to
continue training is present. A checkpoint that omits the optimiser state is
a weights-only artefact: it may be loaded for inference, but it is never
reported as a resumable run, and a run restarted from it is recorded as a
**new** run, not a continuation.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from neura_twin.utils.integrity import hash_file, write_json_atomic

# Components required for a checkpoint to be considered resumable.
RESUME_REQUIRED_KEYS = (
    "model_state",
    "optimizer_state",
    "scheduler_state",
    "rng_state",
    "epoch",
    "global_step",
    "config_hash",
    "split_fingerprint",
)


class CheckpointIntegrityError(RuntimeError):
    """Raised when a checkpoint is corrupt, truncated, or inconsistent."""


@dataclass
class CheckpointInfo:
    """Summary of a stored checkpoint."""

    path: Path
    sha256: str
    resumable: bool
    epoch: int
    global_step: int
    config_hash: str
    split_fingerprint: str
    missing_resume_keys: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "sha256": self.sha256,
            "resumable": self.resumable,
            "epoch": self.epoch,
            "global_step": self.global_step,
            "config_hash": self.config_hash,
            "split_fingerprint": self.split_fingerprint,
            "missing_resume_keys": list(self.missing_resume_keys),
        }


def _torch():
    import torch  # noqa: PLC0415 - optional at import time by design

    return torch


def save_checkpoint(
    path: Path | str,
    *,
    model_state: dict[str, Any],
    model_config: dict[str, Any] | None = None,
    optimizer_state: dict[str, Any] | None = None,
    scheduler_state: dict[str, Any] | None = None,
    rng_state: dict[str, Any] | None = None,
    epoch: int = 0,
    global_step: int = 0,
    config_hash: str = "",
    split_fingerprint: str = "",
    extra: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
) -> CheckpointInfo:
    """Write a checkpoint atomically and verify it before publishing.

    The file is written to a temporary path, re-opened and checked for
    loadability, and only then moved into its final name. A crash therefore
    leaves either the previous checkpoint or nothing — never a truncated file
    that looks valid.
    """
    torch = _torch()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "model_state": model_state,
        # The architecture, so that a non-default model can be reloaded.
        "model_config": dict(model_config or {}),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "config_hash": config_hash,
        "split_fingerprint": split_fingerprint,
        "metrics": metrics or {},
        "extra": extra or {},
        "format_version": 1,
    }
    if optimizer_state is not None:
        payload["optimizer_state"] = optimizer_state
    if scheduler_state is not None:
        payload["scheduler_state"] = scheduler_state
    if rng_state is not None:
        payload["rng_state"] = rng_state

    handle = tempfile.NamedTemporaryFile(
        "wb", dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp", delete=False
    )
    tmp_path = Path(handle.name)
    try:
        with handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        # Verify before publishing.
        _verify_loadable(tmp_path)
        tmp_path.replace(destination)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return inspect_checkpoint(destination)


def _verify_loadable(path: Path) -> None:
    torch = _torch()
    try:
        loaded = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise CheckpointIntegrityError(
            f"checkpoint at {path} could not be loaded after writing: {exc}"
        ) from exc
    if not isinstance(loaded, dict) or "model_state" not in loaded:
        raise CheckpointIntegrityError(
            f"checkpoint at {path} is missing the 'model_state' component"
        )


def inspect_checkpoint(path: Path | str) -> CheckpointInfo:
    """Inspect a checkpoint without loading it onto a device."""
    torch = _torch()
    file_path = Path(path)
    if not file_path.exists():
        raise CheckpointIntegrityError(f"checkpoint not found: {file_path}")
    try:
        payload = torch.load(file_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise CheckpointIntegrityError(
            f"checkpoint at {file_path} is corrupt and cannot be read: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise CheckpointIntegrityError(
            f"checkpoint at {file_path} has an unexpected structure: {type(payload)!r}"
        )
    missing = tuple(k for k in RESUME_REQUIRED_KEYS if k not in payload)
    return CheckpointInfo(
        path=file_path,
        sha256=hash_file(file_path),
        resumable=not missing,
        epoch=int(payload.get("epoch", 0)),
        global_step=int(payload.get("global_step", 0)),
        config_hash=str(payload.get("config_hash", "")),
        split_fingerprint=str(payload.get("split_fingerprint", "")),
        missing_resume_keys=missing,
    )


def load_checkpoint(
    path: Path | str,
    *,
    expect_config_hash: str | None = None,
    expect_split_fingerprint: str | None = None,
    for_resume: bool = False,
) -> dict[str, Any]:
    """Load a checkpoint after verifying its integrity and provenance.

    When ``for_resume`` is set, the checkpoint must contain every state
    component required to continue training; otherwise the load fails loudly
    instead of silently restarting from step zero.
    """
    torch = _torch()
    file_path = Path(path)
    info = inspect_checkpoint(file_path)
    payload = torch.load(file_path, map_location="cpu", weights_only=False)

    if expect_config_hash and info.config_hash != expect_config_hash:
        raise CheckpointIntegrityError(
            f"checkpoint config hash {info.config_hash!r} does not match the "
            f"current configuration {expect_config_hash!r}; refusing to resume "
            "a run under a changed configuration."
        )
    if expect_split_fingerprint and info.split_fingerprint != expect_split_fingerprint:
        raise CheckpointIntegrityError(
            f"checkpoint split fingerprint {info.split_fingerprint!r} does not "
            f"match the current split {expect_split_fingerprint!r}; refusing to "
            "resume a run against a different data partition."
        )
    if for_resume and not info.resumable:
        raise CheckpointIntegrityError(
            f"checkpoint at {file_path} is not resumable; missing "
            f"{list(info.missing_resume_keys)}. A run restarted from it must be "
            "recorded as a new run, not a continuation."
        )
    return payload


def find_latest_valid_checkpoint(directory: Path | str, pattern: str = "*.pt") -> CheckpointInfo | None:
    """Return the most recent *valid* checkpoint in a directory.

    Corrupt files are skipped (and reported through the exception-free
    return), so recovery from an interrupted write is possible.
    """
    root = Path(directory)
    if not root.exists():
        return None
    candidates: list[Path] = sorted(root.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    for candidate in candidates:
        try:
            return inspect_checkpoint(candidate)
        except CheckpointIntegrityError:
            continue
    return None


def write_checkpoint_manifest(
    directory: Path | str,
    info: CheckpointInfo,
    *,
    run_id: str,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Record checkpoint provenance next to the checkpoint itself."""
    payload = {"run_id": run_id, "checkpoint": info.to_dict(), **(extra or {})}
    return write_json_atomic(Path(directory) / f"{info.path.stem}.manifest.json", payload)

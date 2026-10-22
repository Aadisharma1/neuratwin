"""Resource and device-allocation guards.

The project is permitted to use at most two GPUs, and only one GPU
experiment may run at a time. These rules are enforced in code, not merely
documented, so that an accidental third device cannot be used even if a
launcher is bypassed.
"""

from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_GPUS_ALLOWED = 2


class ResourceViolation(RuntimeError):
    """Raised when a requested configuration would break a hard limit."""


class AllocationUnavailable(RuntimeError):
    """Raised when no valid GPU allocation can be verified."""


@dataclass(frozen=True)
class DevicePlan:
    """The effective device plan for a run."""

    device_type: str
    device_ids: tuple[int, ...]
    visible_device_count: int
    source: str

    @property
    def n_devices(self) -> int:
        return len(self.device_ids)

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_type": self.device_type,
            "device_ids": list(self.device_ids),
            "n_devices": self.n_devices,
            "visible_device_count": self.visible_device_count,
            "source": self.source,
        }


def scheduler_visible_device_ids() -> tuple[int, ...] | None:
    """Physical device ids assigned by a scheduler, if one is in use.

    Slurm exposes the assigned devices through ``CUDA_VISIBLE_DEVICES`` as
    *physical* ordinals that are then re-mapped to logical ids. The logical
    ids are what the process may use; the physical ids are recorded for
    traceability. Returns ``None`` when no scheduler assignment is present.
    """
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return None
    raw = raw.strip()
    if not raw:
        return ()
    ids: list[int] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        if not re.fullmatch(r"\d+", token):
            # UUID-style identifiers are valid but cannot be validated here.
            raise AllocationUnavailable(
                f"CUDA_VISIBLE_DEVICES contains a non-numeric identifier {token!r}; "
                "the allocation cannot be verified automatically. Re-run with "
                "explicit numeric device ids or unset the variable."
            )
        ids.append(int(token))
    return tuple(ids)


def plan_devices(requested_gpus: int = 1, *, allow_cpu: bool = True) -> DevicePlan:
    """Determine the effective device plan, failing closed when unclear.

    The rules, in order:

    1. If a scheduler assignment is present, honour it exactly and never
       exceed it.
    2. Otherwise, use the physically visible CUDA devices.
    3. Never return more than two devices.
    """
    if requested_gpus < 1:
        raise ResourceViolation(f"requested_gpus must be >= 1; got {requested_gpus}")
    if requested_gpus > MAX_GPUS_ALLOWED:
        raise ResourceViolation(
            f"requested_gpus={requested_gpus} exceeds the hard limit of "
            f"{MAX_GPUS_ALLOWED}. The project may never use more than two GPUs."
        )

    scheduled = scheduler_visible_device_ids()
    if scheduled is not None:
        if len(scheduled) < requested_gpus:
            raise AllocationUnavailable(
                f"The scheduler assigned {len(scheduled)} GPU(s) but "
                f"{requested_gpus} were requested. The allocation is not "
                "sufficient; do not bypass the scheduler."
            )
        chosen = scheduled[:requested_gpus]
        return DevicePlan(
            device_type="cuda",
            device_ids=tuple(range(len(chosen))),
            visible_device_count=len(scheduled),
            source=f"scheduler(CUDA_VISIBLE_DEVICES={raw_visible()})",
        )

    try:
        import torch

        if torch.cuda.is_available():
            visible = torch.cuda.device_count()
            if visible < requested_gpus:
                raise AllocationUnavailable(
                    f"{visible} CUDA device(s) visible but {requested_gpus} requested."
                )
            if visible > MAX_GPUS_ALLOWED:
                # The project may still use two of them, but the mapping is
                # recorded so the choice is explicit rather than implicit.
                pass
            return DevicePlan(
                device_type="cuda",
                device_ids=tuple(range(requested_gpus)),
                visible_device_count=visible,
                source="cuda_visible_devices",
            )
    except ImportError:  # pragma: no cover - torch is a core dependency
        pass

    if not allow_cpu:
        raise AllocationUnavailable("No CUDA device is available and CPU was not permitted.")
    return DevicePlan(
        device_type="cpu",
        device_ids=(0,),
        visible_device_count=0,
        source="cpu_fallback",
    )


def raw_visible() -> str:
    """The raw CUDA_VISIBLE_DEVICES value, for manifests."""
    return os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")


def apply_device_plan(plan: DevicePlan) -> None:
    """Set the environment so the process uses exactly the planned devices.

    Called before torch initialises CUDA. When a scheduler assignment
    existed it is preserved verbatim; the local two-device mode sets an
    explicit mask instead of exposing everything.
    """
    if plan.device_type != "cuda":
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") is not None:
        # A scheduler already controls visibility: do not override it.
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in plan.device_ids)


def assert_within_limit(n_devices: int) -> None:
    """Fail closed if more devices than permitted would be used."""
    if n_devices > MAX_GPUS_ALLOWED:
        raise ResourceViolation(
            f"run would use {n_devices} devices; the hard limit is {MAX_GPUS_ALLOWED}."
        )


class ProjectLock:
    """A cooperative lock ensuring one active GPU experiment at a time.

    The lock is a file containing the owning PID and run ID. It is acquired
    atomically with ``O_EXCL``. A stale lock (owning process no longer
    alive) can be reclaimed explicitly via :meth:`reclaim_if_stale`; a live
    lock is never broken automatically, so a running experiment is not
    mistaken for an abandoned one.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._acquired = False

    def acquire(self, run_id: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # The payload is written to a temporary file and then moved into
        # place atomically. Creating the lock with O_EXCL and writing the
        # PID afterwards would leave a window in which the lock exists but
        # is empty -- and an empty lock cannot be attributed, so a live
        # owner would be judged dead.
        payload = f"{os.getpid()}\n{run_id}\n"
        fd, temp_name = tempfile.mkstemp(
            dir=self.path.parent, prefix=f".{self.path.name}.", suffix=".tmp"
        )
        temp_path = Path(temp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            try:
                os.link(temp_path, self.path)
            except FileExistsError:
                temp_path.unlink(missing_ok=True)
                raise
            except (OSError, NotImplementedError):
                # Fall back to an EXCLUSIVE create when hard links are
                # unavailable (some Windows filesystems). os.replace would
                # overwrite an existing lock and reintroduce the two-launch
                # race that the atomic link prevents.
                try:
                    fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                except FileExistsError:
                    temp_path.unlink(missing_ok=True)
                    raise
                except OSError as exc:
                    temp_path.unlink(missing_ok=True)
                    raise ResourceViolation(
                        f"could not publish the lock at {self.path}: {exc}"
                    ) from exc
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(payload)
                temp_path.unlink(missing_ok=True)
        except FileExistsError as exc:
            owner = self.read_owner()
            raise ResourceViolation(
                "Another GPU experiment appears to hold the project lock at "
                f"{self.path} (owner: {owner}). Wait for it to finish, or "
                "confirm the owning process is gone and run "
                "`neura-twin lock --reclaim` to release it."
            ) from exc
        except BaseException:
            temp_path.unlink(missing_ok=True)
            raise
        self._acquired = True

    def read_owner(self) -> str:
        if not self.path.exists():
            return "<none>"
        try:
            pid, run_id = self.path.read_text(encoding="utf-8").splitlines()[:2]
        except Exception:
            return "<unreadable>"
        return f"pid={pid} run_id={run_id}"

    def owner_is_alive(self) -> bool:
        """Whether the owning process is still running.

        An unreadable or empty lock is treated as **alive** (fail closed):
        a lock whose owner cannot be identified must not be reclaimed
        automatically, or a live experiment could be displaced.
        """
        if not self.path.exists():
            return False
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
            pid = int(lines[0].strip())
        except Exception:
            return True  # unidentifiable owner -> fail closed
        if pid == os.getpid():
            return True
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True  # exists, owned by another user
        except OSError:
            # Windows raises OSError (WinError 87) for a non-existent pid
            # under os.kill(pid, 0). Map that to "not alive".
            return False
        return True

    def reclaim_if_stale(self) -> bool:
        """Release the lock only when the owning process is demonstrably gone."""
        if self.path.exists() and self.owner_is_alive():
            return False
        self.path.unlink(missing_ok=True)
        return True

    def release(self) -> None:
        if self._acquired:
            self.path.unlink(missing_ok=True)
            self._acquired = False

    def __enter__(self) -> "ProjectLock":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.release()

"""Seeding, determinism, and environment capture.

Reproducibility here means: given the same inputs, configuration, seed, and
code revision, a run produces the same *recorded* results. Exact bitwise
GPU determinism is not promised; where it cannot be achieved the residual
nondeterminism is recorded rather than hidden.
"""

from __future__ import annotations

import os
import platform as platform_module
import random
import sys
from dataclasses import dataclass, field
from typing import Any

DEFAULT_SEED = 20261022


def seed_everything(seed: int = DEFAULT_SEED, *, deterministic: bool = True) -> dict[str, Any]:
    """Seed every RNG the project uses and configure deterministic kernels.

    Returns a report describing what was configured, for the run manifest.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    report: dict[str, Any] = {"seed": seed, "deterministic_requested": deterministic}

    try:
        import numpy as np

        np.random.seed(seed % (2**32))
        report["numpy"] = True
    except ImportError:  # pragma: no cover - numpy is a core dependency
        report["numpy"] = False

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
            if hasattr(torch.backends, "cudnn"):
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
        report["torch"] = True
        report["torch_version"] = torch.__version__
        report["cuda_available"] = bool(torch.cuda.is_available())
    except ImportError:  # pragma: no cover - torch is a core dependency
        report["torch"] = False

    return report


def describe_determinism_limits() -> list[str]:
    """List the sources of nondeterminism that remain, honestly.

    Recorded in run manifests so a reader can judge how comparable two runs
    are.
    """
    limits = [
        "cuDNN kernel selection is deterministic only with deterministic=True "
        "and a fixed algorithm set; reductions in fused kernels may reorder.",
        "DataLoader worker scheduling affects the order of samples assembled "
        "per batch unless num_workers=0 or a fixed generator is supplied.",
        "Non-deterministic CUDA scatter-add operations used by some "
        "embeddings are not supported under use_deterministic_algorithms.",
    ]
    try:
        import torch

        if torch.cuda.is_available() and not torch.backends.cudnn.deterministic:
            limits.append(
                "cuDNN deterministic mode is currently OFF in this process."
            )
    except Exception:  # pragma: no cover - defensive
        pass
    return limits


def derive_seed(base_seed: int, *labels: str | int) -> int:
    """Derive a deterministic child seed from a base seed and labels.

    Used to give each experiment and each seed slot its own reproducible
    RNG stream without hard-coding seed numbers.
    """
    from neura_twin.utils.integrity import hash_text

    payload = "|".join([str(base_seed), *(str(x) for x in labels)])
    return int(hash_text(payload)[:15], 16) % (2**31 - 1)


@dataclass
class EnvironmentReport:
    """Machine-readable description of the execution environment.

    The field is named ``platform`` for readability, so the stdlib module is
    imported as ``platform_module``; using the bare name here would shadow
    it inside the class body and break the default factories below.
    """

    python_version: str = field(default_factory=lambda: sys.version.split()[0])
    platform: str = field(default_factory=platform_module.platform)
    machine: str = field(default_factory=platform_module.machine)
    processor: str = field(default_factory=platform_module.processor)
    packages: dict[str, str] = field(default_factory=dict)
    torch_version: str | None = None
    cuda_version: str | None = None
    cudnn_version: str | None = None
    gpu_names: list[str] = field(default_factory=list)
    gpu_count: int = 0
    gpu_memory_bytes: list[int] = field(default_factory=list)
    deterministic_limits: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "python_version": self.python_version,
            "platform": self.platform,
            "machine": self.machine,
            "processor": self.processor,
            "packages": dict(sorted(self.packages.items())),
            "torch_version": self.torch_version,
            "cuda_version": self.cuda_version,
            "cudnn_version": self.cudnn_version,
            "gpu_names": list(self.gpu_names),
            "gpu_count": self.gpu_count,
            "gpu_memory_bytes": list(self.gpu_memory_bytes),
            "deterministic_limits": list(self.deterministic_limits),
        }


def capture_environment() -> EnvironmentReport:
    """Capture the current environment for the run manifest."""
    report = EnvironmentReport()
    report.deterministic_limits = describe_determinism_limits()

    for name in (
        "numpy",
        "torch",
        "scipy",
        "sklearn",
        "pandas",
        "transformers",
        "peft",
        "accelerate",
        "bitsandbytes",
        "datasets",
    ):
        try:
            from importlib import metadata

            report.packages[name] = metadata.version(name)
        except Exception:
            continue

    try:
        import torch

        report.torch_version = torch.__version__
        report.cuda_version = torch.version.cuda
        report.cudnn_version = torch.backends.cudnn.version()
        if torch.cuda.is_available():
            report.gpu_count = torch.cuda.device_count()
            for index in range(report.gpu_count):
                props = torch.cuda.get_device_properties(index)
                report.gpu_names.append(props.name)
                report.gpu_memory_bytes.append(int(props.total_memory))
    except Exception:
        pass
    return report

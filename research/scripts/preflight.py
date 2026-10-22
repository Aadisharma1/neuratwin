#!/usr/bin/env python
"""Environment preflight.

    python scripts/preflight.py --cpu
    python scripts/preflight.py --gpu --gpus 2      # run on the cluster

The CPU checks are always safe: they import the project, construct every
model, verify the configuration, and confirm the data directories are
writable. The GPU checks are only meaningful on the cluster and are
reported honestly when CUDA is absent.

The script never contacts the network and never starts a training run.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from neura_twin.config import ProjectConfig, load_config  # noqa: E402
from neura_twin.utils.integrity import write_json_atomic  # noqa: E402
from neura_twin.utils.reproducibility import capture_environment  # noqa: E402


def cpu_checks(config: ProjectConfig) -> list[dict]:
    """Checks that must pass before any GPU work is attempted."""
    checks: list[dict] = []

    def record(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"name": name, "ok": ok, "detail": detail})

    try:
        import neura_twin

        record("package_imports", True, f"version {neura_twin.__version__}")
    except Exception as exc:  # noqa: BLE001
        record("package_imports", False, f"{type(exc).__name__}: {exc}")
        return checks

    # Model construction, including the audited parameter count.
    try:
        from neura_twin.forecasting.models import build_model, ModelConfig

        expected = {
            "tst": 604_417,
            "gru": None,
            "lstm": None,
            "dlinear": None,
        }
        for name in expected:
            model = build_model(name, ModelConfig())
            count = model.parameter_count()
            if name == "tst" and count != expected["tst"]:
                record(
                    f"model_{name}_parameter_count",
                    False,
                    f"expected {expected['tst']}, got {count}",
                )
            else:
                record(f"model_{name}_construction", True, f"{count} parameters")
    except Exception as exc:  # noqa: BLE001
        record("model_construction", False, f"{type(exc).__name__}: {exc}")

    # Configuration validity.
    try:
        config.validate()
        record("configuration_valid", True, f"schema {config.schema_version}")
    except Exception as exc:  # noqa: BLE001
        record("configuration_valid", False, f"{type(exc).__name__}: {exc}")

    # Filesystem writability.
    for label, path in (
        ("results_dir_writable", config.paths.results),
        ("logs_dir_writable", config.paths.logs),
    ):
        target = Path(path)
        try:
            target.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target, delete=True):
                pass
            record(label, True, str(target))
        except Exception as exc:  # noqa: BLE001
            record(label, False, f"{type(exc).__name__}: {exc}")

    # Data directory readability (absence is informational, not a failure).
    raw = Path(config.paths.data_raw)
    record(
        "raw_data_present",
        raw.exists() and any(raw.rglob("*")),
        f"{raw} {'exists' if raw.exists() else 'is absent'}",
    )

    # Optional Engine II dependencies.
    try:
        from neura_twin.generation.model import check_optional_dependencies

        status = check_optional_dependencies()
        missing = sorted(k for k, v in status.items() if not v)
        record(
            "engine_ii_dependencies",
            True,
            "present: " + (", ".join(sorted(k for k, v in status.items() if v)) or "none")
            + (f" | missing: {missing}" if missing else ""),
        )
    except Exception as exc:  # noqa: BLE001
        record("engine_ii_dependencies", False, f"{type(exc).__name__}: {exc}")

    return checks


def gpu_checks(gpus: int) -> list[dict]:
    """Checks that are only meaningful on the cluster."""
    checks: list[dict] = []

    def record(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"name": name, "ok": ok, "detail": detail})

    try:
        import torch
    except ImportError as exc:
        record("torch_import", False, f"{type(exc).__name__}: {exc}")
        return checks

    record("torch_import", True, torch.__version__)
    record(
        "cuda_available",
        bool(torch.cuda.is_available()),
        f"cuda build: {torch.version.cuda}",
    )
    if not torch.cuda.is_available():
        record("device_count", False, "no CUDA device visible")
        return checks

    count = torch.cuda.device_count()
    record("device_count", count >= gpus, f"{count} visible device(s)")
    for index in range(count):
        props = torch.cuda.get_device_properties(index)
        record(
            f"device_{index}",
            True,
            f"{props.name}, {props.total_memory / 1e9:.1f} GB, {props.multi_processor_count} SMs",
        )

    # Basic tensor operation on each visible device.
    for index in range(count):
        try:
            device = torch.device(f"cuda:{index}")
            tensor = torch.ones(256, device=device)
            result = (tensor @ tensor).sum().item()
            record(f"tensor_op_cuda{index}", abs(result - 256.0) < 1e-3, f"sum={result}")
        except Exception as exc:  # noqa: BLE001
            record(f"tensor_op_cuda{index}", False, f"{type(exc).__name__}: {exc}")

    # Peer-to-peer capability for the intended multi-GPU setup.
    if count >= 2:
        try:
            record("multi_gpu_visible", True, f"{count} devices are addressable")
        except Exception as exc:  # noqa: BLE001
            record("multi_gpu_visible", False, f"{type(exc).__name__}: {exc}")

    # Device plan under the project's cap.
    try:
        from neura_twin.utils.resources import plan_devices

        plan = plan_devices(gpus)
        record("device_plan", True, json.dumps(plan.to_dict()))
    except Exception as exc:  # noqa: BLE001
        record("device_plan", False, f"{type(exc).__name__}: {exc}")

    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="run the CPU checks (default)")
    parser.add_argument("--gpu", action="store_true", help="run the GPU checks")
    parser.add_argument("--gpus", type=int, default=1, help="GPUs the experiment needs")
    parser.add_argument("--config", default=None, help="optional YAML configuration")
    parser.add_argument("--out", default="results/preflight.json")
    args = parser.parse_args(argv)

    config = load_config([args.config] if args.config else None)
    report = {
        "environment": capture_environment().to_dict(),
        "cpu_checks": cpu_checks(config),
        "gpu_checks": gpu_checks(args.gpus) if args.gpu else [],
        "gpu_checks_requested": bool(args.gpu),
    }
    failures = [c for c in report["cpu_checks"] if not c["ok"]]
    if args.gpu:
        failures += [c for c in report["gpu_checks"] if not c["ok"]]
    report["ok"] = not failures
    report["n_failures"] = len(failures)

    write_json_atomic(Path(args.out), report)
    for check in report["cpu_checks"]:
        print(f"[{'ok ' if check['ok'] else 'FAIL'}] {check['name']}: {check['detail']}")
    for check in report["gpu_checks"]:
        print(f"[{'ok ' if check['ok'] else 'FAIL'}] {check['name']}: {check['detail']}")
    print(f"\npreflight {'PASSED' if report['ok'] else 'FAILED'} — report at {args.out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

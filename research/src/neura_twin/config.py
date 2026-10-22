"""Configuration objects for the research pipeline.

The dataclasses in this module are the canonical, dependency-free definition
of every run parameter. YAML files under ``configs/`` may overlay them; when
PyYAML is unavailable the dataclass defaults still provide a complete,
valid configuration so the project never hard-depends on a config parser.

Validation is strict and happens at construction time: an invalid
configuration raises immediately rather than failing silently mid-run.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

# Feature order is part of the data contract and must never be reordered
# without bumping ``schema_version``.
DEFAULT_FEATURE_COLUMNS: tuple[str, ...] = (
    "hydration",
    "screen_time",
    "focus",
    "mood",
    "sleep",
    "relaxation",
    "physical_activity",
)
DEFAULT_BINARY_COLUMNS: tuple[str, ...] = ("physical_activity",)

# The project hard-caps GPU usage. See docs/GPU_RUNBOOK.md.
MAX_GPUS_ALLOWED = 2


class ConfigurationError(ValueError):
    """Raised when a configuration is internally inconsistent or unsafe."""


@dataclass(frozen=True)
class PathConfig:
    """Filesystem locations, all relative to the project root."""

    data_raw: str = "data/raw"
    data_processed: str = "data/processed"
    data_manifests: str = "data/manifests"
    results: str = "results"
    checkpoints: str = "checkpoints"
    logs: str = "logs"


@dataclass(frozen=True)
class DataConfig:
    """Data contract: features, scales, windowing, and partitioning."""

    feature_columns: tuple[str, ...] = DEFAULT_FEATURE_COLUMNS
    binary_columns: tuple[str, ...] = DEFAULT_BINARY_COLUMNS
    numeric_min: float = 1.0
    numeric_max: float = 10.0
    window_days: int = 14
    horizon_days: int = 14
    min_history_days: int = 7
    split_fractions: Mapping[str, float] = field(
        default_factory=lambda: {"train": 0.70, "validation": 0.10, "test": 0.20}
    )
    # Whether the target is a genuinely future outcome. ``False`` is only
    # permitted for the synthetic oracle, where the reconstruction nature of
    # the task is explicit and labelled.
    outcome_is_future: bool = True

    def validate(self) -> None:
        if tuple(self.feature_columns) != DEFAULT_FEATURE_COLUMNS:
            raise ConfigurationError(
                "feature_columns must match the frozen data contract "
                f"{DEFAULT_FEATURE_COLUMNS}; got {self.feature_columns}"
            )
        if not set(self.binary_columns).issubset(set(self.feature_columns)):
            raise ConfigurationError("binary_columns must be a subset of feature_columns")
        if self.window_days < 1:
            raise ConfigurationError("window_days must be >= 1")
        if self.horizon_days < 0:
            raise ConfigurationError("horizon_days must be >= 0")
        if self.outcome_is_future and self.horizon_days < 1:
            raise ConfigurationError(
                "A primary analysis requires horizon_days >= 1; a horizon of 0 "
                "reconstructs the input window and is only valid for the "
                "labelled synthetic oracle (set outcome_is_future=False)."
            )
        if self.min_history_days < 1 or self.min_history_days > self.window_days:
            raise ConfigurationError(
                "min_history_days must be in [1, window_days]; "
                f"got {self.min_history_days} with window_days={self.window_days}"
            )
        if self.numeric_min >= self.numeric_max:
            raise ConfigurationError("numeric_min must be < numeric_max")
        total = sum(self.split_fractions.values())
        if abs(total - 1.0) > 1e-6:
            raise ConfigurationError(
                f"split_fractions must sum to 1.0; got {total:.6f} from {self.split_fractions}"
            )
        for name in ("train", "validation", "test"):
            if self.split_fractions.get(name, 0.0) <= 0.0:
                raise ConfigurationError(f"split_fractions['{name}'] must be > 0")


@dataclass(frozen=True)
class RuntimeConfig:
    """Execution environment and safety limits."""

    device: str = "auto"
    seed: int = 20261022
    deterministic: bool = True
    max_gpus: int = MAX_GPUS_ALLOWED
    max_runtime_seconds: int = 43_200
    stall_timeout_seconds: int = 1_800

    def validate(self) -> None:
        if self.device not in ("auto", "cuda", "cpu"):
            raise ConfigurationError(f"device must be auto|cuda|cpu; got {self.device!r}")
        if not 1 <= self.max_gpus <= MAX_GPUS_ALLOWED:
            raise ConfigurationError(
                f"max_gpus must be in [1, {MAX_GPUS_ALLOWED}]; got {self.max_gpus}. "
                "The project is prohibited from using more than two GPUs."
            )
        if self.max_runtime_seconds <= 0:
            raise ConfigurationError("max_runtime_seconds must be > 0")
        if self.stall_timeout_seconds <= 0:
            raise ConfigurationError("stall_timeout_seconds must be > 0")


@dataclass(frozen=True)
class LoggingConfig:
    """Logging policy. Raw content logging is off by default."""

    level: str = "INFO"
    log_raw_content: bool = False
    json_logs: bool = True

    def validate(self) -> None:
        if self.level.upper() not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
            raise ConfigurationError(f"invalid log level {self.level!r}")


@dataclass(frozen=True)
class AblationConfig:
    """Retrained-ablation settings.

    ``drop_features`` names the channels removed from the model input for a
    retrained ablation. It is a list of channel *names* in the configuration
    (readable) and is translated to indices by the model builder.
    """

    drop_features: tuple[str, ...] = ()

    def validate(self) -> None:
        unknown = [f for f in self.drop_features if f not in DEFAULT_FEATURE_COLUMNS]
        if unknown:
            raise ConfigurationError(
                f"unknown feature(s) in ablations.drop_features: {unknown}"
            )

    def drop_indices(self) -> tuple[int, ...]:
        """The channel indices to drop."""
        return tuple(
            DEFAULT_FEATURE_COLUMNS.index(name) for name in self.drop_features
        )


@dataclass(frozen=True)
class SweepConfig:
    """Pre-registered exploratory sweeps (never used for model selection)."""

    history_days: tuple[int, ...] = (7, 10, 14)

    def validate(self) -> None:
        if any(d < 1 for d in self.history_days):
            raise ConfigurationError("sweep.history_days entries must be >= 1")


@dataclass(frozen=True)
class ProjectConfig:
    """Root configuration object."""

    schema_version: str = "1.0.0"
    paths: PathConfig = field(default_factory=PathConfig)
    data: DataConfig = field(default_factory=DataConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    ablations: AblationConfig = field(default_factory=AblationConfig)
    sweep: SweepConfig = field(default_factory=SweepConfig)
    project_root: Path = field(default_factory=Path.cwd)

    def validate(self) -> None:
        self.data.validate()
        self.runtime.validate()
        self.logging.validate()
        self.ablations.validate()
        self.sweep.validate()

    # ------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable snapshot, recorded in every run manifest."""
        return _asdict(self)

    def fingerprint(self) -> str:
        """Stable hash of the configuration; a run's config is identified by it."""
        from neura_twin.utils.integrity import hash_json

        payload = self.to_dict()
        payload.pop("project_root", None)
        return hash_json(payload)

    def with_overrides(self, overrides: Mapping[str, Any]) -> "ProjectConfig":
        """Return a copy with nested overrides applied.

        Keys are dotted paths into the dataclass tree, e.g.
        ``{"data.window_days": 21, "runtime.seed": 7}``.

        The dataclasses are frozen, so the tree is rebuilt with
        ``dataclasses.replace`` rather than mutated in place.
        """
        import copy
        import dataclasses

        clone = copy.deepcopy(self)
        for dotted, value in overrides.items():
            _apply_dotted(clone, dotted.split("."), value)
        clone.validate()
        return clone


def _rebuild(obj: Any, path: Sequence[str], value: Any) -> Any:
    """Return a new frozen dataclass with one field replaced."""
    import dataclasses

    name = path[0]
    if not hasattr(obj, name):
        raise ConfigurationError(f"unknown configuration key: {name}")
    current = getattr(obj, name)
    if len(path) == 1:
        return dataclasses.replace(obj, **{name: _coerce(current, value)})
    return dataclasses.replace(obj, **{name: _rebuild(current, path[1:], value)})


def _asdict(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj):
        return {k: _asdict(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, Mapping):
        return {k: _asdict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_asdict(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _apply_dotted(obj: Any, path: Sequence[str], value: Any) -> None:
    """Apply an override in place, rebuilding frozen dataclasses as needed."""
    if len(path) == 1:
        name = path[0]
        if not hasattr(obj, name):
            raise ConfigurationError(f"unknown configuration key: {'.'.join(path)}")
        current = getattr(obj, name)
        new_value = _coerce(current, value)
        try:
            setattr(obj, name, new_value)
        except dataclasses.FrozenInstanceError:
            # Frozen dataclasses cannot be mutated; rebuild instead.
            # (No local `import dataclasses` here: it would shadow the
            # module-level import for the whole function and break the
            # `except` clause itself.)
            replacement = dataclasses.replace(obj, **{name: new_value})
            _replace_in_parent(obj, replacement)
        return
    head, rest = path[0], path[1:]
    if not hasattr(obj, head):
        raise ConfigurationError(f"unknown configuration key: {head}")
    child = getattr(obj, head)
    _apply_dotted(child, rest, value)


def _replace_in_parent(old: Any, new: Any) -> None:
    """Copy a rebuilt frozen dataclass's fields onto its (mutable) parent."""
    for field in dataclasses.fields(old):
        object.__setattr__(old, field.name, getattr(new, field.name))


def _coerce(current: Any, value: Any) -> Any:
    """Coerce an override to the type of the field it replaces."""
    if isinstance(current, tuple):
        return _to_tuple(value)
    if isinstance(current, dict) and isinstance(value, Mapping):
        return dict(value)
    if isinstance(current, bool):
        if not isinstance(value, bool):
            raise ConfigurationError(f"expected a boolean, got {value!r}")
        return value
    if isinstance(current, int) and not isinstance(current, bool):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigurationError(f"expected an integer, got {value!r}")
        return value
    if isinstance(current, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigurationError(f"expected a float, got {value!r}")
        return float(value)
    if isinstance(current, str):
        if not isinstance(value, str):
            raise ConfigurationError(f"expected a string, got {value!r}")
        return value
    return value


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML mapping, or raise a clear, actionable error."""
    try:
        import yaml  # noqa: PLC0415 - optional dependency, imported on demand
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ConfigurationError(
            "PyYAML is required to read YAML configuration files. Install it with "
            "`pip install PyYAML`, or use the dataclass defaults in "
            "neura_twin.config, which are complete and valid."
        ) from exc
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        raise ConfigurationError(f"{path} must contain a mapping at the top level")
    return loaded


def _flatten(raw: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in raw.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, Mapping) and key not in ("split_fractions",):
            flat.update(_flatten(value, prefix=f"{dotted}."))
        else:
            flat[dotted] = value
    return flat


def _to_tuple(value: Any) -> Any:
    """YAML lists become tuples for tuple-typed fields."""
    return tuple(value) if isinstance(value, list) else value


def load_config(
    paths: Sequence[Path | str] | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> ProjectConfig:
    """Build a validated :class:`ProjectConfig`.

    Later YAML files override earlier ones. ``overrides`` (dotted keys) are
    applied last and win over everything.
    """
    config = ProjectConfig()
    for candidate in paths or ():
        path = Path(candidate)
        if not path.exists():
            raise ConfigurationError(f"configuration file not found: {path}")
        flat = _flatten(_read_yaml(path))
        config = config.with_overrides(flat)
    if overrides:
        config = config.with_overrides(overrides)
    config.validate()
    return config


def config_to_json(config: ProjectConfig) -> str:
    """Deterministic JSON rendering of a configuration snapshot."""
    return json.dumps(config.to_dict(), indent=2, sort_keys=True, default=str)

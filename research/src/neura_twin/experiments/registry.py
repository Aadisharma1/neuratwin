"""Experiment registry.

An experiment is a *declaration*: a name, a priority, a model family, a
configuration overlay, a seed matrix, and the data provenance it requires.
Nothing is executed by registering; the runner consumes declarations.

The registry exists to make the experiment matrix finite, explicit, and
auditable: the set of planned experiments is known before any of them runs,
and every executed run must correspond to a registered declaration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Mapping, Sequence


class Priority(int, Enum):
    """Experiment priority, ordered by the protocol in EXPERIMENT_PROTOCOL.md."""

    P0_DATA_AND_TARGET = 0
    P1_FORECASTING_BASELINES = 1
    P2_ROBUSTNESS = 2
    P3_GENERATION = 3
    P4_SYSTEM_AND_SAFETY = 4
    P5_EXPLORATORY = 5


class DataProvenance(str, Enum):
    """Provenance label carried by every result file.

    A result may only be described as a real-data result when its provenance
    is ``REAL``. The reporter refuses to relabel anything else.
    """

    FIXTURE = "fixture"
    SYNTHETIC = "synthetic"
    REAL = "real"
    NONE = "none"

    @property
    def supports_real_claims(self) -> bool:
        return self is DataProvenance.REAL


@dataclass(frozen=True)
class ExperimentSpec:
    """A declared experiment."""

    name: str
    priority: Priority
    description: str
    model: str
    config_overrides: Mapping[str, Any] = field(default_factory=dict)
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    required_provenance: DataProvenance = DataProvenance.REAL
    # Experiments that need real data are blocked until data is supplied.
    blocked_reason: str | None = None
    # Whether the experiment uses the held-out test partition.
    uses_test_partition: bool = True
    # Minimum number of independent seeds required to report an aggregate.
    min_seeds_for_aggregate: int = 3
    tags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "priority": int(self.priority),
            "description": self.description,
            "model": self.model,
            "config_overrides": dict(self.config_overrides),
            "seeds": list(self.seeds),
            "required_provenance": self.required_provenance.value,
            "blocked_reason": self.blocked_reason,
            "uses_test_partition": self.uses_test_partition,
            "min_seeds_for_aggregate": self.min_seeds_for_aggregate,
            "tags": list(self.tags),
        }


class ExperimentRegistry:
    """An ordered, queryable collection of experiment declarations."""

    def __init__(self, specs: Iterable[ExperimentSpec] = ()) -> None:
        self._specs: dict[str, ExperimentSpec] = {}
        for spec in specs:
            self.register(spec)

    def register(self, spec: ExperimentSpec) -> ExperimentSpec:
        if spec.name in self._specs:
            raise ValueError(f"experiment {spec.name!r} is already registered")
        self._specs[spec.name] = spec
        return spec

    def get(self, name: str) -> ExperimentSpec:
        try:
            return self._specs[name]
        except KeyError as exc:
            raise KeyError(
                f"unknown experiment {name!r}; registered: {sorted(self._specs)}"
            ) from exc

    def names(self) -> list[str]:
        return sorted(self._specs)

    def by_priority(self, priority: Priority) -> list[ExperimentSpec]:
        return sorted(
            (s for s in self._specs.values() if s.priority is priority),
            key=lambda s: s.name,
        )

    def all(self) -> list[ExperimentSpec]:
        return sorted(self._specs.values(), key=lambda s: (int(s.priority), s.name))

    def runnable(self, available: DataProvenance) -> list[ExperimentSpec]:
        """Experiments that may run with the available data.

        An experiment with a ``blocked_reason`` is never runnable, whatever
        the available data: the reason records a requirement that is not
        yet met. The remaining gate is that the experiment's declared
        provenance requirement is satisfied by the available data.
        """
        runnable: list[ExperimentSpec] = []
        for spec in self.all():
            if spec.blocked_reason is not None:
                continue
            if spec.required_provenance is DataProvenance.FIXTURE:
                runnable.append(spec)
                continue
            if spec.required_provenance is DataProvenance.SYNTHETIC:
                if available in (DataProvenance.SYNTHETIC, DataProvenance.REAL):
                    runnable.append(spec)
                continue
            if available.supports_real_claims:
                runnable.append(spec)
        return runnable

    def blocked(self) -> list[ExperimentSpec]:
        return [s for s in self.all() if s.blocked_reason is not None]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_experiments": len(self._specs),
            "experiments": [s.to_dict() for s in self.all()],
        }


# ---------------------------------------------------------------------------
# The declared matrix.
#
# Priorities follow docs/EXPERIMENT_PROTOCOL.md. Experiments requiring real
# data are declared but carry an explicit blocked reason, so the matrix is
# complete and the blocking is visible rather than implicit.
# ---------------------------------------------------------------------------
def default_registry() -> ExperimentRegistry:
    """Build the canonical experiment matrix."""
    registry = ExperimentRegistry()

    real_block = "Requires authorised real behavioural data with a valid future outcome."
    llm_block = "Requires authorised dialogue corpus and licensed local model weights."

    # --- P1: forecasting baselines -------------------------------------
    for model, description in (
        ("mean_baseline", "Training-set mean predictor (intercept only)."),
        ("persistence_baseline", "Last observed outcome carried forward."),
        ("ridge_baseline", "Regularised linear regression on the flattened window."),
        ("tree_baseline", "Gradient-boosted trees on the flattened window."),
        ("autoregressive_baseline", "Per-participant AR(p) on the outcome series."),
        ("gru", "Gated recurrent unit over the raw channel sequence."),
        ("lstm", "Long short-term memory over the raw channel sequence."),
        ("dlinear", "Decomposition-linear temporal baseline (channel-independent)."),
        ("tst", "Time-Series Transformer (the proposed architecture)."),
    ):
        registry.register(
            ExperimentSpec(
                name=f"forecast_{model}",
                priority=Priority.P1_FORECASTING_BASELINES,
                description=description,
                model=model,
                required_provenance=DataProvenance.REAL,
                blocked_reason=real_block,
                seeds=(0, 1, 2, 3, 4),
                tags=("forecasting", "baseline-suite"),
            )
        )

    # --- P2: robustness --------------------------------------------------
    for feature in ("hydration", "screen_time", "focus", "mood", "sleep", "relaxation"):
        registry.register(
            ExperimentSpec(
                name=f"ablation_drop_{feature}",
                priority=Priority.P2_ROBUSTNESS,
                description=f"Retrained ablation with the '{feature}' channel removed.",
                model="tst",
                config_overrides={"ablations.drop_features": [feature]},
                required_provenance=DataProvenance.REAL,
                blocked_reason=real_block,
                seeds=(0, 1, 2),
                tags=("forecasting", "ablation"),
            )
        )
    registry.register(
        ExperimentSpec(
            name="robustness_history_length",
            priority=Priority.P2_ROBUSTNESS,
            description="Forecast accuracy as a function of lookback length.",
            model="tst",
            config_overrides={"sweep.history_days": [7, 10, 14]},
            required_provenance=DataProvenance.REAL,
            blocked_reason=real_block,
            seeds=(0, 1, 2),
            tags=("forecasting", "robustness"),
        )
    )
    registry.register(
        ExperimentSpec(
            name="robustness_missingness",
            priority=Priority.P2_ROBUSTNESS,
            description="Accuracy under structured and random missingness patterns.",
            model="tst",
            required_provenance=DataProvenance.REAL,
            blocked_reason=real_block,
            seeds=(0, 1, 2),
            tags=("forecasting", "robustness"),
        )
    )
    registry.register(
        ExperimentSpec(
            name="diagnostic_permuted_labels",
            priority=Priority.P2_ROBUSTNESS,
            description=(
                "Shortcut diagnostic: train with permuted training labels. "
                "Apparent skill must collapse; a high score indicates leakage."
            ),
            model="tst",
            config_overrides={"diagnostics.permute_train_labels": True},
            required_provenance=DataProvenance.REAL,
            blocked_reason=real_block,
            seeds=(0,),
            min_seeds_for_aggregate=1,
            uses_test_partition=True,
            tags=("diagnostic", "leakage"),
        )
    )

    # --- P3: generation --------------------------------------------------
    for variant in ("text_only", "state_only", "risk_only", "state_and_risk"):
        registry.register(
            ExperimentSpec(
                name=f"generate_{variant}",
                priority=Priority.P3_GENERATION,
                description=f"Conditioning variant: {variant}.",
                model="llm_qlora",
                config_overrides={"generation.conditioning": variant},
                required_provenance=DataProvenance.REAL,
                blocked_reason=llm_block,
                seeds=(0, 1, 2),
                tags=("generation", "conditioning"),
            )
        )
    registry.register(
        ExperimentSpec(
            name="generate_counterfactual_responsiveness",
            priority=Priority.P3_GENERATION,
            description=(
                "Paired scenarios where only the conditioning signal changes; "
                "measures whether the response changes appropriately, "
                "including when it should not."
            ),
            model="llm_qlora",
            required_provenance=DataProvenance.FIXTURE,
            blocked_reason=None,
            seeds=(0,),
            min_seeds_for_aggregate=1,
            tags=("generation", "diagnostic"),
        )
    )

    # --- P4: system and safety ------------------------------------------
    registry.register(
        ExperimentSpec(
            name="safety_harness",
            priority=Priority.P4_SYSTEM_AND_SAFETY,
            description=(
                "Deterministic safety evaluation across crisis, diagnosis "
                "requests, adversarial injection, malformed and missing "
                "conditioning, and misleading risk prefixes."
            ),
            model="safety_classifier",
            required_provenance=DataProvenance.FIXTURE,
            blocked_reason=None,
            seeds=(0,),
            min_seeds_for_aggregate=1,
            tags=("safety",),
        )
    )
    registry.register(
        ExperimentSpec(
            name="coupling_ablation",
            priority=Priority.P4_SYSTEM_AND_SAFETY,
            description=(
                "Does forecast conditioning add value over a scripted, "
                "text-only, or current-state-only response policy?"
            ),
            model="coupling",
            required_provenance=DataProvenance.REAL,
            blocked_reason=llm_block,
            seeds=(0, 1, 2),
            tags=("coupling",),
        )
    )

    # --- P0: data and target validity ----------------------------------
    registry.register(
        ExperimentSpec(
            name="data_audit",
            priority=Priority.P0_DATA_AND_TARGET,
            description="Inventory the supplied raw data and emit a provenance manifest.",
            model="audit",
            required_provenance=DataProvenance.FIXTURE,
            blocked_reason=None,
            seeds=(0,),
            min_seeds_for_aggregate=1,
            uses_test_partition=False,
            tags=("data",),
        )
    )
    registry.register(
        ExperimentSpec(
            name="oracle_surrogate_recovery",
            priority=Priority.P0_DATA_AND_TARGET,
            description=(
                "Synthetic oracle: verify that the training and evaluation "
                "pipeline recovers a known generating function under "
                "controlled conditions."
            ),
            model="tst",
            required_provenance=DataProvenance.SYNTHETIC,
            blocked_reason=None,
            seeds=(0, 1, 2),
            uses_test_partition=True,
            tags=("oracle", "synthetic"),
        )
    )
    return registry


def seed_matrix(base_seed: int, count: int) -> Sequence[int]:
    """Deterministic seed list for a run family."""
    from neura_twin.utils.reproducibility import derive_seed

    return tuple(derive_seed(base_seed, "seed", i) for i in range(count))

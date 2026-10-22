"""Loss functions, and the honest naming of what each one means.

The audit found that the original work used a binary cross-entropy objective
over continuous soft labels produced by a sigmoid. That objective is retained
here — but under a name that states what it is: **soft-label score
reproduction**, not calibrated probability estimation. A regression loss is
the default for a continuous outcome.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

LOSS_NAMES = (
    "mse",
    "huber",
    "mae",
    "binary_event_bce",
    "soft_score_reproduction_bce",
)


class LossError(ValueError):
    """Raised for an unknown or incompatible loss."""


@dataclass(frozen=True)
class LossSpec:
    """A named loss plus a description of what it estimates."""

    name: str
    semantics: str
    requires_binary_targets: bool = False


LOSS_SPECS: dict[str, LossSpec] = {
    "mse": LossSpec(
        name="mse",
        semantics="Continuous regression on a future outcome (mean squared error).",
    ),
    "huber": LossSpec(
        name="huber",
        semantics="Continuous regression, robust to heavy-tailed residuals.",
    ),
    "mae": LossSpec(
        name="mae",
        semantics="Continuous regression on a future outcome (mean absolute error).",
    ),
    "binary_event_bce": LossSpec(
        name="binary_event_bce",
        semantics=(
            "Binary cross-entropy over a DEFINED EVENT (e.g. a threshold "
            "crossing of a screening score). The output is a probability-like "
            "value and a probability interpretation requires prevalence, "
            "calibration, and discrimination analysis before it may be made."
        ),
        requires_binary_targets=True,
    ),
    "soft_score_reproduction_bce": LossSpec(
        name="soft_score_reproduction_bce",
        semantics=(
            "Reproduction of a CONSTRUCTED CONTINUOUS SCORE in [0, 1]. The "
            "output is NOT a calibrated probability of a clinical event and "
            "must never be described as one. Use only when reproducing the "
            "original soft-label experiment."
        ),
    ),
}


def compute_loss(
    name: str,
    predictions: Any,
    targets: Any,
    *,
    huber_delta: float = 1.0,
    eps: float = 1e-7,
) -> Any:
    """Compute a named loss between predictions and targets.

    ``predictions`` and ``targets`` are 1-D tensors of equal length.
    """
    torch = _torch()
    key = name.strip().lower()
    if key not in LOSS_SPECS:
        raise LossError(f"unknown loss {name!r}; available: {sorted(LOSS_SPECS)}")
    if predictions.shape != targets.shape:
        raise LossError(
            f"shape mismatch: predictions {tuple(predictions.shape)} vs targets "
            f"{tuple(targets.shape)}"
        )
    if key == "mse":
        return torch.mean((predictions - targets) ** 2)
    if key == "mae":
        return torch.mean(torch.abs(predictions - targets))
    if key == "huber":
        return torch.nn.functional.huber_loss(
            predictions, targets, delta=huber_delta
        )
    # Binary-event BCE.
    if key == "binary_event_bce":
        # log-sigmoid form: numerically stable and, unlike clamping a
        # sigmoid-ed value, has a live gradient everywhere.
        return torch.mean(
            torch.nn.functional.binary_cross_entropy_with_logits(
                predictions, targets
            )
        )
    # Soft-score reproduction: the same stable form, but the target is a
    # constructed continuous score, not an event.
    if key == "soft_score_reproduction_bce":
        return torch.mean(
            torch.nn.functional.binary_cross_entropy_with_logits(
                predictions, targets
            )
        )
    raise LossError(f"unhandled loss {name!r}")


def loss_for_target(
    target_kind: str,
    *,
    prefer_soft_label: bool = False,
) -> str:
    """Choose the loss implied by the outcome definition.

    ``target_kind`` is one of ``"continuous"`` or ``"binary"``. A binary
    outcome uses ``binary_event_bce``; a continuous outcome uses a
    regression loss, unless the rejected soft-score experiment is being
    reproduced explicitly, in which case
    ``soft_score_reproduction_bce`` is used and the run must be reported
    as score reproduction rather than probability estimation.
    """
    kind = target_kind.strip().lower()
    if kind == "continuous":
        return (
            "soft_score_reproduction_bce" if prefer_soft_label else "huber"
        )
    if kind == "binary":
        return "binary_event_bce"
    raise LossError(f"unknown target kind {target_kind!r}")


def describe_loss(name: str) -> str:
    """The semantics statement for a loss, for run manifests."""
    key = name.strip().lower()
    if key not in LOSS_SPECS:
        raise LossError(f"unknown loss {name!r}")
    return LOSS_SPECS[key].semantics


def _torch():
    import torch  # noqa: PLC0415 - optional at import time by design

    return torch

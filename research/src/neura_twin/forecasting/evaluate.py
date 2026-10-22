"""Evaluation metrics and diagnostics.

The metric set is chosen for the *validated* task rather than inherited from
the original manuscript. For a continuous future outcome: MAE, RMSE, R²,
and Spearman rank correlation, plus a calibration diagnostic (regressing the
truth on the prediction) and an error-distribution summary.

For a probability-like output, discrimination and calibration curves are
reported separately and are explicitly labelled as such — a sigmoid over a
regression score is not a calibrated event probability.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass
class EvaluationResult:
    """Metrics plus the diagnostics needed to interpret them.

    ``n_samples`` counts WINDOWS. Because one physical outcome measurement
    can serve many cutoffs, the number of distinct outcome measurements is
    reported separately, and the reuse factor is exposed. A report that
    quotes only the window count overstates the information content of the
    evaluation set by that factor — the same arithmetic error the audit
    recorded against the original manuscript.
    """

    metrics: dict[str, float]
    per_participant: dict[str, dict[str, float]]
    n_samples: int
    n_participants: int
    diagnostics: dict[str, Any]
    n_outcome_events: int = 0
    window_reuse_factor: float = float("nan")

    def to_dict(self) -> dict[str, Any]:
        return {
            "metrics": dict(sorted(self.metrics.items())),
            "per_participant": self.per_participant,
            "n_samples": self.n_samples,
            "n_participants": self.n_participants,
            "n_outcome_events": self.n_outcome_events,
            "window_reuse_factor": self.window_reuse_factor,
            "diagnostics": self.diagnostics,
        }


def _clean(values: Sequence[float]) -> list[float]:
    out: list[float] = []
    for value in values:
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            raise ValueError("predictions or targets contain NaN/Inf")
        out.append(number)
    return out


def mean_absolute_error(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    return sum(abs(t - p) for t, p in zip(y_true, y_pred)) / len(y_true)


def root_mean_squared_error(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    return math.sqrt(sum((t - p) ** 2 for t, p in zip(y_true, y_pred)) / len(y_true))


def r_squared(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    mean_true = sum(y_true) / len(y_true)
    ss_res = sum((t - p) ** 2 for t, p in zip(y_true, y_pred))
    ss_tot = sum((t - mean_true) ** 2 for t in y_true)
    if ss_tot == 0:
        # Constant truth: R² is undefined. Report 0.0 and record the fact.
        return 0.0
    return 1.0 - ss_res / ss_tot


def _rank(values: Sequence[float]) -> list[float]:
    """Average ranks, handling ties."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        average = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = average
        i = j + 1
    return ranks


def spearman_correlation(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    if len(y_true) < 3:
        return 0.0
    rank_true = _rank(y_true)
    rank_pred = _rank(y_pred)
    mean_true = sum(rank_true) / len(rank_true)
    mean_pred = sum(rank_pred) / len(rank_pred)
    num = sum((a - mean_true) * (b - mean_pred) for a, b in zip(rank_true, rank_pred))
    den_t = math.sqrt(sum((a - mean_true) ** 2 for a in rank_true))
    den_p = math.sqrt(sum((b - mean_pred) ** 2 for b in rank_pred))
    if den_t == 0 or den_p == 0:
        return 0.0
    return num / (den_t * den_p)


def calibration_diagnostics(
    y_true: Sequence[float], y_pred: Sequence[float]
) -> dict[str, float]:
    """Regress truth on prediction: slope 1 and intercept 0 indicate calibration.

    This is a *regression* calibration diagnostic and is meaningful for a
    continuous outcome. It is not a probability calibration curve, and it must
    not be described as one.
    """
    n = len(y_true)
    if n < 3:
        return {"calibration_slope": float("nan"), "calibration_intercept": float("nan")}
    mean_pred = sum(y_pred) / n
    mean_true = sum(y_true) / n
    num = sum((p - mean_pred) * (t - mean_true) for p, t in zip(y_pred, y_true))
    den = sum((p - mean_pred) ** 2 for p in y_pred)
    slope = num / den if den > 1e-12 else float("nan")
    intercept = mean_true - slope * mean_pred if den > 1e-12 else float("nan")
    return {
        "calibration_slope": slope,
        "calibration_intercept": intercept,
    }


def error_distribution(y_true: Sequence[float], y_pred: Sequence[float]) -> dict[str, float]:
    """Quantiles and spread of the signed error."""
    errors = sorted(t - p for t, p in zip(y_true, y_pred))
    n = len(errors)
    if n == 0:
        return {}

    def quantile(q: float) -> float:
        if n == 1:
            return errors[0]
        position = q * (n - 1)
        low = int(math.floor(position))
        high = int(math.ceil(position))
        if low == high:
            return errors[low]
        weight = position - low
        return errors[low] * (1 - weight) + errors[high] * weight

    mean_error = sum(errors) / n
    return {
        "error_mean": mean_error,
        "error_p05": quantile(0.05),
        "error_p25": quantile(0.25),
        "error_median": quantile(0.5),
        "error_p75": quantile(0.75),
        "error_p95": quantile(0.95),
        "error_iqr": quantile(0.75) - quantile(0.25),
    }


def evaluate_predictions(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    participants: Sequence[str] | None = None,
    *,
    extra: Mapping[str, Any] | None = None,
    outcome_events: Sequence[tuple[str, Any]] | None = None,
) -> EvaluationResult:
    """Compute the full metric suite for a set of predictions."""
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"length mismatch: {len(y_true)} targets vs {len(y_pred)} predictions"
        )
    if not y_true:
        raise ValueError("cannot evaluate an empty prediction set")
    truth = _clean(y_true)
    preds = _clean(y_pred)

    metrics = {
        "mae": mean_absolute_error(truth, preds),
        "rmse": root_mean_squared_error(truth, preds),
        "r2": r_squared(truth, preds),
        "spearman": spearman_correlation(truth, preds),
    }

    per_participant: dict[str, dict[str, float]] = {}
    if participants is not None:
        if len(participants) != len(truth):
            raise ValueError("participants length does not match predictions")
        buckets: dict[str, list[tuple[float, float]]] = {}
        for participant, t, p in zip(participants, truth, preds):
            buckets.setdefault(participant, []).append((t, p))
        for participant, rows in buckets.items():
            t_vals = [t for t, _ in rows]
            p_vals = [p for _, p in rows]
            per_participant[participant] = {
                "n": float(len(rows)),
                "mae": mean_absolute_error(t_vals, p_vals),
                "rmse": root_mean_squared_error(t_vals, p_vals),
            }

    diagnostics: dict[str, Any] = {
        "error_distribution": error_distribution(truth, preds),
        "calibration": calibration_diagnostics(truth, preds),
    }
    if extra:
        diagnostics.update(dict(extra))

    # The number of DISTINCT outcome measurements behind the window count.
    # One physical measurement can serve many cutoffs, so a report that
    # quotes only the window count overstates the information content.
    n_events = len(set(outcome_events)) if outcome_events is not None else 0
    reuse = (len(truth) / n_events) if n_events else float("nan")

    return EvaluationResult(
        metrics=metrics,
        per_participant=per_participant,
        n_samples=len(truth),
        n_participants=len(per_participant) if per_participant else 0,
        diagnostics=diagnostics,
        n_outcome_events=n_events,
        window_reuse_factor=reuse,
    )


def prediction_table(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    participants: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Row-per-prediction table, saved alongside every evaluation."""
    rows: list[dict[str, Any]] = []
    for index, (t, p) in enumerate(zip(y_true, y_pred)):
        row: dict[str, Any] = {"index": index, "target": float(t), "prediction": float(p)}
        if participants is not None:
            row["participant_id"] = participants[index]
        rows.append(row)
    return rows

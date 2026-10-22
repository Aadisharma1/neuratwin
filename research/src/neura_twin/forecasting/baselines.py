"""Forecasting baselines.

The audit's central methodological criticism was that the proposed model was
never compared against a *fairly tuned simpler alternative*. This module
implements that comparison set:

* ``mean``      — the training-set mean (the floor every model must beat);
* ``persistence``— the participant's last observed outcome (the natural
  strong baseline for a slowly varying construct);
* ``ridge``     — regularised linear regression on the flattened window
  (closed form, no dependency);
* ``tree``      — gradient-boosted trees (scikit-learn, optional);
* ``autoregressive`` — a per-participant AR(p) model of the *outcome series*.

A note on ARIMA: the original manuscript fitted ARIMA "per window" to a
single scalar, which is not a well-posed forecasting problem. This module
instead implements an autoregression over the participant's outcome *series*
with a documented horizon, and it is only enabled when the outcome is
genuinely a time series. No differencing or integration is performed, so it
is named ``autoregressive`` rather than ``arima``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence


class BaselineError(ValueError):
    """Raised when a baseline cannot be fitted or applied."""


@dataclass
class FitContext:
    """Context passed to baselines that need more than (X, y).

    ``last_outcome_by_row`` and ``outcome_series_by_row`` are the
    per-evaluation-window views: for row *i* they describe the information
    available for that window's participant **strictly before its cutoff**.
    Using them is what makes the persistence and autoregressive baselines
    meaningful under a participant-disjoint split — a participant-level
    dictionary built from the training partition can never contain a test
    participant, and would silently reduce both baselines to the mean.
    """

    participants: Sequence[str] = field(default_factory=list)
    # participant -> most recent observed outcome (training-partition view)
    last_outcome: Mapping[str, float] = field(default_factory=dict)
    # participant -> chronological outcome series (training-partition view)
    outcome_series: Mapping[str, Sequence[float]] = field(default_factory=dict)
    # Per-row last observed outcome, indexed by row. None = unavailable.
    last_outcome_by_row: Sequence[float | None] | None = None
    # Per-row outcome series observed strictly before the row's cutoff.
    outcome_series_by_row: Sequence[Sequence[float] | None] | None = None

    def last_outcome_for(self, index: int) -> float | None:
        """The last observed outcome for row ``index``, if known."""
        if self.last_outcome_by_row is not None:
            if index >= len(self.last_outcome_by_row):
                raise BaselineError(
                    "last_outcome_by_row is shorter than the number of rows"
                )
            return self.last_outcome_by_row[index]
        participant = self.participants[index] if index < len(self.participants) else None
        if participant is None:
            return None
        return self.last_outcome.get(participant)

    def series_for(self, index: int) -> Sequence[float] | None:
        """The outcome series available for row ``index``, if known."""
        if self.outcome_series_by_row is not None:
            if index >= len(self.outcome_series_by_row):
                raise BaselineError(
                    "outcome_series_by_row is shorter than the number of rows"
                )
            return self.outcome_series_by_row[index]
        participant = self.participants[index] if index < len(self.participants) else None
        if participant is None:
            return None
        return self.outcome_series.get(participant)


class Baseline(Protocol):
    """Common interface for every baseline."""

    name: str

    def fit(self, x: Any, y: Any, context: FitContext) -> "Baseline":  # pragma: no cover
        ...

    def predict(self, x: Any, context: FitContext) -> Any:  # pragma: no cover
        ...


def _as_list(x: Any) -> list:
    if hasattr(x, "tolist"):
        return x.tolist()
    return [list(row) if isinstance(row, (list, tuple)) else row for row in x]


def _flatten(x: Any) -> list[list[float]]:
    """Flatten a batch of windows into one feature row per sample.

    Accepts the two shapes the project uses:

    * ``[B, W, F]`` — a batch of windows → B rows of ``W*F`` features;
    * ``[N, P]``   — a matrix of rows → N rows of ``P`` features.

    The distinction matters: flattening ``[B, W, F]`` all the way to scalars
    silently changes the sample count and makes the fit impossible.
    """
    rows: list[list[float]] = []
    for item in _as_list(x):
        if isinstance(item, (list, tuple)):
            first = item[0] if item else None
            if isinstance(first, (list, tuple)):
                # [W, F] -> one row of W*F features
                rows.append([float(v) for sub in item for v in sub])
            else:
                rows.append([float(v) for v in item])
        else:
            rows.append([float(item)])
    return rows


class MeanBaseline:
    """Predicts the training-set mean outcome."""

    name = "mean"

    def __init__(self) -> None:
        self.mean: float = 0.0
        self._fitted = False

    def fit(self, x: Any, y: Any, context: FitContext | None = None) -> "MeanBaseline":
        values = y.tolist() if hasattr(y, "tolist") else list(y)
        if not values:
            raise BaselineError("cannot fit a mean baseline on an empty target")
        self.mean = sum(values) / len(values)
        self._fitted = True
        return self

    def predict(self, x: Any, context: FitContext | None = None) -> list[float]:
        if not self._fitted:
            raise BaselineError("MeanBaseline.predict called before fit")
        n = len(_as_list(x))
        return [self.mean] * n


class PersistenceBaseline:
    """Predicts each participant's last observed outcome."""

    name = "persistence"

    def __init__(self, fallback_mean: float = 0.0) -> None:
        self.fallback_mean = fallback_mean
        self.global_mean = 0.0
        self._fitted = False

    def fit(self, x: Any, y: Any, context: FitContext | None = None) -> "PersistenceBaseline":
        values = y.tolist() if hasattr(y, "tolist") else list(y)
        if values:
            self.global_mean = sum(values) / len(values)
        self.fallback_mean = self.global_mean
        self._fitted = True
        return self

    def predict(self, x: Any, context: FitContext | None = None) -> list[float]:
        if not self._fitted:
            raise BaselineError("PersistenceBaseline.predict called before fit")
        ctx = context or FitContext()
        n_rows = len(_as_list(x))
        participants = list(ctx.participants)
        if participants and len(participants) != n_rows:
            raise BaselineError(
                f"context lists {len(participants)} participants but the input "
                f"has {n_rows} rows; predictions would be misaligned"
            )
        out: list[float] = []
        for index in range(n_rows):
            value = ctx.last_outcome_for(index)
            if value is None:
                out.append(self.fallback_mean)
            else:
                out.append(float(value))
        return out


class RidgeBaseline:
    """L2-regularised linear regression on the flattened window.

    Implemented in closed form so the baseline suite has no hard dependency
    on scikit-learn. Features are standardised using training statistics only.
    """

    name = "ridge"

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.coef: list[float] = []
        self.intercept = 0.0
        self._means: list[float] = []
        self._scales: list[float] = []
        self._fitted = False

    def fit(self, x: Any, y: Any, context: FitContext | None = None) -> "RidgeBaseline":
        rows = _flatten(x)
        values = y.tolist() if hasattr(y, "tolist") else list(y)
        if not rows or len(rows) != len(values):
            raise BaselineError("ridge baseline: inconsistent X and y")
        n_features = len(rows[0])
        self._means = [sum(r[j] for r in rows) / len(rows) for j in range(n_features)]
        variances = [
            sum((r[j] - self._means[j]) ** 2 for r in rows) / max(len(rows) - 1, 1)
            for j in range(n_features)
        ]
        self._scales = [math.sqrt(v) if v > 1e-12 else 1.0 for v in variances]

        design = [self._standardise(r) + [1.0] for r in rows]
        y_mean = sum(values) / len(values)
        centered_y = [v - y_mean for v in values]

        # Normal equations with an L2 penalty on the coefficients (not the bias).
        p = n_features + 1
        ata = [[0.0] * p for _ in range(p)]
        aty = [0.0] * p
        for row, target in zip(design, centered_y):
            for i in range(p):
                aty[i] += row[i] * target
                for j in range(p):
                    ata[i][j] += row[i] * row[j]
        for i in range(n_features):
            ata[i][i] += self.alpha
        solution = _solve_linear_system(ata, aty)
        if solution is None:
            raise BaselineError("ridge baseline: normal equations are singular")
        self.coef = solution[:n_features]
        self.intercept = solution[n_features] + y_mean
        self._fitted = True
        return self

    def _standardise(self, row: Sequence[float]) -> list[float]:
        return [(row[j] - self._means[j]) / self._scales[j] for j in range(len(row))]

    def predict(self, x: Any, context: FitContext | None = None) -> list[float]:
        if not self._fitted:
            raise BaselineError("RidgeBaseline.predict called before fit")
        out: list[float] = []
        for row in _flatten(x):
            standardised = self._standardise(row)
            out.append(
                self.intercept + sum(c * v for c, v in zip(self.coef, standardised))
            )
        return out


class TreeBaseline:
    """Gradient-boosted trees (scikit-learn, optional dependency)."""

    name = "tree"

    def __init__(
        self,
        n_estimators: int = 400,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        random_state: int = 20261022,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state
        self._model: Any = None

    def fit(self, x: Any, y: Any, context: FitContext | None = None) -> "TreeBaseline":
        try:
            from sklearn.ensemble import GradientBoostingRegressor
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise BaselineError(
                "the tree baseline requires scikit-learn; install the optional "
                "'baselines' extra or use the ridge baseline instead"
            ) from exc
        rows = _flatten(x)
        values = y.tolist() if hasattr(y, "tolist") else list(y)
        self._model = GradientBoostingRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            random_state=self.random_state,
        )
        self._model.fit(rows, values)
        return self

    def predict(self, x: Any, context: FitContext | None = None) -> list[float]:
        if self._model is None:
            raise BaselineError("TreeBaseline.predict called before fit")
        return [float(v) for v in self._model.predict(_flatten(x))]


class AutoregressiveBaseline:
    """Per-participant AR(p) model of the outcome series.

    Only meaningful when the outcome is measured repeatedly per participant.
    Falls back to the participant's mean when the series is too short.
    """

    name = "autoregressive"

    def __init__(self, order: int = 2) -> None:
        self.order = order
        self._coefs: dict[str, list[float]] = {}
        self._pooled_coefs: list[float] = []
        self._means: dict[str, float] = {}
        self._n_participants_fitted = 0
        self._n_series_points = 0
        self._failure_reason: str | None = None
        self.global_mean = 0.0
        self._fitted = False

    def fit(self, x: Any, y: Any, context: FitContext | None = None) -> "AutoregressiveBaseline":
        ctx = context or FitContext()
        values = y.tolist() if hasattr(y, "tolist") else list(y)
        if values:
            self.global_mean = sum(values) / len(values)
        # The participant-level mapping may be empty when the context was
        # built per row. The per-row series are then aggregated back into
        # per-participant series, so the coefficients are still estimated
        # from training participants only.
        series_map: dict[str, list[float]] = {
            k: list(v) for k, v in ctx.outcome_series.items()
        }
        if ctx.outcome_series_by_row is not None:
            # Each row carries the participant's history UP TO that
            # row's cutoff, so the rows for one participant are nested
            # prefixes of the same series. Concatenating them would fit the
            # autoregression on a series in which every outcome appears
            # once per later cutoff, and the participant mean would be
            # wrong. The LONGEST prefix is the participant's most complete
            # history, and it is used.
            longest: dict[str, list[float]] = {}
            for participant, series in zip(ctx.participants, ctx.outcome_series_by_row):
                if series is None:
                    continue
                values = [float(value) for value in series]
                if len(values) > len(longest.get(participant, ())):
                    longest[participant] = values
            series_map.update(longest)
        for participant, series in series_map.items():
            self._means[participant] = (
                sum(series) / len(series) if series else self.global_mean
            )
            if len(series) <= self.order:
                continue
            design: list[list[float]] = []
            targets: list[float] = []
            for t in range(self.order, len(series)):
                design.append([series[t - k] for k in range(1, self.order + 1)])
                targets.append(series[t])
            self._coefs[participant] = _fit_ols(design, targets, self.order)
        # A pooled coefficient set, estimated across all training
        # participants, is used for an unseen participant. Without it the
        # baseline would collapse onto the global mean and would not be a
        # competitor at all.
        pooled_design: list[list[float]] = []
        pooled_targets: list[float] = []
        for participant, series in series_map.items():
            if len(series) <= self.order:
                continue
            for t_index in range(self.order, len(series)):
                pooled_design.append(
                    [series[t_index - k] for k in range(1, self.order + 1)]
                )
                pooled_targets.append(series[t_index])
        if pooled_design:
            self._pooled_coefs = _fit_ols(pooled_design, pooled_targets, self.order)
        self._fitted = True
        self._n_participants_fitted = len(series_map)
        self._n_series_points = len(pooled_design)
        self._failure_reason = (
            None
            if self._pooled_coefs
            else "no participant had a sufficiently long outcome series; the "
            "baseline falls back to the participant mean"
        )
        return self

    def fitted_specification(self) -> dict[str, Any]:
        """What was actually fitted, for the run manifest.

        A comparator whose specification is not recorded cannot be
        reproduced, and a baseline that silently fell back must say so.
        """
        return {
            "name": self.name,
            "order": self.order,
            "n_participants_fitted": getattr(self, "_n_participants_fitted", 0),
            "n_series_points": getattr(self, "_n_series_points", 0),
            "pooled_coefficients": list(self._pooled_coefs),
            "n_per_participant_coefficients": len(self._coefs),
            "failure_reason": getattr(self, "_failure_reason", None),
        }

    def predict(self, x: Any, context: FitContext | None = None) -> list[float]:
        if not self._fitted:
            raise BaselineError("AutoregressiveBaseline.predict called before fit")
        ctx = context or FitContext()
        n_rows = len(_as_list(x))
        participants = list(ctx.participants)
        if participants and len(participants) != n_rows:
            raise BaselineError(
                f"context lists {len(participants)} participants but the input "
                f"has {n_rows} rows; predictions would be misaligned"
            )
        out: list[float] = []
        for index in range(n_rows):
            series = ctx.series_for(index)
            participant = (
                participants[index] if index < len(participants) else None
            )
            coefs = (
                self._coefs.get(participant) if participant is not None else None
            )
            if coefs is None:
                coefs = self._pooled_coefs
            if coefs and series and len(series) >= self.order:
                recent = [series[-k] for k in range(1, self.order + 1)]
                out.append(sum(c * r for c, r in zip(coefs, recent)))
            elif participant is not None:
                out.append(self._means.get(participant, self.global_mean))
            else:
                out.append(self.global_mean)
        return out


def _fit_ols(design: list[list[float]], targets: list[float], ridge: float = 1e-6) -> list[float]:
    p = len(design[0])
    ata = [[0.0] * p for _ in range(p)]
    aty = [0.0] * p
    for row, target in zip(design, targets):
        for i in range(p):
            aty[i] += row[i] * target
            for j in range(p):
                ata[i][j] += row[i] * row[j]
    for i in range(p):
        ata[i][i] += ridge
    solution = _solve_linear_system(ata, aty)
    return solution if solution is not None else [0.0] * p


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float] | None:
    """Gaussian elimination with partial pivoting. Returns None if singular."""
    n = len(b)
    matrix = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(matrix[r][col]))
        if abs(matrix[pivot][col]) < 1e-12:
            return None
        matrix[col], matrix[pivot] = matrix[pivot], matrix[col]
        pivot_value = matrix[col][col]
        for row in range(col + 1, n):
            factor = matrix[row][col] / pivot_value
            if factor == 0.0:
                continue
            for k in range(col, n + 1):
                matrix[row][k] -= factor * matrix[col][k]
    solution = [0.0] * n
    for row in range(n - 1, -1, -1):
        total = matrix[row][n] - sum(
            matrix[row][k] * solution[k] for k in range(row + 1, n)
        )
        solution[row] = total / matrix[row][row]
    return solution


def build_context_from_windows(
    windows: Sequence[Any],
    outcome_history: Mapping[str, Sequence[tuple[Any, float]]],
) -> FitContext:
    """Build a per-row :class:`FitContext` from participants' own history.

    For each evaluation window, the "last observed outcome" and the
    "outcome series" are computed from outcomes measured **at or before
    that window's cutoff**. The cutoff day's own outcome is a past
    measurement, not the target. This is past information about a held-out
    participant, so it is legitimate at inference time; and it is what makes
    the persistence and autoregressive baselines meaningful. Building the
    context from the *training partition* instead would leave every test
    participant without an entry, silently reducing both baselines to the
    global mean.

    ``outcome_history`` maps a participant to a chronologically sorted
    sequence of ``(timestamp, value)`` pairs.
    """
    participants: list[str] = []
    last_by_row: list[float | None] = []
    series_by_row: list[list[float] | None] = []

    for window in windows:
        participant = getattr(window, "participant_id", None)
        cutoff = getattr(window, "cutoff", None)
        participants.append(str(participant))
        history = list(outcome_history.get(str(participant), ()))
        if cutoff is not None:
            history = [
                (timestamp, value)
                for timestamp, value in history
                if timestamp <= cutoff
            ]
        if history:
            last_by_row.append(float(history[-1][1]))
            series_by_row.append([float(value) for _, value in history])
        else:
            last_by_row.append(None)
            series_by_row.append(None)

    return FitContext(
        participants=participants,
        last_outcome_by_row=last_by_row,
        outcome_series_by_row=series_by_row,
    )


BASELINE_BUILDERS = {
    "mean_baseline": MeanBaseline,
    "persistence_baseline": PersistenceBaseline,
    "ridge_baseline": RidgeBaseline,
    "tree_baseline": TreeBaseline,
    "autoregressive_baseline": AutoregressiveBaseline,
}


def build_baseline(name: str, **kwargs: Any) -> Baseline:
    """Instantiate a baseline by name."""
    key = name.strip().lower()
    if key not in BASELINE_BUILDERS:
        raise BaselineError(
            f"unknown baseline {name!r}; available: {sorted(BASELINE_BUILDERS)}"
        )
    return BASELINE_BUILDERS[key](**kwargs)

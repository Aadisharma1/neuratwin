"""Uncertainty estimation that respects participant dependence.

Windows overlap in time and share participants, so a window-level bootstrap
understates uncertainty. Every function here clusters by participant by
default, and the sampling unit is reported in the output so no reader can
mistake a clustered interval for an i.i.d. one.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence


@dataclass
class Interval:
    """A confidence interval with an explicit sampling unit.

    ``status`` is ``"evaluated"`` when the interval was computed and
    ``"not_evaluated"`` when the preconditions (for example, too few
    participants) were not met. A not-evaluated interval reports the reason
    and never presents a number that looks like a result.
    """

    point: float
    low: float
    high: float
    level: float
    n_clusters: int
    n_observations: int
    unit: str
    p_value: float | None = None
    status: str = "evaluated"
    reason: str | None = None
    estimand: str = "E2"

    def to_dict(self) -> dict[str, Any]:
        return {
            "point": self.point,
            "low": self.low,
            "high": self.high,
            "level": self.level,
            "n_clusters": self.n_clusters,
            "n_observations": self.n_observations,
            "unit": self.unit,
            "p_value": self.p_value,
            "status": self.status,
            "reason": self.reason,
            "estimand": self.estimand,
        }


# The minimum number of participants (clusters) for a percentile bootstrap
# interval to be reported at all. Below this, the interval is not evaluated.
MIN_CLUSTERS_FOR_INTERVAL = 20


def minimum_detectable_difference(
    participant_level_differences: Sequence[float],
    *,
    n_participants: int | None = None,
    alpha: float = 0.05,
    power: float = 0.8,
) -> float:
    """The minimum detectable difference for a paired participant-level test.

    ``MDE = (z_{alpha/2} + z_{power}) * sigma_delta / sqrt(N)``, where
    ``sigma_delta`` is the participant-level standard deviation of the paired
    difference. Seeds do not buy participant-level power: they stabilise the
    training-noise component only.
    """
    values = [float(v) for v in participant_level_differences]
    if len(values) < 2:
        return float("nan")
    n = int(n_participants or len(values))
    if n < 1:
        return float("nan")
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    sigma = math.sqrt(variance)
    # Normal quantiles (two-sided alpha, one-sided power).
    z_alpha = 1.959963985 if abs(alpha - 0.05) < 1e-9 else _z_quantile(1 - alpha / 2)
    z_beta = 0.8416212336 if abs(power - 0.8) < 1e-9 else _z_quantile(power)
    return (z_alpha + z_beta) * sigma / math.sqrt(n)


def _z_quantile(p: float) -> float:
    """Inverse standard-normal CDF (Acklam's rational approximation)."""
    if not 0.0 < p < 1.0:
        raise ValueError("quantile probability must be in (0, 1)")
    a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
    b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00)
    plow = 0.02425
    phigh = 1 - plow
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
        )
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(
            ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        ) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
        ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1
    )


def holm_bonferroni(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm–Bonferroni adjusted p-values for a family of comparisons.

    The family is pre-registered in ``docs/EXPERIMENT_PROTOCOL.md``. The
    adjusted values are what may be quoted as significant; the raw values are
    reported alongside.
    """
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for index, (name, p) in enumerate(items):
        candidate = min(1.0, (m - index) * p)
        running_max = max(running_max, candidate)
        adjusted[name] = running_max
    return adjusted


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        return float("nan")
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = q * (len(sorted_values) - 1)
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return sorted_values[low]
    weight = position - low
    return sorted_values[low] * (1 - weight) + sorted_values[high] * weight


def cluster_bootstrap_interval(
    values_by_cluster: Mapping[str, Sequence[float]],
    statistic: Callable[[list[float]], float] = lambda v: sum(v) / len(v),
    *,
    level: float = 0.95,
    n_bootstrap: int = 10_000,
    seed: int = 20261022,
    unit: str = "participant",
    participant_weighted: bool = False,
    min_clusters: int = MIN_CLUSTERS_FOR_INTERVAL,
) -> Interval:
    """Bootstrap a statistic, resampling whole clusters (participants).

    Resampling participants — not windows — is what makes the interval valid
    when a participant contributes many overlapping windows.

    Parameters
    ----------
    participant_weighted:
        When ``True`` the statistic is the mean of the **per-cluster means**
        (estimand E1: the expected error for a randomly selected held-out
        participant). When ``False`` the statistic is applied to the pooled
        sample (estimand E2: window-pooled error). The choice changes the
        point estimate, so it is never implicit.
    min_clusters:
        The minimum number of participants for the interval to be reported.
        Below this the result is ``not_evaluated`` with a reason, rather
        than a confident-looking interval computed from a handful of
        clusters.
    """
    clusters = [list(v) for v in values_by_cluster.values() if len(v)]
    if not clusters:
        raise ValueError("cluster_bootstrap_interval requires at least one cluster")
    n_clusters = len(clusters)
    estimand = "E1" if participant_weighted else "E2"

    if n_clusters < min_clusters:
        return Interval(
            point=float("nan"),
            low=float("nan"),
            high=float("nan"),
            level=level,
            n_clusters=n_clusters,
            n_observations=sum(len(c) for c in clusters),
            unit=unit,
            status="not_evaluated",
            reason=(
                f"{n_clusters} participants in the evaluation partition; a "
                f"percentile bootstrap needs at least {min_clusters} for "
                "acceptable coverage. The interval is not reported."
            ),
            estimand=estimand,
        )

    point = _apply_statistic(clusters, statistic, participant_weighted)
    rng = random.Random(seed)
    replicates: list[float] = []
    for _ in range(n_bootstrap):
        sample: list[list[float]] = [
            clusters[rng.randrange(n_clusters)] for _ in range(n_clusters)
        ]
        replicates.append(_apply_statistic(sample, statistic, participant_weighted))
    replicates.sort()
    alpha = (1.0 - level) / 2.0
    return Interval(
        point=point,
        low=_percentile(replicates, alpha),
        high=_percentile(replicates, 1.0 - alpha),
        level=level,
        n_clusters=n_clusters,
        n_observations=sum(len(c) for c in clusters),
        unit=unit,
        status="evaluated",
        estimand=estimand,
    )


def _apply_statistic(
    clusters: Sequence[Sequence[float]],
    statistic: Callable[[list[float]], float],
    participant_weighted: bool,
) -> float:
    """Apply the statistic to a set of clusters, pooled or participant-weighted."""
    if not participant_weighted:
        pooled = [value for cluster in clusters for value in cluster]
        return statistic(pooled)
    per_cluster = [statistic(list(cluster)) for cluster in clusters]
    return sum(per_cluster) / len(per_cluster) if per_cluster else float("nan")


def metric_by_participant(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    participants: Sequence[str],
    metric: Callable[[float, float], float] = lambda t, p: abs(t - p),
) -> dict[str, list[float]]:
    """Group per-sample metric contributions by participant.

    The metric is applied to each (target, prediction) pair, so it must be a
    per-sample contribution (absolute error, squared error, ...). The result
    feeds :func:`cluster_bootstrap_interval`, which resamples the
    participants rather than the rows.
    """
    if len(y_true) != len(y_pred) or len(y_true) != len(participants):
        raise ValueError("length mismatch between targets, predictions, participants")
    buckets: dict[str, list[float]] = {}
    for participant, t, p in zip(participants, y_true, y_pred):
        buckets.setdefault(participant, []).append(float(metric(float(t), float(p))))
    return buckets


def paired_cluster_bootstrap_difference(
    errors_a: Mapping[str, Sequence[float]],
    errors_b: Mapping[str, Sequence[float]],
    *,
    level: float = 0.95,
    n_bootstrap: int = 10_000,
    seed: int = 20261022,
    participant_weighted: bool = True,
    min_clusters: int = MIN_CLUSTERS_FOR_INTERVAL,
) -> Interval:
    """Bootstrap the difference in error between two models.

    The estimator follows the pre-registered analysis plan: for each
    participant the *paired* difference of the per-window errors is formed
    first, then participants are resampled with replacement and the
    participant-weighted mean difference is recomputed. Participants present
    in only one model are an error, not something to silently intersect
    away: dropping them would change the comparison's sample without
    saying so.

    The two-sided bootstrap p-value uses the finite-sample correction
    ``2 * min((#{d* <= 0} + 1)/(B + 1), (#{d* >= 0} + 1)/(B + 1))``, so it
    cannot be exactly zero and is mildly conservative.
    """
    if set(errors_a) != set(errors_b):
        only_a = sorted(set(errors_a) - set(errors_b))
        only_b = sorted(set(errors_b) - set(errors_a))
        raise ValueError(
            "the two models must be evaluated on the same participants; "
            f"only in A: {only_a[:5]}, only in B: {only_b[:5]}"
        )
    shared = sorted(errors_a)
    if not shared:
        raise ValueError("no shared participants between the two models")
    a = {k: list(errors_a[k]) for k in shared}
    b = {k: list(errors_b[k]) for k in shared}

    n_clusters = len(shared)
    estimand = "E1" if participant_weighted else "E2"

    if n_clusters < min_clusters:
        return Interval(
            point=float("nan"),
            low=float("nan"),
            high=float("nan"),
            level=level,
            n_clusters=n_clusters,
            n_observations=sum(len(a[k]) for k in shared),
            unit="participant",
            status="not_evaluated",
            reason=(
                f"{n_clusters} participants in the evaluation partition; a paired "
                f"bootstrap needs at least {min_clusters} for acceptable "
                "coverage. The comparison is not reported."
            ),
            estimand=estimand,
        )

    def difference(sample_clusters: Sequence[str]) -> float:
        if participant_weighted:
            per_participant = [
                _mean(a[k]) - _mean(b[k]) for k in sample_clusters
            ]
            return sum(per_participant) / len(per_participant)
        mean_a = _apply_statistic([a[k] for k in sample_clusters], _mean, False)
        mean_b = _apply_statistic([b[k] for k in sample_clusters], _mean, False)
        return mean_a - mean_b

    point = difference(shared)
    rng = random.Random(seed)
    replicates: list[float] = []
    for _ in range(n_bootstrap):
        picked = [shared[rng.randrange(n_clusters)] for _ in range(n_clusters)]
        replicates.append(difference(picked))
    replicates.sort()

    n_le = sum(1 for value in replicates if value <= 0.0)
    n_ge = sum(1 for value in replicates if value >= 0.0)
    p_value = min(
        1.0,
        2.0 * min((n_le + 1) / (n_bootstrap + 1), (n_ge + 1) / (n_bootstrap + 1)),
    )

    alpha = (1.0 - level) / 2.0
    return Interval(
        point=point,
        low=_percentile(replicates, alpha),
        high=_percentile(replicates, 1.0 - alpha),
        level=level,
        n_clusters=n_clusters,
        n_observations=sum(len(a[k]) for k in shared),
        unit="participant",
        p_value=p_value,
        status="evaluated",
        estimand=estimand,
    )


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def aggregate_seeds(
    per_seed_metrics: Mapping[int, Mapping[str, float]],
    metric: str,
) -> dict[str, Any]:
    """Aggregate a metric across seeds.

    Individual seed values are always returned alongside the aggregate: a
    mean without its seeds hides instability.
    """
    values = [float(m[metric]) for m in per_seed_metrics.values() if metric in m]
    if not values:
        return {"metric": metric, "n_seeds": 0, "values": [], "mean": None, "std": None}
    mean = sum(values) / len(values)
    if len(values) > 1:
        variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
        std = math.sqrt(variance)
    else:
        # A single seed has no estimable spread. Zero would read as
        # "no variance" rather than "not estimable".
        std = None
    return {
        "metric": metric,
        "n_seeds": len(values),
        "values": values,
        "seeds": sorted(per_seed_metrics.keys()),
        "mean": mean,
        "std": std,
        "min": min(values),
        "max": max(values),
    }


def summarise_run_seeds(
    per_seed: Mapping[int, Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarise a full experiment family (one entry per seed)."""
    summary: dict[str, Any] = {"n_seeds": len(per_seed), "per_seed": {}}
    metric_names: set[str] = set()
    for payload in per_seed.values():
        metric_names.update(payload.get("metrics", {}).keys())
    for metric in sorted(metric_names):
        flat = {
            seed: payload.get("metrics", {})
            for seed, payload in per_seed.items()
        }
        summary[metric] = aggregate_seeds(flat, metric)
    return summary

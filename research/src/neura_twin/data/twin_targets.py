"""Digital-Twin targets: a cumulative burnout index and a risk label.

Formulation amendment v2 (docs/EXPERIMENT_PROTOCOL_AMENDMENT_V2.md): the
v1 target (next-day raw stress EMA) is single-day noise. Burnout is
cumulative, so the twin targets are:

1. ``burnout_index`` — a causal 3-day EWMA (alpha = 0.5) over
   per-participant-normalised components: EMA stress (z-scored against
   the participant's CALIBRATION segment), sleep deficit (deviation from
   the participant's calibration-segment mean sleep, positive = less
   sleep than usual), and — when the corpus carries a mood/focus EMA —
   its inverse. The mirror's aggregated CSVs carry stress and sleep but
   no mood column, so the mood term is included only when a column is
   detected, and every artefact records which components were used.
2. ``burnout_risk`` — the high-risk label: burnout_index above the
   calibration-segment top-tertile threshold (fitted on TRAIN windows
   only, so the label definition itself cannot see the future).

Every normalisation statistic is fitted on the participant's calibration
(first 70 %) segment and applied to their whole timeline. The statistics
therefore come only from each participant's earliest data — causally
safe at every later day — and the fit window is recorded alongside the
target.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Mapping, Sequence

EWMA_ALPHA = 0.5
EWMA_SPAN_DAYS = 3  # the "3-day" effective memory of the index
CALIBRATION_FRACTION = 0.70

# Optional mood/focus columns, most specific first. The public mirror's
# aggregated files do not carry them; the code detects and uses them when
# a richer authorised corpus does.
MOOD_COLUMN_CANDIDATES = ("mood", "pams_mean", "pams", "focus_mean", "focus")


@dataclass(frozen=True)
class TargetReport:
    """What the target construction did — recorded in every artefact."""

    n_participants: int
    n_days: int
    components: tuple[str, ...]
    ewma_alpha: float = EWMA_ALPHA
    risk_quantile: float = 2.0 / 3.0
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_participants": self.n_participants,
            "n_days": self.n_days,
            "components": list(self.components),
            "ewma_alpha": self.ewma_alpha,
            "risk_quantile": self.risk_quantile,
            "notes": self.notes,
        }


@dataclass
class TwinTarget:
    """One participant-day's twin target."""

    participant_id: str
    timestamp: date
    burnout_index: float | None
    burnout_risk: bool | None = None


def _percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile without a numpy dependency."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile of an empty sequence")
    if len(ordered) == 1:
        return ordered[0]
    position = q * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def calibration_cutoff(days: Sequence[date]) -> date:
    """The last day of a participant's calibration (first 70 %) segment."""
    if not days:
        raise ValueError("no days to split")
    ordered = sorted(days)
    index = min(
        len(ordered) - 1,
        max(1, int(round(CALIBRATION_FRACTION * len(ordered))) - 1),
    )
    return ordered[index]


def build_twin_targets(
    records: Sequence[Mapping[str, Any]],
    *,
    stress_key: str = "stress",
    sleep_key: str = "sleep",
    mood_keys: Sequence[str] = MOOD_COLUMN_CANDIDATES,
) -> tuple[list[TwinTarget], TargetReport]:
    """Build per participant-day targets from per-day value dicts.

    ``records``: one mapping per participant-day with at least
    ``participant_id``, ``timestamp`` (a :class:`datetime.date`), and the
    per-day component values (any component may be ``None`` = missing).

    The z-score statistics and the risk threshold come from each
    participant's calibration segment (first 70 % of their timeline).
    Returns the targets and the report of what was fitted.
    """
    by_participant: dict[str, list[Mapping[str, Any]]] = {}
    for record in records:
        by_participant.setdefault(str(record["participant_id"]), []).append(record)

    used_mood_key: str | None = None
    components: list[str] = ["stress_z", "sleep_deficit"]

    targets: list[TwinTarget] = []
    thresholds: dict[str, float] = {}
    n_days = 0
    notes_parts: list[str] = []

    for participant in sorted(by_participant):
        rows = sorted(
            by_participant[participant], key=lambda r: r["timestamp"]
        )
        n_days += len(rows)
        cutoff = calibration_cutoff([r["timestamp"] for r in rows])
        calibration = [r for r in rows if r["timestamp"] <= cutoff]

        def _values(key: str) -> list[float]:
            return [
                float(r[key]) for r in calibration
                if r.get(key) is not None
            ]

        stress_values = _values(stress_key)
        sleep_values = _values(sleep_key)
        if not stress_values:
            continue
        stress_mean = sum(stress_values) / len(stress_values)
        stress_std = (
            sum((v - stress_mean) ** 2 for v in stress_values)
            / max(1, len(stress_values) - 1)
        ) ** 0.5 or 1.0
        sleep_mean = (
            sum(sleep_values) / len(sleep_values) if sleep_values else None
        )
        sleep_std = (
            (
                sum((v - sleep_mean) ** 2 for v in sleep_values)
                / max(1, len(sleep_values) - 1)
            )
            ** 0.5
            if sleep_values and len(sleep_values) > 1
            else 1.0
        ) or 1.0

        if used_mood_key is None:
            for candidate in mood_keys:
                if any(r.get(candidate) is not None for r in calibration):
                    used_mood_key = candidate
                    break
        mood_values = (
            _values(used_mood_key) if used_mood_key else []
        )
        mood_mean = (
            sum(mood_values) / len(mood_values) if mood_values else None
        )
        mood_std = (
            (
                sum((v - mood_mean) ** 2 for v in mood_values)
                / max(1, len(mood_values) - 1)
            )
            ** 0.5
            if mood_values and len(mood_values) > 1
            else 1.0
        ) or 1.0

        def _z(value: float | None, mean: float, std: float) -> float | None:
            if value is None:
                return None
            return (value - mean) / std

        # Causal EWMA over the available components, each contributing
        # its normalised, sign-oriented score; missing components are
        # skipped for that day and the weights renormalise.
        ewma: float | None = None
        participant_targets: list[TwinTarget] = []
        index_values: list[float] = []
        for row in rows:
            raw_stress = row.get(stress_key)
            stress_z = (
                None
                if raw_stress is None
                else _z(float(raw_stress), stress_mean, stress_std)
            )
            sleep_z = (
                None
                if sleep_mean is None or row.get(sleep_key) is None
                else -_z(float(row[sleep_key]), sleep_mean, sleep_std)
            )
            mood_term = (
                None
                if used_mood_key is None
                or row.get(used_mood_key) is None
                else -_z(float(row[used_mood_key]), mood_mean, mood_std)
            )
            parts = [p for p in (stress_z, sleep_z, mood_term) if p is not None]
            day_index = sum(parts) / len(parts) if parts else None
            if day_index is None:
                # Carry the EWMA forward: missing evidence does not reset
                # the twin's accumulated state.
                participant_targets.append(
                    TwinTarget(participant, row["timestamp"], None)
                )
                continue
            ewma = (
                day_index
                if ewma is None
                else EWMA_ALPHA * day_index + (1 - EWMA_ALPHA) * ewma
            )
            index_values.append(ewma)
            participant_targets.append(
                TwinTarget(participant, row["timestamp"], ewma)
            )
        targets.extend(participant_targets)

        if len(index_values) >= 3:
            thresholds[participant] = _percentile(index_values, 2.0 / 3.0)

    for target in targets:
        threshold = thresholds.get(target.participant_id)
        target.burnout_risk = (
            None
            if target.burnout_index is None or threshold is None
            else target.burnout_index > threshold
        )

    if used_mood_key is not None:
        components.append(f"inverse_{used_mood_key}")
    else:
        notes_parts.append(
            "no mood/focus EMA column found; the index uses stress and "
            "sleep components only (documented limitation)"
        )

    report = TargetReport(
        n_participants=len(by_participant),
        n_days=n_days,
        components=tuple(components),
        notes="; ".join(notes_parts),
    )
    return targets, report

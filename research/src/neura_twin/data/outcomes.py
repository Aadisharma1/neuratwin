"""The PHQ-4 screening outcome: scoring, validity, and eligibility.

The primary task (decision D-01) is **screening-outcome prediction**: predict
a future, independently observed PHQ-4 total score from behavioural
observations available before the prediction cutoff.

What this module deliberately does NOT do:

* It does not claim to measure cognitive fatigue. The PHQ-4 is a screening
  instrument for anxiety and depressive symptoms; a prediction of a future
  PHQ-4 score is a prediction of a future *screening score*, and every
  artefact that reports one must say so.
* It does not fabricate an assessment. If no eligible future assessment
  exists for a participant, no sample is produced.
* It does not prorate silently. A score computed from missing items is
  flagged, because a prorated score is a weaker measurement than a complete
  one and the analysis must be able to exclude it.

The scoring rules below follow the standard PHQ-4 conventions: four items
scored 0-3, a total range of 0-12, and prorating permitted when one to
three items are missing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Iterable, Mapping, Sequence

#: The four PHQ-4 items, in their canonical order.
PHQ4_ITEM_NAMES: tuple[str, ...] = (
    "nervous",
    "down",
    "worry",
    "unworry",
)

#: Valid response range for a single PHQ-4 item.
PHQ4_ITEM_MIN = 0
PHQ4_ITEM_MAX = 3

#: Valid range for the PHQ-4 total score.
PHQ4_TOTAL_MIN = 0
PHQ4_TOTAL_MAX = 12


class OutcomeError(ValueError):
    """Raised for an invalid outcome specification or an invalid score."""


@dataclass(frozen=True)
class Phq4Score:
    """A PHQ-4 total with the provenance of its computation."""

    total: int
    items_answered: int
    items_missing: int
    prorated: bool
    item_values: tuple[int | None, ...] = ()

    @property
    def is_complete(self) -> bool:
        """A complete score answered every item."""
        return self.items_missing == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "items_answered": self.items_answered,
            "items_missing": self.items_missing,
            "prorated": self.prorated,
            "is_complete": self.is_complete,
        }


def score_phq4(
    item_values: Sequence[int | None],
    *,
    allow_proration: bool = True,
) -> Phq4Score | None:
    """Compute a PHQ-4 total from the four item responses.

    Returns ``None`` when no item was answered (there is no score). A score
    computed from one to three missing items is *prorated*: the sum is
    rescaled to the full range and rounded to the nearest integer, and the
    result is flagged so the analysis can exclude it.

    Prorating is refused by default for a **primary** analysis, because a
    prorated score is not the same measurement as a complete one; the caller
    must opt in explicitly.
    """
    if len(item_values) != len(PHQ4_ITEM_NAMES):
        raise OutcomeError(
            f"the PHQ-4 has {len(PHQ4_ITEM_NAMES)} items; got {len(item_values)}"
        )
    answered: list[int] = []
    for index, value in enumerate(item_values):
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int):
            raise OutcomeError(
                f"PHQ-4 item {PHQ4_ITEM_NAMES[index]!r} must be an integer in "
                f"[{PHQ4_ITEM_MIN}, {PHQ4_ITEM_MAX}]; got {value!r}"
            )
        if not PHQ4_ITEM_MIN <= value <= PHQ4_ITEM_MAX:
            raise OutcomeError(
                f"PHQ-4 item {PHQ4_ITEM_NAMES[index]!r} is {value}, outside "
                f"[{PHQ4_ITEM_MIN}, {PHQ4_ITEM_MAX}]"
            )
        answered.append(value)

    if not answered:
        return None

    missing = len(item_values) - len(answered)
    if missing and not allow_proration:
        raise OutcomeError(
            f"{missing} PHQ-4 item(s) are missing and proration is not allowed; "
            "a primary analysis requires a complete instrument"
        )

    raw = sum(answered)
    if missing:
        # Rescale to the full 0-12 range and round to the nearest integer.
        prorated = round(raw * len(item_values) / len(answered))
        total = max(PHQ4_TOTAL_MIN, min(PHQ4_TOTAL_MAX, int(prorated)))
    else:
        total = raw

    return Phq4Score(
        total=total,
        items_answered=len(answered),
        items_missing=missing,
        prorated=missing > 0,
        item_values=tuple(item_values),
    )


def is_valid_phq4(total: Any) -> bool:
    """Whether a value is a usable PHQ-4 total."""
    if isinstance(total, bool) or not isinstance(total, (int, float)):
        return False
    if isinstance(total, float) and not float(total).is_integer():
        return False
    return PHQ4_TOTAL_MIN <= total <= PHQ4_TOTAL_MAX


# ---------------------------------------------------------------------------
# The protocol
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OutcomeProtocol:
    """The frozen rules for the prediction outcome.

    These are the properties that make the task a *forecast* rather than a
    reconstruction:

    * ``min_horizon_days`` — the outcome must be measured at least this many
      days after the prediction cutoff;
    * ``max_gap_days`` — and no more than this many days after it, so that
      the realised lead time is a controlled quantity rather than an
      accident of the assessment calendar;
    * ``allow_proration`` — whether a score computed from missing items is
      admissible.
    """

    name: str = "phq4_total"
    instrument: str = "PHQ-4"
    unit: str = "points"
    valid_min: int = PHQ4_TOTAL_MIN
    valid_max: int = PHQ4_TOTAL_MAX
    min_horizon_days: int = 7
    max_gap_days: int = 28
    allow_proration: bool = False
    # A participant may contribute several eligible assessments; the analysis
    # must state how it treats them.
    multiple_assessments_policy: str = "first_eligible_after_cutoff"

    def validate(self) -> None:
        if self.min_horizon_days < 1:
            raise OutcomeError("min_horizon_days must be >= 1 for a forecast task")
        if self.max_gap_days < self.min_horizon_days:
            raise OutcomeError(
                "max_gap_days must be >= min_horizon_days; a window in which "
                "no outcome can ever be eligible is a configuration error"
            )
        if self.valid_min > self.valid_max:
            raise OutcomeError("valid_min must be <= valid_max")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "instrument": self.instrument,
            "unit": self.unit,
            "valid_range": [self.valid_min, self.valid_max],
            "min_horizon_days": self.min_horizon_days,
            "max_gap_days": self.max_gap_days,
            "allow_proration": self.allow_proration,
            "multiple_assessments_policy": self.multiple_assessments_policy,
        }


#: The protocol adopted for the primary task (decision D-01).
PHQ4_PROTOCOL = OutcomeProtocol()


# ---------------------------------------------------------------------------
# Eligibility
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Assessment:
    """One observed screening assessment."""

    participant_id: str
    measured_at: date
    score: int
    prorated: bool = False
    items_answered: int = 4
    source: str = "unknown"

    def to_dict(self) -> dict[str, Any]:
        return {
            "participant_id": self.participant_id,
            "measured_at": self.measured_at.isoformat(),
            "score": self.score,
            "prorated": self.prorated,
            "items_answered": self.items_answered,
            "source": self.source,
        }


@dataclass(frozen=True)
class OutcomeSelection:
    """The outcome chosen for a prediction, with its realised lead time."""

    assessment: Assessment
    lead_time_days: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "assessment": self.assessment.to_dict(),
            "lead_time_days": self.lead_time_days,
        }


def select_next_assessment(
    assessments: Sequence[Assessment],
    *,
    cutoff: date,
    protocol: OutcomeProtocol = PHQ4_PROTOCOL,
) -> OutcomeSelection | None:
    """Choose the outcome for a prediction made at ``cutoff``.

    The first assessment measured at least ``min_horizon_days`` after the
    cutoff and no more than ``max_gap_days`` after it is selected. A
    participant with no eligible assessment yields no sample: the record is
    absent, not imputed.
    """
    protocol.validate()
    eligible: list[Assessment] = []
    for assessment in assessments:
        lead = (assessment.measured_at - cutoff).days
        if lead < protocol.min_horizon_days or lead > protocol.max_gap_days:
            continue
        if not protocol.valid_min <= assessment.score <= protocol.valid_max:
            continue
        if assessment.prorated and not protocol.allow_proration:
            continue
        eligible.append(assessment)
    if not eligible:
        return None
    eligible.sort(key=lambda a: a.measured_at)
    chosen = eligible[0]
    return OutcomeSelection(
        assessment=chosen, lead_time_days=(chosen.measured_at - cutoff).days
    )


def participant_history(
    assessments: Sequence[Assessment], *, participant_id: str, before: date
) -> list[Assessment]:
    """The participant's assessments measured strictly before ``before``.

    This is the *permitted* history for an autoregressive baseline at a
    prediction cutoff: outcomes already observed, and nothing later.
    """
    history = [
        a
        for a in assessments
        if a.participant_id == participant_id and a.measured_at < before
    ]
    history.sort(key=lambda a: a.measured_at)
    return history


def summarise_lead_times(selections: Iterable[OutcomeSelection]) -> dict[str, Any]:
    """Summarise the realised lead times of a set of selections.

    The elapsed time to the assessment is reported because the protocol
    bounds it; if the data cannot honour the bound, that must be visible
    rather than averaged away.
    """
    leads = [s.lead_time_days for s in selections]
    if not leads:
        return {"n": 0, "mean": None, "min": None, "max": None, "median": None}
    ordered = sorted(leads)
    mid = len(ordered) // 2
    median = (
        float(ordered[mid])
        if len(ordered) % 2
        else (ordered[mid - 1] + ordered[mid]) / 2.0
    )
    return {
        "n": len(leads),
        "mean": sum(leads) / len(leads),
        "min": ordered[0],
        "max": ordered[-1],
        "median": median,
    }

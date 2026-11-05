"""Canonical terminology, and an explicit compatibility layer for legacy names.

The original system called its target a "fatigue risk score" and its output a
"fatigue risk estimate". The primary task is now **screening-outcome
prediction**: the target is a future PHQ-4 total score, and the output is a
prediction of that score. Calling either a "fatigue risk" invites exactly
the clinical overclaim the audit rejected.

A blind global rename would break the project, so legacy identifiers are
mapped explicitly here. Callers that still receive a legacy name (an old
result file, an old manifest) get a canonical name plus a warning, rather
than silently continuing to mean the old thing.
"""

from __future__ import annotations

import warnings
from typing import Any

#: The canonical term for each concept.
CANONICAL_TERMS: dict[str, str] = {
    "outcome": "screening outcome (PHQ-4 total score)",
    "risk_score": "predicted screening outcome",
    "fatigue_risk": "predicted screening outcome",
    "fatigue_risk_score": "predicted screening outcome",
    "fatigue": "screening outcome",
    "burnout_risk": "predicted screening outcome",
    "risk_band": "predicted-outcome band",
    "tst": "temporal forecaster",
}

#: Legacy identifiers mapped to their canonical counterparts.
LEGACY_ALIASES: dict[str, str] = {
    "fatigue_risk_score": "predicted screening outcome",
    "fatigue_risk": "predicted screening outcome",
    "fatigue_score": "screening outcome",
    "burnout_risk_score": "predicted screening outcome",
    "burnout_risk": "predicted screening outcome",
    "fatigue": "screening outcome",
}

#: Phrases that must not appear in a result label or a user-visible string.
#: They are checked by a test over the source tree.
PROHIBITED_RESULT_PHRASES: tuple[str, ...] = (
    "cognitive fatigue risk",
    "fatigue risk score",
    "burnout risk score",
    "predicts burnout",
    "prevents burnout",
    "clinical risk estimate",
)

#: The wording used in user-facing and report-facing text.
SCOPE_STATEMENT = (
    "This system predicts a future PHQ-4 screening score from preceding "
    "behavioural telemetry. It does not measure cognitive fatigue, does not "
    "diagnose burnout, and has not been shown to prevent anything."
)


def canonical_term(term: str) -> str:
    """The canonical wording for a term, with a warning for legacy names."""
    key = term.strip().lower()
    if key in LEGACY_ALIASES:
        replacement = LEGACY_ALIASES[key]
        warnings.warn(
            f"the term {term!r} is legacy and means {replacement!r}; "
            "use the canonical wording in new code and reports",
            DeprecationWarning,
            stacklevel=2,
        )
        return replacement
    return CANONICAL_TERMS.get(key, term)


def rename_result_keys(payload: dict[str, Any]) -> dict[str, Any]:
    """Rename legacy keys in a result payload, preserving the values.

    Used when reading a result file written before the terminology change, so
    that an old artefact is not silently interpreted under new names.
    """
    renamed: dict[str, Any] = {}
    for key, value in payload.items():
        new_key = LEGACY_ALIASES.get(key.lower(), key)
        renamed[new_key] = value
    return renamed


def describe_scope() -> dict[str, Any]:
    """A machine-readable statement of what the system does and does not do."""
    return {
        "task": "screening-outcome prediction",
        "target": "future PHQ-4 total score (0-12)",
        "scope_statement": SCOPE_STATEMENT,
        "not_claimed": [
            "cognitive-fatigue measurement",
            "burnout diagnosis",
            "clinical risk estimation",
            "prevention of burnout",
        ],
        "canonical_terms": dict(sorted(CANONICAL_TERMS.items())),
        "legacy_aliases": dict(sorted(LEGACY_ALIASES.items())),
    }

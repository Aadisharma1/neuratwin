"""Tests for the terminology layer (decision D-01, priority 1.3).

The point of these tests is that the *wording* of the project's claims is
enforced, not merely intended. A regression that reintroduces "fatigue risk"
as a result label is a scientific regression.
"""

from __future__ import annotations

import pathlib
import re

import pytest

from neura_twin.terminology import (
    CANONICAL_TERMS,
    LEGACY_ALIASES,
    PROHIBITED_RESULT_PHRASES,
    SCOPE_STATEMENT,
    canonical_term,
    describe_scope,
    rename_result_keys,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
SOURCE_DIRS = ("src", "scripts", "configs")


class TestCanonicalTerms:
    def test_a_legacy_term_maps_to_its_canonical_meaning(self):
        with pytest.warns(DeprecationWarning):
            assert canonical_term("fatigue_risk_score") == "predicted screening outcome"
        with pytest.warns(DeprecationWarning):
            assert canonical_term("fatigue") == "screening outcome"

    def test_a_canonical_term_is_returned_unchanged(self):
        assert canonical_term("predicted screening outcome") == "predicted screening outcome"

    def test_every_legacy_alias_has_a_canonical_meaning(self):
        for alias, meaning in LEGACY_ALIASES.items():
            assert meaning in CANONICAL_TERMS.values()

    def test_renaming_result_keys_preserves_the_values(self):
        payload = {"fatigue_risk_score": 0.7, "mae": 0.1}
        renamed = rename_result_keys(payload)
        assert renamed["predicted screening outcome"] == 0.7
        assert renamed["mae"] == 0.1
        assert "fatigue_risk_score" not in renamed


class TestScopeStatement:
    def test_the_scope_statement_names_the_task_and_the_refusals(self):
        scope = describe_scope()
        assert scope["task"] == "screening-outcome prediction"
        assert "PHQ-4" in scope["target"]
        refused = " ".join(scope["not_claimed"]).lower()
        for phrase in ("cognitive-fatigue", "burnout diagnosis", "prevention"):
            assert phrase in refused

    def test_the_statement_explicitly_disclaims_clinical_claims(self):
        text = SCOPE_STATEMENT.lower()
        assert "does not measure cognitive fatigue" in text
        assert "does not diagnose burnout" in text


class TestNoProhibitedPhrasesInResultBearingSource:
    """The prohibited phrases must not appear in the code that produces results.

    The check is scoped to the source tree and to the specific phrases, so a
    legitimate historical mention in a document is not a failure — only a
    live claim in code is.
    """

    def test_no_prohibited_phrase_appears_in_the_source_tree(self):
        offenders: list[str] = []
        for directory in SOURCE_DIRS:
            root = REPO_ROOT / directory
            if not root.exists():
                continue
            for path in root.rglob("*.py"):
                if path.name == "terminology.py":
                    # The module that *defines* the prohibited phrases is
                    # not itself a place where they are used as a claim.
                    continue
                text = path.read_text(encoding="utf-8").lower()
                for phrase in PROHIBITED_RESULT_PHRASES:
                    if phrase in text:
                        offenders.append(f"{path.relative_to(REPO_ROOT)}: {phrase}")
        assert not offenders, (
            "prohibited result phrasing found in the source tree: "
            + "; ".join(offenders)
        )

    def test_the_generation_prompt_describes_a_screening_outcome(self):
        from neura_twin.coupling.conditioning import SYSTEM_INSTRUCTION

        text = SYSTEM_INSTRUCTION.lower()
        assert "fatigue-risk" not in text
        assert "screening-outcome" in text
        assert "phq-4" in text

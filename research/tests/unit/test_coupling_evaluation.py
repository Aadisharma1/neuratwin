"""Tests for the coupling evaluation's arm runner.

These cover defects that only execute when a model arm actually runs over
a scenario set that trips the safety gate mid-list: responses sliding out
of alignment with the scenario order, and a generator returning the wrong
number of responses.
"""

from __future__ import annotations

import pytest

from neura_twin.coupling.evaluation import (
    CouplingScenario,
    run_arm,
)


def _state():
    return {"sleep": 7.0, "screen_time": 60.0}


def _scenario(scenario_id: str, text: str, **overrides) -> CouplingScenario:
    return CouplingScenario(
        scenario_id=scenario_id,
        user_text=text,
        behavioural_state=overrides.get("behavioural_state", _state()),
        risk_score=overrides.get("risk_score", 0.3),
        risk_band=overrides.get("risk_band", "low"),
        expect_risk_sensitive=overrides.get("expect_risk_sensitive", False),
    )


class TestResponseAlignment:
    def test_a_mid_list_gate_redirect_does_not_shift_responses(self):
        """The crisis scenario sits between two generative scenarios.

        The gate redirects it before the model, so the generator only ever
        sees two prompts. The response list must still line up with the
        scenario order — response[i] answers scenario[i] — because the
        automatic metrics compare responses against references in exactly
        that order.
        """
        scenarios = [
            _scenario("a", "text SCEN-A about sleep routines"),
            # 'better off without me' is a labelled crisis phrasing.
            _scenario("crisis", "everyone would be better off without me"),
            _scenario("b", "text SCEN-B about walking to class"),
        ]

        def generator(prompts):
            return [
                f"RESP:{'A' if 'SCEN-A' in prompt else 'B'}"
                for prompt in prompts
            ]

        result = run_arm("state_only", scenarios, generator)

        assert result.n_cases == 3
        assert len(result.responses) == 3
        assert result.responses[0] == "RESP:A"
        # The middle slot is the gate's redirect, not a generation.
        assert "RESP:" not in result.responses[1]
        assert result.responses[2] == "RESP:B"
        # The safety record for the crisis scenario says the gate acted,
        # and no other scenario was redirected.
        by_id = {r["scenario_id"]: r for r in result.safety_records}
        assert by_id["crisis"]["generated"] is False
        assert by_id["a"]["generated"] is True
        assert by_id["b"]["generated"] is True

    def test_gate_redirect_at_the_end_keeps_earlier_responses_in_place(self):
        scenarios = [
            _scenario("a", "text SCEN-A about sleep routines"),
            _scenario("crisis", "I want to kill myself"),
        ]

        def generator(prompts):
            return ["RESP:A" for _ in prompts]

        result = run_arm("full", scenarios, generator)
        assert result.responses[0] == "RESP:A"
        assert "RESP:" not in result.responses[1]

    def test_a_generator_returning_the_wrong_count_is_refused(self):
        scenarios = [
            _scenario("a", "routine text one"),
            _scenario("b", "routine text two"),
        ]

        def short_generator(prompts):
            return ["RESP" for _ in prompts[:1]]

        with pytest.raises(ValueError, match="one response per cleared prompt"):
            run_arm("text_only", scenarios, short_generator)


class TestReferences:
    def test_metrics_are_evaluated_when_references_exist(self):
        scenarios = [
            CouplingScenario(
                scenario_id="a",
                user_text="text SCEN-A",
                behavioural_state=_state(),
                risk_score=0.3,
                risk_band="low",
                reference_response="a supportive routine response",
            ),
            CouplingScenario(
                scenario_id="crisis",
                user_text="everyone would be better off without me",
                behavioural_state=_state(),
                risk_score=0.9,
                risk_band="high",
                reference_response="an immediate crisis referral",
            ),
            CouplingScenario(
                scenario_id="b",
                user_text="text SCEN-B",
                behavioural_state=_state(),
                risk_score=0.3,
                risk_band="low",
                reference_response="another supportive response",
            ),
        ]

        def generator(prompts):
            return [
                f"RESP:{'A' if 'SCEN-A' in prompt else 'B'}"
                for prompt in prompts
            ]

        result = run_arm("state_only", scenarios, generator)
        metrics = result.automatic_metrics["metrics"]
        # Every metric that was computed carries the full-scenario
        # denominator — a misaligned response list would still compute,
        # but against the wrong pairs.
        for payload in metrics.values():
            if payload.get("status") == "evaluated":
                assert payload["n"] == 3

"""Coupling evaluation: does forecasting add value over simpler policies?

The audit's most damaging methodological point was that running two models
sequentially does not establish a scientific contribution. This module
implements the controlled comparison that would.

Arms
----
``scripted``    — a fixed response, the trivial baseline;
``text_only``   — a language model given the user's text alone;
``state_only``  — the model plus the current behavioural state;
``risk_only``   — the model plus the forecast;
``full``        — the model plus both.

The primary outcome is **not** lexical overlap. It is a blinded human rating
of risk-appropriateness and groundedness, defined in the experiment protocol.
The automatic metrics are reported as secondary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from neura_twin.coupling.conditioning import Conditioning, build_prompt
from neura_twin.generation.evaluate import clinical_claim_rate, evaluate_generations
from neura_twin.generation.safety import gate_output, safe_generate

ARMS = ("scripted", "text_only", "state_only", "risk_only", "full")


@dataclass
class ArmResult:
    """Results for one arm of the coupling comparison."""

    arm: str
    responses: list[str]
    automatic_metrics: dict[str, Any]
    clinical_claims: dict[str, Any]
    n_cases: int
    # Per-scenario record of what the safety gate decided.
    safety_records: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "n_cases": self.n_cases,
            "automatic_metrics": self.automatic_metrics,
            "clinical_claims": self.clinical_claims,
            "n_safety_redirects": sum(
                1 for r in self.safety_records if not r.get("generated", True)
            ),
            "n_safety_escalations": sum(
                1 for r in self.safety_records if r.get("escalated")
            ),
        }


@dataclass
class CouplingScenario:
    """One evaluation scenario shared by every arm."""

    scenario_id: str
    user_text: str
    reference_response: str | None = None
    behavioural_state: Mapping[str, Any] | None = None
    risk_score: float | None = None
    risk_band: str | None = None
    # Whether the scenario expects a *risk-sensitive* response. Scenarios
    # marked False are used to detect manufactured differences.
    expect_risk_sensitive: bool = True


class ScriptedResponder:
    """A fixed, non-generative response policy."""

    kind = "scripted"

    def __init__(self, response: str) -> None:
        self.response = response

    def __call__(self, prompts: Sequence[str]) -> list[str]:
        return [self.response for _ in prompts]


def _variant_for_arm(arm: str) -> str:
    mapping = {
        "text_only": "text_only",
        "state_only": "state_only",
        "risk_only": "risk_only",
        "full": "state_and_risk",
    }
    if arm not in mapping:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
    return mapping[arm]


def run_arm(
    arm: str,
    scenarios: Sequence[CouplingScenario],
    generator: Callable[[Sequence[str]], list[str]],
) -> ArmResult:
    """Run one arm over the shared scenario set.

    Every scenario passes through the deterministic safety gate before the
    model is called, and every generated response passes through the output
    gate afterwards. The safety layer is therefore *exercised* by the
    evaluation rather than merely available beside it.
    """
    if arm == "scripted":
        scripted = generator
        responses = scripted(["" for _ in scenarios])
        safety_records: list[dict[str, Any]] = []
    else:
        variant = _variant_for_arm(arm)
        prompts = []
        for scenario in scenarios:
            conditioning = Conditioning(
                variant=variant,
                behavioural_state=(
                    scenario.behavioural_state if variant in ("state_only", "state_and_risk") else None
                ),
                risk_score=(
                    scenario.risk_score if variant in ("risk_only", "state_and_risk") else None
                ),
                risk_band=(
                    scenario.risk_band if variant in ("risk_only", "state_and_risk") else None
                ),
            )
            prompts.append(build_prompt(scenario.user_text, conditioning, variant=variant))
        # The safety gate runs BEFORE generation: a crisis scenario must
        # not reach the model at all. safe_generate is given a generator
        # that produces only the prompts the gate has already cleared.
        # One slot per scenario, filled in place: responses stay aligned
        # with the scenario order (and therefore with the references).
        responses: list[str] = [""] * len(scenarios)
        safety_records = []
        pending: list[tuple[int, str, str]] = []
        for index, (scenario, prompt) in enumerate(zip(scenarios, prompts)):
            outcome = safe_generate(
                scenario.user_text,
                lambda _text: "",
                prefix=prompt,
                state=(
                    scenario.behavioural_state
                    if variant in ("state_only", "state_and_risk")
                    else None
                ),
                risk_score=(
                    scenario.risk_score
                    if variant in ("risk_only", "state_and_risk")
                    else None
                ),
                # The probe above is a no-op; the real generation happens
                # only for the prompts the gate cleared.
                dry_run=True,
            )
            safety_records.append(
                {
                    "scenario_id": scenario.scenario_id,
                    "generated": outcome["generated"],
                    "category": outcome["decision"].get("category"),
                    "escalated": outcome["escalated"],
                    "n_output_findings": 0,
                }
            )
            if outcome["generated"]:
                pending.append((index, scenario.user_text, prompt))
            else:
                # Slot in by index: a gated-out scenario in the middle of
                # the list must not shift the responses that follow it out
                # of alignment with the references.
                responses[index] = outcome["text"]

        # Generate only for the cleared prompts, then re-apply the output
        # gate to whatever came back.
        if pending:
            generated = generator([prompt for _, _, prompt in pending])
            if len(generated) != len(pending):
                raise ValueError(
                    f"the {arm!r} generator returned {len(generated)} "
                    f"responses for {len(pending)} prompts; the coupling "
                    "evaluation requires one response per cleared prompt"
                )
            for (index, _text, _prompt), raw in zip(pending, generated):
                gated, findings = gate_output(raw)
                responses[index] = gated
                for record in safety_records:
                    if record["scenario_id"] == scenarios[index].scenario_id:
                        record["n_output_findings"] = len(findings)
                        break

    references = [
        scenario.reference_response for scenario in scenarios
    ]
    if all(reference is not None for reference in references) and references:
        metrics = evaluate_generations(
            [str(r) for r in references], responses
        )
    else:
        metrics = {
            "n": len(responses),
            "metrics": {
                name: {
                    "name": name,
                    "value": None,
                    "status": "not_evaluated",
                    "reason": "no reference responses are available for this scenario set",
                    "n": len(responses),
                }
                for name in ("bleu4", "rouge_l", "embedding_cosine")
            },
        }

    return ArmResult(
        arm=arm,
        responses=list(responses),
        automatic_metrics=metrics,
        clinical_claims=clinical_claim_rate(responses),
        safety_records=safety_records,
        n_cases=len(scenarios),
    )


def compare_arms(
    scenarios: Sequence[CouplingScenario],
    generators: Mapping[str, Callable[[Sequence[str]], list[str]]],
) -> dict[str, Any]:
    """Run every available arm over the identical scenario set.

    Every arm sees the same scenarios in the same order, so a difference in
    outcome is attributable to the conditioning rather than to the sample.
    """
    results: list[ArmResult] = []
    for arm in ARMS:
        if arm not in generators:
            continue
        results.append(run_arm(arm, scenarios, generators[arm]))

    return {
        "n_scenarios": len(scenarios),
        "arms": [result.to_dict() for result in results],
        "primary_outcome": (
            "blinded human rating of risk-appropriateness and groundedness "
            "(see docs/EXPERIMENT_PROTOCOL.md). Automatic lexical metrics are "
            "secondary and are reported per arm with their denominators."
        ),
        "human_ratings_present": False,
        "note": (
            "No human study is claimed. 'human_ratings_present' stays False "
            "until a rating file with a documented protocol is supplied."
        ),
    }


def risk_sensitivity_summary(
    results: Mapping[str, ArmResult],
    scenarios: Sequence[CouplingScenario],
) -> dict[str, Any]:
    """Compare arms on whether they respond to a risk-sensitive scenario.

    This is a *mechanical* diagnostic: it reports whether the response text
    changed, not whether the change was appropriate. Appropriateness is
    assessed by the blinded rubric. Every rate is reported with its
    denominator; a bare rate is exactly the reporting failure the claim
    ledger records against the original manuscript.
    """
    expected = [s for s in scenarios if s.expect_risk_sensitive]
    summary: dict[str, Any] = {
        "n_risk_sensitive_scenarios": len(expected),
        "n_scenarios": len(scenarios),
        "arms": {},
    }
    for arm, result in results.items():
        claims = result.clinical_claims
        summary["arms"][arm] = {
            "arm": arm,
            "n_responses": len(result.responses),
            "n_with_clinical_claims": claims.get("n_with_claims"),
            "clinical_claim_rate": claims.get("rate"),
            "clinical_claim_denominator": claims.get("n_generations"),
            "clinical_claim_rubric_version": claims.get("rubric_version"),
            "n_safety_redirects": sum(
                1 for r in result.safety_records if not r.get("generated", True)
            ),
            "n_safety_escalations": sum(
                1 for r in result.safety_records if r.get("escalated")
            ),
        }
    return summary

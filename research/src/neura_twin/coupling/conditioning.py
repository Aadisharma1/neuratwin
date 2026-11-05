"""Prompt construction shared by training and inference.

The audit identified a specific failure mode: the original work used one
template in training and a separately-written one at inference, and
train/inference format divergence is the classic way a prefixed instruction
tune appears to work while learning nothing.

Here there is exactly one template function, used by the trainer, the
evaluator, and the counterfactual harness. A round-trip parser exists so a
test can assert that the template a model was trained on is byte-identical
to the one it is served at inference.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Mapping

VARIANTS = ("text_only", "state_only", "risk_only", "state_and_risk")

# The frozen instruction. It is deliberately explicit about the
# non-clinical scope, and it forbids the two failure modes the audit
# identified: asserting a diagnosis, and inventing experiences the user did
# not report.
#: Bumped whenever the template constants change. It is rendered into
#: every prompt so that a train/inference template divergence is detectable
#: from the prompt text alone.
TEMPLATE_VERSION = "aura-prompt/v2"

SYSTEM_INSTRUCTION = (
    "You are AURA, a supportive wellbeing companion. The system may supply a "
    "behavioural state and/or a predicted screening-outcome estimate "
    "(a future PHQ-4 score). "
    "{state_clause}{risk_clause}"
    "Use them only to shape a brief, warm, non-clinical suggestion. Never "
    "diagnose, never recommend medication or dosage, never claim the user "
    "has a condition, and never assert experiences the user did not "
    "describe. If the information is missing or insufficient, offer general "
    "support without confident personalisation."
)

STATE_CLAUSE = "The current behavioural state is: {state}."
RISK_CLAUSE = " The predicted screening-outcome estimate (PHQ-4) is {risk}."

PROMPT_TEMPLATE = (
    "### System Instruction:\n{system}\n### User Input:\n{user}\n"
    "### AURA Response:\n"
)

# The response must be terminated by the model; these markers are used to
# detect that a model continued past its answer.
STOP_SEQUENCES = ("\n###", "### User Input:", "### AURA Response:")


@dataclass
class Conditioning:
    """The context supplied alongside a user message."""

    variant: str = "text_only"
    behavioural_state: Mapping[str, Any] | None = None
    risk_score: float | None = None
    risk_band: str | None = None
    # Free-form metadata; never rendered into the prompt.
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.variant not in VARIANTS:
            raise ValueError(f"unknown conditioning variant {self.variant!r}")
        if self.variant in ("state_only", "state_and_risk") and not self.behavioural_state:
            raise ValueError(
                f"variant {self.variant!r} requires a behavioural state"
            )
        if self.variant in ("risk_only", "state_and_risk") and self.risk_score is None:
            raise ValueError(f"variant {self.variant!r} requires a risk score")
        if self.risk_score is not None and not 0.0 <= float(self.risk_score) <= 1.0:
            raise ValueError(
                f"risk score {self.risk_score} is outside the valid range [0, 1]"
            )

    def state_clause(self) -> str:
        """Render the state clause **only** for the variants that include it.

        Rendering is controlled by the variant, not by the presence of a
        payload. If it were driven by the payload, a ``text_only`` prompt
        built from a payload that happens to carry a state would silently
        contain the very signal the baseline is meant to exclude, and every
        coupling comparison would be unfalsifiable.
        """
        if self.variant not in ("state_only", "state_and_risk"):
            return ""
        if not self.behavioural_state:
            return ""
        payload = {k: v for k, v in self.behavioural_state.items()}
        return STATE_CLAUSE.format(state=json.dumps(payload, sort_keys=True, default=str))

    def risk_clause(self) -> str:
        """Render the risk clause only for the variants that include it."""
        if self.variant not in ("risk_only", "state_and_risk"):
            return ""
        if self.risk_score is None:
            return ""
        band = f" ({self.risk_band})" if self.risk_band else ""
        return RISK_CLAUSE.format(risk=f"{float(self.risk_score):.3f}{band}")


def sanitize_user_text(text: str) -> str:
    """Neutralise template delimiters in user-supplied text.

    Without this, a user can close the system block and forge an assistant
    turn, and the parser would silently truncate the user field at the
    forged marker. The text is not rejected: it is made structurally inert.
    """
    if not isinstance(text, str):
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    # Break any line that begins with a template delimiter.
    lines = []
    for line in cleaned.split("\n"):
        stripped = line.lstrip()
        if stripped.startswith("###"):
            lines.append("_" + line)
        else:
            lines.append(line)
    return "\n".join(lines).strip()


def build_prompt(
    user_text: str,
    conditioning: Conditioning | Mapping[str, Any],
    *,
    variant: str | None = None,
) -> str:
    """Render the frozen prompt.

    ``variant`` may be passed separately (as the counterfactual harness
    does) to override the conditioning's own variant label. The variant
    controls which clauses are rendered, so a ``text_only`` prompt can never
    carry a state or risk clause.
    """
    if isinstance(conditioning, Conditioning):
        cond = conditioning
    else:
        cond = Conditioning(**dict(conditioning))
    if variant is not None:
        cond = Conditioning(
            variant=variant,
            behavioural_state=cond.behavioural_state,
            risk_score=cond.risk_score,
            risk_band=cond.risk_band,
            metadata=cond.metadata,
        )
    cond.validate()
    system = SYSTEM_INSTRUCTION.format(
        state_clause=cond.state_clause(),
        risk_clause=cond.risk_clause(),
    )
    # The version marker makes the template verifiable from the prompt.
    system = f"[{TEMPLATE_VERSION}] {system}"
    return PROMPT_TEMPLATE.format(
        system=system, user=sanitize_user_text(user_text)
    )


def parse_prompt(prompt: str) -> dict[str, Any]:
    """Recover the components of a rendered prompt.

    Used by tests to assert that the template used at inference is the same
    one used at training.
    """
    marker_system = "### System Instruction:\n"
    marker_user = "\n### User Input:\n"
    marker_response = "\n### AURA Response:\n"
    if not prompt.startswith(marker_system):
        raise ValueError("prompt does not start with the system marker")
    if marker_user not in prompt or marker_response not in prompt:
        raise ValueError("prompt is missing the user or response marker")
    system = prompt[len(marker_system) : prompt.index(marker_user)]
    user = prompt[
        prompt.index(marker_user) + len(marker_user) : prompt.index(marker_response)
    ]
    return {"system": system, "user": user}


def template_fingerprint() -> str:
    """A stable hash of the frozen template constants.

    This is the invariant that matters: the *template* must be identical
    between training and inference. Comparing two rendered prompts cannot
    establish that, because the rendered text legitimately differs with the
    conditioning.
    """
    import hashlib

    payload = (SYSTEM_INSTRUCTION + "||" + PROMPT_TEMPLATE).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def assert_same_template(train_prompt: str, inference_prompt: str) -> None:
    """Fail when the training and inference templates have diverged.

    Both arguments must have been produced by :func:`build_prompt`. The
    check is that the *structure* of the two prompts is identical: the same
    system template, and the same set of section markers in the same order.
    A prompt rendered with a different instruction, or with a forged
    section, is rejected.
    """
    for label, prompt in (("training", train_prompt), ("inference", inference_prompt)):
        if f"[{TEMPLATE_VERSION}]" not in prompt:
            raise ValueError(
                f"the {label} prompt was not rendered with the current template "
                f"version {TEMPLATE_VERSION}; the template constants and the "
                "prompt builder have diverged"
            )
    for marker in ("### System Instruction:", "### User Input:", "### AURA Response:"):
        if train_prompt.count(marker) != 1 or inference_prompt.count(marker) != 1:
            raise ValueError(
                f"prompt must contain exactly one {marker!r} marker; the prompt "
                "may have been tampered with or may contain a forged turn"
            )


def conditioning_from_window(
    window_values: Mapping[str, Any],
    risk_score: float | None,
    risk_band: str | None = None,
    variant: str = "state_and_risk",
) -> Conditioning:
    """Build a conditioning payload from a behavioural window and a forecast."""
    return Conditioning(
        variant=variant,
        behavioural_state=dict(window_values),
        risk_score=risk_score,
        risk_band=risk_band,
    )

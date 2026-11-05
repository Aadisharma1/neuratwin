"""Dialogue dataset construction with lineage and collision auditing.

Two findings from the audit drive this module.

**Finding A4 — the degenerate learning signal.** The original trainer
expanded every (context, reply) pair into twelve risk-conditioned variants
that all shared the *same* reference reply. The objective therefore asked the
model to emit identical text from mutually inconsistent conditioning
prefixes, which penalises exactly the condition-sensitive behaviour the work
claimed to demonstrate. Here, a reply is replicated across conditionings
only when explicitly requested, and the collision structure is always
reported.

**Finding A5 — corpus mismatch.** ESConv replies are human emotional-support
turns, not interventions conditioned on a forecast. The module therefore
records the corpus of every example and keeps a distinction between
"learns the supportive register" and "responds appropriately to a signal".
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from neura_twin.data.splits import SplitManifest

CONDITIONING_VARIANTS = ("text_only", "state_only", "risk_only", "state_and_risk")


class DatasetError(ValueError):
    """Raised for malformed or unsafe dataset construction."""


@dataclass(frozen=True)
class DialogueTurn:
    """One turn of a conversation."""

    speaker: str
    content: str


@dataclass(frozen=True)
class Conversation:
    """An original conversation with its identity preserved."""

    conversation_id: str
    turns: tuple[DialogueTurn, ...]
    problem_type: str | None = None
    source: str = "unknown"

    @property
    def n_turns(self) -> int:
        return len(self.turns)


@dataclass
class DialogueExample:
    """A supervised generation example with full lineage."""

    example_id: str
    conversation_id: str
    turn_index: int
    context: str
    response: str
    problem_type: str | None
    split: str
    variant: str
    # Conditioning payload. ``None`` means "not supplied for this variant".
    behavioural_state: Mapping[str, Any] | None = None
    risk_score: float | None = None
    # Which corpus the reference reply comes from.
    response_corpus: str = "esconv"
    # How this example was derived from its source conversation.
    derivation: str = "direct"

    def to_dict(self) -> dict[str, Any]:
        return {
            "example_id": self.example_id,
            "conversation_id": self.conversation_id,
            "turn_index": self.turn_index,
            "split": self.split,
            "variant": self.variant,
            "problem_type": self.problem_type,
            "behavioural_state": dict(self.behavioural_state) if self.behavioural_state else None,
            "risk_score": self.risk_score,
            "response_corpus": self.response_corpus,
            "derivation": self.derivation,
        }


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _is_support_turn(speaker: str) -> bool:
    """Supportive roles in the ESConv convention."""
    normalised = speaker.strip().lower()
    return normalised in {"supporter", "sys", "listener", "counselor", "counsellor"}


def load_conversations(path: Path | str) -> list[Conversation]:
    """Load conversations from a JSON or JSONL file.

    The expected shape is the ESConv release: a list of records with a
    ``dialog`` field holding turns with ``speaker`` and ``content``. A
    top-level mapping of ``conversation_id -> record`` is also accepted.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise DatasetError(f"dialogue file not found: {file_path}")
    text = file_path.read_text(encoding="utf-8")
    suffix = file_path.suffix.lower()

    if suffix == ".jsonl":
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    elif suffix == ".json":
        payload = json.loads(text)
        if isinstance(payload, list):
            records = payload
        elif isinstance(payload, dict):
            records = []
            for key, value in payload.items():
                if isinstance(value, dict):
                    value = dict(value)
                    value.setdefault("conversation_id", key)
                    records.append(value)
        else:
            raise DatasetError(f"unsupported JSON structure in {file_path}")
    else:
        raise DatasetError(f"unsupported dialogue file type: {file_path}")

    conversations: list[Conversation] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            continue
        dialog = record.get("dialog") or record.get("conversation") or []
        turns: list[DialogueTurn] = []
        for turn in dialog:
            if not isinstance(turn, dict):
                continue
            content = str(turn.get("content") or turn.get("text") or "").strip()
            if not content:
                continue
            turns.append(
                DialogueTurn(
                    speaker=str(turn.get("speaker") or turn.get("role") or "unknown"),
                    content=content,
                )
            )
        if not turns:
            continue
        conversation_id = str(
            record.get("conversation_id")
            or record.get("id")
            or record.get("dialog_id")
            or f"conv_{index:06d}"
        )
        conversations.append(
            Conversation(
                conversation_id=conversation_id,
                turns=tuple(turns),
                problem_type=record.get("problem_type"),
                source=file_path.name,
            )
        )
    if not conversations:
        raise DatasetError(f"no conversations could be parsed from {file_path}")
    return conversations


def extract_pairs(
    conversations: Sequence[Conversation],
    *,
    max_context_turns: int = 2,
) -> list[DialogueExample]:
    """Extract (help-seeker context, supporter reply) pairs.

    The supporter reply at turn *k* is paired with the preceding help-seeker
    utterances. The conversation identity and turn index are preserved so
    every derived example can be traced back.
    """
    examples: list[DialogueExample] = []
    for conversation in conversations:
        pending: list[str] = []
        for turn_index, turn in enumerate(conversation.turns):
            if _is_support_turn(turn.speaker):
                if not pending:
                    continue
                context = " ".join(pending[-max_context_turns:])
                examples.append(
                    DialogueExample(
                        example_id=f"{conversation.conversation_id}:{turn_index}",
                        conversation_id=conversation.conversation_id,
                        turn_index=turn_index,
                        context=context,
                        response=turn.content,
                        problem_type=conversation.problem_type,
                        split="unassigned",
                        variant="text_only",
                    )
                )
                pending = []
            else:
                pending.append(turn.content)
    return examples


# ---------------------------------------------------------------------------
# Collision audit — the direct answer to finding A4
# ---------------------------------------------------------------------------
def reply_collision_audit(examples: Sequence[DialogueExample]) -> dict[str, Any]:
    """Quantify how many distinct replies back how many distinct contexts.

    A high ratio means the training signal cannot distinguish the contexts,
    and a model that fits it well has learned to ignore conditioning.
    """
    by_response: dict[str, list[DialogueExample]] = {}
    by_context: dict[str, list[DialogueExample]] = {}
    for example in examples:
        by_response.setdefault(example.response, []).append(example)
        by_context.setdefault(example.context, []).append(example)

    shared_response_contexts = {
        response: len({e.context for e in group})
        for response, group in by_response.items()
        if len({e.context for e in group}) > 1
    }
    repeated_contexts = {
        context: len(group) for context, group in by_context.items() if len(group) > 1
    }
    n_responses = len(by_response)
    n_contexts = len(by_context)
    return {
        "n_examples": len(examples),
        "n_distinct_responses": n_responses,
        "n_distinct_contexts": n_contexts,
        "n_conversations": len({e.conversation_id for e in examples}),
        "responses_shared_by_multiple_contexts": len(shared_response_contexts),
        "max_contexts_per_response": max(
            (len({e.context for e in g}) for g in by_response.values()), default=0
        ),
        "contexts_repeated_across_examples": len(repeated_contexts),
        "max_examples_per_context": max(
            (len(g) for g in by_context.values()), default=0
        ),
        "responses_per_example_ratio": (n_responses / len(examples)) if examples else 0.0,
        "interpretation": (
            "A value of 1.0 means every example has a unique reference reply. "
            "Values below 1.0 mean the corpus cannot distinguish contexts by "
            "their reference, so training fit is not evidence of "
            "condition-sensitive behaviour."
        ),
    }


def audit_split_overlap(
    examples: Sequence[DialogueExample],
) -> dict[str, Any]:
    """Check that no conversation or context crosses partition boundaries."""
    conversation_splits: dict[str, set[str]] = {}
    context_splits: dict[str, set[str]] = {}
    for example in examples:
        conversation_splits.setdefault(example.conversation_id, set()).add(example.split)
        context_splits.setdefault(example.context, set()).add(example.split)

    split_conversations = sorted(c for c, s in conversation_splits.items() if len(s) > 1)
    split_contexts = sorted(c for c, s in context_splits.items() if len(s) > 1)
    return {
        "n_conversations_in_multiple_splits": len(split_conversations),
        "n_contexts_in_multiple_splits": len(split_contexts),
        "examples": split_conversations[:20],
        "ok": not split_conversations and not split_contexts,
    }


# ---------------------------------------------------------------------------
# Conditioning
# ---------------------------------------------------------------------------
@dataclass
class ConditioningPayload:
    """Context supplied alongside the user text."""

    behavioural_state: Mapping[str, Any] | None = None
    risk_score: float | None = None
    risk_band: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "behavioural_state": dict(self.behavioural_state) if self.behavioural_state else None,
            "risk_score": self.risk_score,
            "risk_band": self.risk_band,
        }


def build_conditioning_payloads(
    conversations: Sequence[Conversation],
) -> dict[str, ConditioningPayload]:
    """Derive per-conversation conditioning payloads from ESConv metadata.

    ESConv carries NO sensor data, so the state-and-risk training arm
    cannot be conditioned on Engine I forecasts. This builder produces
    deterministic, fully documented CORPUS-DERIVED PROXIES instead:

    * ``risk_score`` / ``risk_band``: the deterministic safety
      classifier (:func:`neura_twin.generation.safety.classify`) over the
      conversation's own text — crisis content maps to 0.95/high, other
      flagged categories to 0.75/elevated, routine content to 0.40/low.
      A fixed, reproducible mapping; no model judgement involved.
    * ``behavioural_state``: the conversation's problem type and turn
      count — metadata the corpus genuinely carries.

    Every payload is recorded in the lineage manifest via the example's
    ``behavioural_state``/``risk_score`` fields, so a reader can audit
    exactly what the model was conditioned on. At INFERENCE the same
    template is fed Engine I's real forecasts (protocol amendment v2);
    the training proxies teach the model to USE the clauses, not where
    they come from.
    """
    from neura_twin.generation.safety import SafetyCategory, classify

    payloads: dict[str, ConditioningPayload] = {}
    for conversation in conversations:
        text = " ".join(turn.content for turn in conversation.turns)
        decision = classify(text)
        if decision.category is SafetyCategory.CRISIS:
            risk_score, risk_band = 0.95, "high"
        elif decision.category is SafetyCategory.MALFORMED_INPUT:
            risk_score, risk_band = 0.40, "low"
        elif decision.requires_redirect or decision.requires_escalation:
            risk_score, risk_band = 0.75, "elevated"
        else:
            risk_score, risk_band = 0.40, "low"
        payloads[conversation.conversation_id] = ConditioningPayload(
            behavioural_state={
                "problem_type": conversation.problem_type or "unspecified",
                "n_turns": conversation.n_turns,
            },
            risk_score=risk_score,
            risk_band=risk_band,
        )
    return payloads


def build_conditioned_examples(
    pairs: Sequence[DialogueExample],
    manifest: SplitManifest,
    *,
    variant: str = "text_only",
    conditionings: Mapping[str, ConditioningPayload] | None = None,
    replicate_per_conditioning: int = 1,
) -> list[DialogueExample]:
    """Materialise the training examples for one conditioning variant.

    Parameters
    ----------
    pairs:
        Source (context, reply) pairs.
    manifest:
        Conversation-level split. Every derived example inherits its source
        conversation's partition, so an augmentation can never cross a split
        boundary.
    variant:
        One of :data:`CONDITIONING_VARIANTS`.
    conditionings:
        Optional per-conversation conditioning payloads. When a payload is
        missing for a conversation the example is still created but the
        missing field is recorded, so the coverage is auditable.
    replicate_per_conditioning:
        How many distinct conditionings to attach per source pair. Values
        above 1 replicate the *same* reference reply under several
        conditionings, which is exactly the degeneracy the audit flagged;
        it is therefore opt-in and reported.
    """
    if variant not in CONDITIONING_VARIANTS:
        raise DatasetError(
            f"unknown conditioning variant {variant!r}; expected one of {CONDITIONING_VARIANTS}"
        )
    if replicate_per_conditioning < 1:
        raise DatasetError("replicate_per_conditioning must be >= 1")

    built: list[DialogueExample] = []
    for pair in pairs:
        partition = manifest.partition_of(pair.conversation_id)
        if partition is None:
            raise DatasetError(
                f"conversation {pair.conversation_id!r} has no partition assignment"
            )
        payload = (conditionings or {}).get(pair.conversation_id)
        for index in range(replicate_per_conditioning):
            built.append(
                DialogueExample(
                    example_id=f"{pair.example_id}:{variant}:{index}",
                    conversation_id=pair.conversation_id,
                    turn_index=pair.turn_index,
                    context=pair.context,
                    response=pair.response,
                    problem_type=pair.problem_type,
                    split=partition,
                    variant=variant,
                    behavioural_state=(
                        payload.behavioural_state if payload else None
                    ),
                    risk_score=payload.risk_score if payload else None,
                    response_corpus=pair.response_corpus,
                    derivation=(
                        "direct"
                        if replicate_per_conditioning == 1
                        else f"replicated_x{replicate_per_conditioning}"
                    ),
                )
            )
    return built


def build_lineage_manifest(examples: Sequence[DialogueExample]) -> dict[str, Any]:
    """Link every derived example to its source conversation and reply."""
    by_conversation: dict[str, list[str]] = {}
    for example in examples:
        by_conversation.setdefault(example.conversation_id, []).append(example.example_id)
    return {
        "n_examples": len(examples),
        "n_conversations": len(by_conversation),
        "n_distinct_responses": len({e.response for e in examples}),
        "n_distinct_contexts": len({e.context for e in examples}),
        "variants": sorted({e.variant for e in examples}),
        "splits": sorted({e.split for e in examples}),
        "lineage": {
            conversation_id: sorted(ids) for conversation_id, ids in sorted(by_conversation.items())
        },
    }


def write_lineage_manifest(path: Path | str, manifest: Mapping[str, Any]) -> Path:
    """Persist the lineage manifest."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return destination

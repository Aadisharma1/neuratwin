"""Batch collation for Engine II with response-only loss masking.

The single most important property of this module is that **the prompt is
never a training target**. The open review item (O-10) recorded that a
trainer built on stock HuggingFace labels would teach the model to emit the
system instruction, the behavioural state, and the risk score back to the
user — i.e. it would train the model to leak exactly the conditioning the
experiment is supposed to measure. Response-only masking removes that
failure mode at the source: the prompt tokens are present in ``input_ids``
(they are the context the model conditions on) but their labels are
``-100``, so they contribute nothing to the loss.

Two further properties are load-bearing for reproducibility:

* the prompt is truncated **from the left**, so the tail of the frozen
  template and the whole response always survive a length overflow. A
  right-truncation would silently delete the "### AURA Response:" marker
  and train the model on a different format than the one it is served at;
* the collator never touches the global RNG. It owns a dedicated
  ``torch.Generator`` that is re-seeded on every call, so a batch cannot
  depend on the order in which batches were assembled.

The masking rule is exposed as the pure function :func:`mask_prompt_labels`
so that it can be unit-tested without a tokenizer, and so that the rule
itself — rather than a particular implementation of it — is the thing the
tests pin down.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from neura_twin.utils.logging import get_logger

LOGGER = get_logger("generation.collator")

#: Label value that the cross-entropy loss ignores.
IGNORE_INDEX = -100


class CollatorError(ValueError):
    """Raised when a batch cannot be collated without changing its meaning."""


def mask_prompt_labels(prompt_len: int, total_len: int) -> list[int]:
    """Return the label pattern for one sequence.

    The first ``prompt_len`` positions are :data:`IGNORE_INDEX` (the prompt
    is context, not a target) and every remaining position carries its own
    index, which marks it as supervised. The function is deliberately free
    of tokenizer state: the masking rule is the scientific invariant, and
    it must be testable without loading a model.

    Raises
    ------
    CollatorError
        If the lengths are negative or the prompt is longer than the
        sequence, both of which would silently misalign the labels.
    """
    if prompt_len < 0:
        raise CollatorError(f"prompt_len must be >= 0, got {prompt_len}")
    if total_len < 0:
        raise CollatorError(f"total_len must be >= 0, got {total_len}")
    if prompt_len > total_len:
        raise CollatorError(
            f"prompt_len ({prompt_len}) cannot exceed total_len ({total_len})"
        )
    return [IGNORE_INDEX] * prompt_len + list(range(prompt_len, total_len))


class AuraPromptResponseCollator:
    """Collate ``(prompt, response)`` records into padded, masked tensors.

    Parameters
    ----------
    tokenizer:
        Any object exposing ``eos_token``/``eos_token_id`` and a callable
        interface ``tokenizer(text, add_special_tokens=...) -> {"input_ids": ...}``.
    max_len:
        Maximum sequence length. The *prompt* is truncated from the left to
        fit; the response is never truncated, because dropping target
        tokens (or the terminating EOS) would change the learning signal
        and silently shorten the reference reply.
    add_eos:
        Append the tokenizer's EOS to the response so the model learns to
        stop. The EOS carries a label, so the model is trained to emit it.
    prompt_add_special_tokens:
        Whether the tokenizer's own special tokens (typically a BOS) are
        prepended to the prompt. The response is always tokenized with
        ``add_special_tokens=False`` so a second BOS is not inserted at the
        prompt/response junction.
    padding_side:
        ``"right"`` (default) for training, ``"left"`` for generation-style
        batching. Padding is masked out of both the attention mask and the
        labels either way.
    pad_to_multiple_of:
        Optional padding granularity (useful to keep tensor shapes
        friendly to tensor cores).
    seed:
        Seed for the collator's dedicated generator.
    """

    def __init__(
        self,
        tokenizer: Any,
        max_len: int = 1024,
        *,
        add_eos: bool = True,
        prompt_add_special_tokens: bool = True,
        response_add_special_tokens: bool = False,
        padding_side: str = "right",
        pad_to_multiple_of: int | None = None,
        seed: int = 20261022,
    ) -> None:
        if max_len < 1:
            raise CollatorError(f"max_len must be >= 1, got {max_len}")
        if padding_side not in ("right", "left"):
            raise CollatorError(
                f"padding_side must be 'right' or 'left', got {padding_side!r}"
            )
        if pad_to_multiple_of is not None and pad_to_multiple_of < 1:
            raise CollatorError(
                f"pad_to_multiple_of must be >= 1, got {pad_to_multiple_of}"
            )

        eos_token = getattr(tokenizer, "eos_token", None)
        eos_token_id = getattr(tokenizer, "eos_token_id", None)
        if not eos_token or eos_token_id is None:
            raise CollatorError(
                "the tokenizer exposes no eos_token/eos_token_id. The response "
                "must be terminated by an explicit end-of-sequence token so the "
                "model learns to stop, and there is no safe padding fallback "
                "either. Choose a tokenizer that defines an EOS."
            )

        pad_token = getattr(tokenizer, "pad_token", None)
        pad_token_id = getattr(tokenizer, "pad_token_id", None)
        self.pad_token_fallback = pad_token is None or pad_token_id is None
        if self.pad_token_fallback:
            # A tokenizer without a pad token is common for causal LMs. The
            # EOS is the standard stand-in; padding is masked out of the
            # loss, so the choice cannot change the learning signal.
            self.pad_token_id = int(eos_token_id)
        else:
            self.pad_token_id = int(pad_token_id)

        self.tokenizer = tokenizer
        self.max_len = int(max_len)
        self.add_eos = bool(add_eos)
        self.prompt_add_special_tokens = bool(prompt_add_special_tokens)
        self.response_add_special_tokens = bool(response_add_special_tokens)
        self.padding_side = padding_side
        self.pad_to_multiple_of = pad_to_multiple_of
        self.seed = int(seed)
        self.eos_token_id = int(eos_token_id)

        # The collator owns its randomness. Re-seeding on every call is what
        # makes a batch independent of the order in which batches were
        # assembled.
        self.generator = torch.Generator()
        self.generator.manual_seed(self.seed)
        self.last_call_seed: int | None = None

        # Counters, so that a run can report how much data was truncated.
        self.n_prompts_truncated = 0
        self.n_sequences_over_length = 0
        # Metadata of the most recent batch, kept out of the tensors so the
        # returned mapping stays tensor-only.
        self.last_metadata: list[Mapping[str, Any]] = []

    # ------------------------------------------------------------------
    def _encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        """Tokenize one string into a flat list of ids."""
        encoded = self.tokenizer(text, add_special_tokens=add_special_tokens)
        # A BatchEncoding is a mapping; an exotic tokenizer object may not be.
        ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded.input_ids
        if len(ids) and isinstance(ids[0], (list, tuple)):
            # The tokenizer was handed a list of texts; take the first.
            ids = ids[0]
        return [int(token) for token in ids]

    def _encode_example(self, feature: Mapping[str, Any]) -> tuple[list[int], list[int]]:
        """Return ``(prompt_ids, response_ids)`` for one record."""
        if "prompt" not in feature or "response" not in feature:
            raise CollatorError(
                "each record must provide 'prompt' and 'response'; got keys "
                f"{sorted(feature)}"
            )
        prompt = feature["prompt"]
        response = feature["response"]
        if not isinstance(prompt, str) or not isinstance(response, str):
            raise CollatorError("'prompt' and 'response' must both be strings")

        prompt_ids = self._encode(
            prompt, add_special_tokens=self.prompt_add_special_tokens
        )
        response_ids = self._encode(
            response, add_special_tokens=self.response_add_special_tokens
        )
        if self.add_eos:
            response_ids = [*response_ids, self.eos_token_id]
        return prompt_ids, response_ids

    # ------------------------------------------------------------------
    def __call__(self, features: Sequence[Mapping[str, Any]]) -> dict[str, torch.Tensor]:
        """Collate a batch of records into padded tensors.

        Returns a mapping with ``input_ids``, ``attention_mask``, ``labels``
        and ``prompt_lengths``. ``prompt_lengths`` is diagnostic only: the
        trainer uses it to assert that the prompt really is masked, and it
        is never passed to the model.
        """
        if not features:
            raise CollatorError("cannot collate an empty batch")

        # Re-seed the dedicated generator on every call: a collated batch
        # must not depend on what the collator did before it.
        self.generator.manual_seed(self.seed)
        self.last_call_seed = int(
            torch.randint(0, 2**31 - 1, (1,), generator=self.generator).item()
        )

        input_rows: list[list[int]] = []
        label_rows: list[list[int]] = []
        prompt_lengths: list[int] = []
        self.last_metadata = []

        for feature in features:
            prompt_ids, response_ids = self._encode_example(feature)
            budget = self.max_len - len(response_ids)
            if budget < 0:
                # The response alone is longer than the budget. The response
                # is never truncated (that would drop supervised tokens and
                # the terminating EOS), so the prompt is dropped entirely and
                # the overflow is counted and reported by the trainer.
                self.n_sequences_over_length += 1
                prompt_ids = []
            elif len(prompt_ids) > budget:
                # Truncate from the LEFT: the tail of the frozen template and
                # the whole response must survive, because a truncated
                # prompt would change the format the model is served at.
                prompt_ids = prompt_ids[len(prompt_ids) - budget :]
                self.n_prompts_truncated += 1

            sequence = prompt_ids + response_ids
            pattern = mask_prompt_labels(len(prompt_ids), len(sequence))
            labels = [
                IGNORE_INDEX if position == IGNORE_INDEX else sequence[index]
                for index, position in enumerate(pattern)
            ]
            input_rows.append(sequence)
            label_rows.append(labels)
            prompt_lengths.append(len(prompt_ids))
            metadata = feature.get("metadata")
            self.last_metadata.append(dict(metadata) if isinstance(metadata, Mapping) else {})

        longest = max(len(row) for row in input_rows)
        if self.pad_to_multiple_of:
            longest = int(
                math.ceil(longest / self.pad_to_multiple_of) * self.pad_to_multiple_of
            )
        pad_id = self.pad_token_id
        n_pad = longest - min(len(row) for row in input_rows)

        input_ids = torch.full((len(input_rows), longest), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(input_rows), longest), dtype=torch.long)
        labels = torch.full((len(input_rows), longest), IGNORE_INDEX, dtype=torch.long)

        for index, (sequence, row_labels) in enumerate(
            zip(input_rows, label_rows, strict=True)
        ):
            length = len(sequence)
            if self.padding_side == "right":
                start, stop = 0, length
            else:
                start, stop = longest - length, longest
            input_ids[index, start:stop] = torch.tensor(sequence, dtype=torch.long)
            attention_mask[index, start:stop] = 1
            labels[index, start:stop] = torch.tensor(row_labels, dtype=torch.long)

        if n_pad and self.pad_token_fallback:
            LOGGER.debug(
                "padding %d positions with the eos token (the tokenizer has no "
                "pad token)",
                n_pad,
            )

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "prompt_lengths": torch.tensor(prompt_lengths, dtype=torch.long),
        }

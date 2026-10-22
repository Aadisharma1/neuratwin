"""Unit tests for the Engine II training path.

These tests never load weights and never touch the network. The model and
the tokenizer are tiny stand-ins, so what is exercised is the *logic*: the
response-only loss masking, the truncation rule, the padding rule, the
dependency gating, and the trainer's stopping and checkpointing behaviour.

The central scientific test is
:meth:`TestTrainer.test_loss_is_independent_of_the_prompt_tokens`: if the
prompt were scored by the loss, changing the prompt would change the loss.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from neura_twin.generation.collator import (
    IGNORE_INDEX,
    AuraPromptResponseCollator,
    mask_prompt_labels,
)
from neura_twin.generation.train import (
    EngineIITrainConfig,
    MissingDependencyError,
    QLoraTrainer,
    TrainingError,
    build_lora_config,
    build_training_records,
    masked_lm_loss,
    metric_direction,
    resolve_local_model_path,
    train_engine_ii,
)
from neura_twin.utils.checkpoints import inspect_checkpoint

# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class FakeTokenizer:
    """A whitespace tokenizer with a deterministic, inspectable vocabulary.

    It implements the part of the HuggingFace tokenizer interface the
    collator relies on: a callable that returns ``{"input_ids": [...]}`` and
    the special-token attributes.
    """

    def __init__(self, *, eos_token: str | None = "<eos>", pad_token: str | None = None,
                 bos_token: str | None = "<bos>") -> None:
        self.eos_token = eos_token
        self.pad_token = pad_token
        self.bos_token = bos_token
        self._vocab: dict[str, int] = {}
        self._next_id = 0
        for special in (bos_token, eos_token, pad_token):
            if special is not None:
                self._register(special)

    def _register(self, token: str) -> int:
        if token not in self._vocab:
            self._vocab[token] = self._next_id
            self._next_id += 1
        return self._vocab[token]

    def token_id(self, token: str) -> int:
        """The id of a token, registering it if it is new."""
        return self._register(token)

    @property
    def vocab_size(self) -> int:
        return self._next_id

    @property
    def eos_token_id(self) -> int | None:
        return self._vocab.get(self.eos_token) if self.eos_token else None

    @property
    def pad_token_id(self) -> int | None:
        return self._vocab.get(self.pad_token) if self.pad_token else None

    @property
    def bos_token_id(self) -> int | None:
        return self._vocab.get(self.bos_token) if self.bos_token else None

    def __call__(self, text: str, add_special_tokens: bool = True, **_: object) -> dict:
        ids = [self._register(token) for token in str(text).split()]
        if add_special_tokens and self.bos_token is not None:
            ids = [self.bos_token_id, *ids]
        return {"input_ids": ids}


class FakeModelConfig:
    """Minimal stand-in for a HuggingFace model configuration."""

    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.model_type = "fake_causal_lm"

    def to_dict(self) -> dict:
        return dict(vars(self))


class FakeCausalLM(torch.nn.Module):
    """A tiny stand-in for a causal language model.

    Three behaviours are selectable, because the tests need all three:

    ``input_dependent=True``
        The logits depend on the input token at the same position. This is
        the "the model reads the context" case.
    ``input_dependent=False``
        The logits do not depend on the input at all. The loss can then
        only change when the *labels* change, so a loss that moved when the
        prompt changed would prove that the prompt was scored.
    ``constant=True``
        The logits are constant and do not depend on the parameters, so the
        validation metric cannot improve between epochs (used for the
        early-stopping test).
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int = 8,
        input_dependent: bool = True,
        constant: bool = False,
        nan: bool = False,
    ) -> None:
        super().__init__()
        self.config = FakeModelConfig(vocab_size, hidden_size)
        self.input_dependent = input_dependent
        self.constant = constant
        self.nan = nan
        self.embed = torch.nn.Embedding(vocab_size, hidden_size)
        self.head = torch.nn.Linear(hidden_size, vocab_size)
        # The LoRA targets the trainer verifies against the architecture.
        self.q_proj = torch.nn.Linear(hidden_size, hidden_size)
        self.k_proj = torch.nn.Linear(hidden_size, hidden_size)
        self.v_proj = torch.nn.Linear(hidden_size, hidden_size)
        self.o_proj = torch.nn.Linear(hidden_size, hidden_size)
        self.context = torch.nn.Parameter(torch.zeros(hidden_size))
        self.offset = torch.nn.Parameter(torch.zeros(1))

    def forward(self, input_ids=None, attention_mask=None, **_: object):
        batch, length = input_ids.shape
        if self.constant:
            logits = self.offset.view(1, 1, 1).expand(batch, length, self.config.vocab_size)
        elif self.input_dependent:
            logits = self.head(self.embed(input_ids))
        else:
            hidden = self.context.view(1, 1, -1).expand(batch, length, -1)
            logits = self.head(hidden)
        if self.nan:
            logits = logits * float("nan")
        return SimpleNamespace(logits=logits)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _records(*pairs: tuple[str, str]) -> list[dict]:
    return [{"prompt": prompt, "response": response} for prompt, response in pairs]


def _tokenizer_for(records) -> FakeTokenizer:
    """Build a tokenizer whose vocabulary already covers the records."""
    tokenizer = FakeTokenizer()
    for record in records:
        tokenizer(record["prompt"])
        tokenizer(record["response"])
    return tokenizer


def _config(tmp_path: Path, **overrides) -> EngineIITrainConfig:
    settings = {
        "base_model_path": None,
        "epochs": 2,
        "per_device_batch_size": 2,
        "gradient_accumulation": 1,
        "learning_rate": 1e-3,
        "max_len": 64,
        "precision": "fp32",
        "load_in_4bit": False,
        "gradient_checkpointing": False,
        "patience": 2,
        "selection_metric": "val_loss",
        "output_dir": str(tmp_path),
        "log_every_steps": 1,
        "device": "cpu",
        "num_workers": 0,
    }
    settings.update(overrides)
    return EngineIITrainConfig(**settings)


def _trainer(tmp_path: Path, records, eval_records=None, **overrides) -> QLoraTrainer:
    """A trainer wired to a fake model and a fake tokenizer."""
    tokenizer = _tokenizer_for(list(records) + list(eval_records or []))
    model = FakeCausalLM(tokenizer.vocab_size)
    config = _config(tmp_path, **overrides)
    return QLoraTrainer(
        config,
        model=model,
        tokenizer=tokenizer,
        adapter_applier=lambda module, lora: module,
    )


# ---------------------------------------------------------------------------
# The masking rule
# ---------------------------------------------------------------------------


class TestMaskingRule:
    def test_mask_prompt_labels_marks_the_prompt_as_ignored(self):
        pattern = mask_prompt_labels(3, 6)
        assert pattern[:3] == [IGNORE_INDEX] * 3
        assert pattern[3:] == [3, 4, 5]

    def test_mask_prompt_labels_rejects_impossible_lengths(self):
        with pytest.raises(ValueError):
            mask_prompt_labels(-1, 4)
        with pytest.raises(ValueError):
            mask_prompt_labels(5, 4)

    def test_prompt_labels_are_ignored_and_response_labels_are_token_ids(self):
        tokenizer = FakeTokenizer()
        collator = AuraPromptResponseCollator(tokenizer, max_len=64)
        record = {"prompt": "alpha beta", "response": "gamma delta"}
        batch = collator([record])

        prompt_ids = tokenizer(record["prompt"], add_special_tokens=True)["input_ids"]
        response_ids = tokenizer(record["response"], add_special_tokens=False)["input_ids"]
        expected = prompt_ids + response_ids + [tokenizer.eos_token_id]

        assert batch["input_ids"][0].tolist() == expected
        labels = batch["labels"][0].tolist()
        assert labels[: len(prompt_ids)] == [IGNORE_INDEX] * len(prompt_ids)
        assert labels[len(prompt_ids) : -1] == response_ids

    def test_the_terminating_eos_carries_a_label(self):
        tokenizer = FakeTokenizer()
        collator = AuraPromptResponseCollator(tokenizer, max_len=64)
        batch = collator([{"prompt": "alpha", "response": "beta"}])
        labels = batch["labels"][0].tolist()
        assert labels[-1] == tokenizer.eos_token_id
        assert labels[-1] != IGNORE_INDEX

    def test_the_labels_do_not_depend_on_the_prompt(self):
        tokenizer = FakeTokenizer()
        collator = AuraPromptResponseCollator(tokenizer, max_len=64)
        first = collator([{"prompt": "alpha beta", "response": "gamma"}])
        second = collator([{"prompt": "epsilon zeta", "response": "gamma"}])
        assert first["labels"].tolist() == second["labels"].tolist()

    def test_metadata_is_accepted_and_kept_out_of_the_tensors(self):
        tokenizer = FakeTokenizer()
        collator = AuraPromptResponseCollator(tokenizer, max_len=64)
        batch = collator(
            [{"prompt": "alpha", "response": "beta", "metadata": {"example_id": "x"}}]
        )
        assert set(batch) == {"input_ids", "attention_mask", "labels", "prompt_lengths"}
        assert collator.last_metadata == [{"example_id": "x"}]


# ---------------------------------------------------------------------------
# Truncation
# ---------------------------------------------------------------------------


class TestTruncation:
    def test_left_truncation_preserves_the_response_and_the_template_tail(self):
        tokenizer = FakeTokenizer()
        collator = AuraPromptResponseCollator(tokenizer, max_len=16)
        prompt = " ".join(f"p{index}" for index in range(30)) + " ### AURA Response:"
        response = "r0 r1 r2 r3 r4"
        batch = collator([{"prompt": prompt, "response": response}])

        prompt_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
        response_ids = tokenizer(response, add_special_tokens=False)["input_ids"]
        response_ids = [*response_ids, tokenizer.eos_token_id]

        assert batch["input_ids"].shape[1] == 16
        # The whole response survives, including the terminating EOS.
        assert batch["input_ids"][0].tolist()[-len(response_ids) :] == response_ids
        # The prompt is truncated from the left, so the tail survives.
        assert batch["input_ids"][0].tolist()[: 16 - len(response_ids)] == prompt_ids[
            len(prompt_ids) - (16 - len(response_ids)) :
        ]
        assert collator.n_prompts_truncated == 1

    def test_the_response_is_never_truncated(self):
        tokenizer = FakeTokenizer()
        collator = AuraPromptResponseCollator(tokenizer, max_len=4)
        response = "r0 r1 r2 r3 r4 r5"
        batch = collator([{"prompt": "p0 p1", "response": response}])

        response_ids = tokenizer(response, add_special_tokens=False)["input_ids"]
        response_ids = [*response_ids, tokenizer.eos_token_id]
        # The sequence overflows the budget rather than losing target tokens.
        assert batch["input_ids"].shape[1] == len(response_ids)
        assert batch["input_ids"][0].tolist() == response_ids
        assert collator.n_sequences_over_length == 1

    def test_a_short_prompt_is_not_truncated(self):
        tokenizer = FakeTokenizer()
        collator = AuraPromptResponseCollator(tokenizer, max_len=64)
        batch = collator([{"prompt": "p0 p1", "response": "r0"}])
        assert collator.n_prompts_truncated == 0
        assert batch["prompt_lengths"].tolist() == [3]  # BOS + two prompt tokens


# ---------------------------------------------------------------------------
# Padding and determinism
# ---------------------------------------------------------------------------


class TestPaddingAndDeterminism:
    def test_padding_masks_the_labels_and_the_attention(self):
        tokenizer = FakeTokenizer()
        collator = AuraPromptResponseCollator(tokenizer, max_len=64)
        batch = collator(
            [
                {"prompt": "p0 p1 p2 p3", "response": "r0"},
                {"prompt": "p0", "response": "r1 r2 r3 r4 r5 r6"},
            ]
        )
        labels = batch["labels"]
        attention = batch["attention_mask"]
        shortest = min(attention.sum(dim=1).tolist())
        assert labels.shape == attention.shape
        assert torch.all(labels[attention == 0] == IGNORE_INDEX)
        assert torch.all(attention[0][:shortest] == 1)

    def test_batch_order_does_not_change_the_result(self):
        tokenizer = FakeTokenizer()
        collator_a = AuraPromptResponseCollator(tokenizer, max_len=64, seed=7)
        collator_b = AuraPromptResponseCollator(tokenizer, max_len=64, seed=7)
        first = _records(("alpha beta", "gamma"), ("delta", "epsilon zeta"))
        second = list(reversed(first))

        batch_a = collator_a(first)
        batch_b = collator_b(second)
        # Row i of one batch is row j of the other, with identical tensors.
        assert torch.equal(batch_a["input_ids"][0], batch_b["input_ids"][1])
        assert torch.equal(batch_a["labels"][0], batch_b["labels"][1])
        assert torch.equal(batch_a["attention_mask"][0], batch_b["attention_mask"][1])
        assert batch_a["input_ids"].shape == batch_b["input_ids"].shape

    def test_the_same_seed_gives_the_same_tensors(self):
        records = _records(("alpha beta", "gamma"), ("delta", "epsilon"))
        first = AuraPromptResponseCollator(_tokenizer_for(records), max_len=64, seed=11)
        second = AuraPromptResponseCollator(_tokenizer_for(records), max_len=64, seed=11)
        batch_a = first(records)
        batch_b = second(records)
        for key in ("input_ids", "attention_mask", "labels"):
            assert torch.equal(batch_a[key], batch_b[key])

    def test_the_collator_does_not_disturb_the_global_rng(self):
        tokenizer = FakeTokenizer()
        collator = AuraPromptResponseCollator(tokenizer, max_len=64)
        torch.manual_seed(1234)
        before = torch.random.get_rng_state().clone()
        collator([{"prompt": "alpha", "response": "beta"}])
        after = torch.random.get_rng_state()
        assert torch.equal(before, after)


# ---------------------------------------------------------------------------
# Tokenizer robustness
# ---------------------------------------------------------------------------


class TestTokenizerRobustness:
    def test_a_missing_pad_token_falls_back_to_the_eos(self):
        tokenizer = FakeTokenizer(pad_token=None)
        assert tokenizer.pad_token is None
        collator = AuraPromptResponseCollator(tokenizer, max_len=64)
        assert collator.pad_token_fallback is True
        assert collator.pad_token_id == tokenizer.eos_token_id

        batch = collator(
            [
                {"prompt": "p0 p1 p2", "response": "r0"},
                {"prompt": "p0", "response": "r1"},
            ]
        )
        # The padded positions of the shorter row use the eos id, and are
        # masked out of both the attention mask and the loss.
        assert batch["input_ids"][1, -1].item() == tokenizer.eos_token_id
        assert batch["labels"][1, -1].item() == IGNORE_INDEX
        assert batch["attention_mask"][1, -1].item() == 0

    def test_a_missing_eos_token_is_refused(self):
        tokenizer = FakeTokenizer(eos_token=None)
        with pytest.raises(ValueError) as exc:
            AuraPromptResponseCollator(tokenizer, max_len=64)
        assert "eos" in str(exc.value).lower()


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class TestTrainer:
    def test_the_trainer_runs_a_step_and_the_loss_is_finite(self, tmp_path):
        records = _records(("alpha beta", "gamma delta"), ("epsilon", "zeta"))
        eval_records = _records(("eta theta", "iota kappa"))
        trainer = _trainer(tmp_path, records, eval_records)
        result = trainer.train(records, eval_records, run_id="unit")

        assert result.steps > 0
        assert result.epochs
        for epoch in result.epochs:
            assert math.isfinite(epoch["train_loss"])
            assert math.isfinite(epoch["val_metrics"]["val_loss"])
        assert result.n_trainable_parameters > 0

    def test_the_loss_is_independent_of_the_prompt_tokens(self, tmp_path):
        """The prompt is context, never a target.

        The model used here produces logits that do not depend on the input,
        so the loss can only move if the *labels* move. Changing the prompt
        leaves the labels untouched, so the loss must not move either.
        """
        records_a = _records(("alpha beta", "gamma delta"))
        records_b = _records(("epsilon zeta", "gamma delta"))
        tokenizer = _tokenizer_for(records_a + records_b)
        model = FakeCausalLM(tokenizer.vocab_size, input_dependent=False)
        trainer = QLoraTrainer(
            _config(tmp_path),
            model=model,
            tokenizer=tokenizer,
            adapter_applier=lambda module, lora: module,
        )
        batch_a = trainer.build_collator()(records_a)
        batch_b = trainer.build_collator()(records_b)

        assert torch.equal(batch_a["labels"], batch_b["labels"])
        loss_a = float(trainer.compute_loss(batch_a).detach())
        loss_b = float(trainer.compute_loss(batch_b).detach())
        assert math.isfinite(loss_a)
        assert loss_a == pytest.approx(loss_b, abs=1e-6)

    def test_changing_a_prompt_token_does_not_change_the_loss(self, tmp_path):
        """A context-independent position may not influence the objective.

        With a position-wise model, changing a prompt token changes the
        logits at that position, which are only ever scored against a
        masked prompt label. The loss must therefore be unchanged.
        """
        base_records = [{"prompt": "alpha beta gamma", "response": "delta"}]
        altered_records = [{"prompt": "omega beta gamma", "response": "delta"}]
        tokenizer = _tokenizer_for(base_records + altered_records)
        model = FakeCausalLM(tokenizer.vocab_size, input_dependent=True)
        trainer = QLoraTrainer(
            _config(tmp_path),
            model=model,
            tokenizer=tokenizer,
            adapter_applier=lambda module, lora: module,
        )
        collator = trainer.build_collator()
        base = collator(base_records)
        altered = collator(altered_records)

        assert float(trainer.compute_loss(base).detach()) == pytest.approx(
            float(trainer.compute_loss(altered).detach()), abs=1e-6
        )

    def test_changing_the_response_does_change_the_loss(self, tmp_path):
        """Control for the test above: the response *is* scored."""
        base_records = [{"prompt": "alpha beta gamma", "response": "delta"}]
        altered_records = [{"prompt": "alpha beta gamma", "response": "epsilon"}]
        tokenizer = _tokenizer_for(base_records + altered_records)
        model = FakeCausalLM(tokenizer.vocab_size, input_dependent=True)
        trainer = QLoraTrainer(
            _config(tmp_path),
            model=model,
            tokenizer=tokenizer,
            adapter_applier=lambda module, lora: module,
        )
        collator = trainer.build_collator()
        base = collator(base_records)
        altered = collator(altered_records)
        assert float(trainer.compute_loss(base).detach()) != pytest.approx(
            float(trainer.compute_loss(altered).detach()), abs=1e-6
        )

    def test_masked_lm_loss_ignores_the_prompt_positions(self):
        logits = torch.zeros(1, 4, 5)
        labels = torch.tensor([[IGNORE_INDEX, IGNORE_INDEX, 2, 3]])
        loss = masked_lm_loss(logits, labels)
        assert math.isfinite(float(loss))
        # Every class has the same score, so the loss is log(vocab).
        assert float(loss) == pytest.approx(math.log(5), rel=1e-5)

    def test_masked_lm_loss_rejects_a_batch_without_supervised_tokens(self):
        logits = torch.zeros(1, 3, 4)
        labels = torch.full((1, 3), IGNORE_INDEX)
        with pytest.raises(TrainingError):
            masked_lm_loss(logits, labels)

    def test_a_non_finite_loss_stops_the_run(self, tmp_path):
        records = _records(("alpha beta", "gamma delta"))
        eval_records = _records(("eta theta", "iota kappa"))
        trainer = _trainer(tmp_path, records, eval_records)
        trainer.model.nan = True
        with pytest.raises(TrainingError) as exc:
            trainer.train(records, eval_records, run_id="unit")
        assert "non-finite" in str(exc.value).lower()

    def test_the_checkpoint_is_written_and_is_resumable(self, tmp_path):
        records = _records(("alpha beta", "gamma delta"), ("epsilon", "zeta"))
        eval_records = _records(("eta theta", "iota kappa"))
        trainer = _trainer(tmp_path, records, eval_records)
        result = trainer.train(records, eval_records, run_id="unit")

        assert result.best_checkpoint is not None
        info = inspect_checkpoint(result.best_checkpoint)
        assert info.resumable
        payload = torch.load(result.best_checkpoint, map_location="cpu", weights_only=False)
        # The checkpoint carries the architecture and the parameter counts.
        assert payload["model_config"]["model_type"] == "fake_causal_lm"
        assert payload["extra"]["trainable_parameters"] == result.n_trainable_parameters
        assert payload["extra"]["lora"]["target_modules"]

    def test_early_stopping_ends_the_run(self, tmp_path):
        records = _records(("alpha beta", "gamma delta"))
        eval_records = _records(("eta theta", "iota kappa"))
        tokenizer = _tokenizer_for(records + eval_records)
        # A constant model: the validation metric can never improve.
        model = FakeCausalLM(tokenizer.vocab_size, constant=True)
        trainer = QLoraTrainer(
            _config(tmp_path, epochs=5, patience=1),
            model=model,
            tokenizer=tokenizer,
            adapter_applier=lambda module, lora: module,
        )
        result = trainer.train(records, eval_records, run_id="unit")
        assert result.stopped_early is True
        assert "early stopping" in result.stop_reason
        assert len(result.epochs) == 2

    def test_the_trainer_refuses_unmasked_prompt_labels(self, tmp_path):
        records = _records(("alpha beta", "gamma delta"))
        trainer = _trainer(tmp_path, records)
        batch = trainer.build_collator()(records)
        # Forge a batch whose prompt carries labels.
        broken = dict(batch)
        broken["labels"] = batch["labels"].clone()
        broken["labels"][0, : int(batch["prompt_lengths"][0])] = 1
        with pytest.raises(TrainingError) as exc:
            trainer.assert_prompt_masked(broken)
        assert "masked" in str(exc.value).lower()

    def test_the_trainer_reports_how_much_data_was_truncated(self, tmp_path):
        long_prompt = " ".join(f"p{index}" for index in range(40))
        records = [{"prompt": long_prompt, "response": "r0"}]
        eval_records = [{"prompt": long_prompt, "response": "r1"}]
        trainer = _trainer(tmp_path, records, eval_records, max_len=16)
        result = trainer.train(records, eval_records, run_id="unit")
        report = result.config["truncation"]
        assert report["prompts_truncated_from_the_left"] > 0
        assert report["sequences_longer_than_max_len"] == 0

    def test_the_lora_targets_are_verified_against_the_architecture(self, tmp_path):
        model = FakeCausalLM(16)
        config = _config(tmp_path, lora_target_modules=("q_proj", "not_a_real_module"))
        with pytest.raises(TrainingError) as exc:
            build_lora_config(config, model)
        assert "not_a_real_module" in str(exc.value)

    def test_the_lora_targets_are_verified_before_the_adapter_is_attached(self, tmp_path):
        model = FakeCausalLM(16)
        config = _config(tmp_path, lora_target_modules=("not_a_real_module",))
        trainer = QLoraTrainer(
            config,
            model=model,
            tokenizer=FakeTokenizer(),
            adapter_applier=lambda module, lora: module,
        )
        with pytest.raises(TrainingError):
            trainer.ensure_model()


# ---------------------------------------------------------------------------
# Dependency and path gating
# ---------------------------------------------------------------------------


class TestDependencyGating:
    def test_a_remote_model_identifier_is_refused(self):
        config = EngineIITrainConfig(base_model_path="gpt2", load_in_4bit=False)
        trainer = QLoraTrainer(config)
        with pytest.raises(TrainingError) as exc:
            trainer.load_base_model()
        message = str(exc.value).lower()
        assert "remote" in message
        assert "local" in message

    def test_a_hub_style_identifier_is_refused(self):
        with pytest.raises(TrainingError) as exc:
            resolve_local_model_path("meta-llama/Llama-3.1-8B")
        assert "remote" in str(exc.value).lower()

    def test_a_missing_local_directory_is_refused(self, tmp_path):
        with pytest.raises(TrainingError):
            resolve_local_model_path(str(tmp_path / "nope"))

    def test_a_local_directory_is_accepted(self, tmp_path):
        assert resolve_local_model_path(str(tmp_path)) == tmp_path

    def test_missing_bitsandbytes_is_an_actionable_error(self):
        config = EngineIITrainConfig(
            base_model_path="gpt2", load_in_4bit=True, precision="bf16"
        )
        trainer = QLoraTrainer(config)
        if importlib.util.find_spec("bitsandbytes") is None:
            with pytest.raises(MissingDependencyError) as exc:
                trainer.build_quantization_config()
            message = str(exc.value)
            assert "bitsandbytes" in message
            assert "optional_llm.txt" in message
        else:
            quantization = trainer.build_quantization_config()
            assert quantization.load_in_4bit is True
            assert quantization.bnb_4bit_quant_type == "nf4"
            assert quantization.bnb_4bit_use_double_quant is True

    def test_an_unquantised_run_needs_no_bitsandbytes(self):
        config = EngineIITrainConfig(base_model_path="gpt2", load_in_4bit=False)
        trainer = QLoraTrainer(config)
        assert trainer.build_quantization_config() is None

    def test_the_module_imports_without_the_llm_stack(self):
        # Importing the module must not require transformers/peft/bitsandbytes.
        import neura_twin.generation.train as train_module

        assert train_module.EngineIITrainConfig is not None


# ---------------------------------------------------------------------------
# Configuration and the convenience entry point
# ---------------------------------------------------------------------------


class TestConfigAndEntryPoint:
    def test_the_selection_direction_is_explicit(self):
        assert metric_direction("val_loss") == "lower"
        assert metric_direction("val_token_accuracy") == "higher"
        with pytest.raises(ValueError):
            metric_direction("not_a_metric")

    def test_an_invalid_configuration_is_refused(self):
        with pytest.raises(TrainingError):
            EngineIITrainConfig(epochs=0).validate()
        with pytest.raises(TrainingError):
            EngineIITrainConfig(precision="int4").validate()
        with pytest.raises(TrainingError):
            EngineIITrainConfig(gradient_accumulation=0).validate()

    def test_the_configuration_is_serialisable(self):
        payload = EngineIITrainConfig().to_dict()
        assert payload["selection_metric"] == "val_loss"
        assert payload["selection_direction"] == "lower"
        assert payload["lora"]["target_modules"]

    def test_train_engine_ii_runs_a_whole_run(self, tmp_path):
        records = _records(("alpha beta", "gamma delta"), ("epsilon", "zeta"))
        eval_records = _records(("eta theta", "iota kappa"))
        tokenizer = _tokenizer_for(records + eval_records)
        model = FakeCausalLM(tokenizer.vocab_size)
        result = train_engine_ii(
            _config(tmp_path),
            records,
            eval_records,
            run_id="unit",
            model=model,
            tokenizer=tokenizer,
            adapter_applier=lambda module, lora: module,
        )
        assert result.steps > 0
        assert result.run_id == "unit"

    def test_the_training_prompt_uses_the_shared_template(self):
        """Train/serve parity: the prompt is rendered by the shared builder."""
        from neura_twin.coupling.conditioning import TEMPLATE_VERSION, parse_prompt
        from neura_twin.generation.dataset import DialogueExample

        example = DialogueExample(
            example_id="c1:0",
            conversation_id="c1",
            turn_index=0,
            context="I have not slept well",
            response="That sounds hard. A short walk might help.",
            problem_type=None,
            split="train",
            variant="text_only",
        )
        records = build_training_records([example], variant="text_only")
        prompt = records[0]["prompt"]
        assert TEMPLATE_VERSION in prompt
        parsed = parse_prompt(prompt)
        assert parsed["user"] == "I have not slept well"
        assert records[0]["response"] == example.response

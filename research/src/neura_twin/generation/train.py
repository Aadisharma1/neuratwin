"""Engine II training: LoRA/QLoRA fine-tuning of a local causal language model.

The trainer exists to close open review item **O-10**: Engine II had no
training path, so the conditional language-model objective had never been
implemented, and a trainer built on stock HuggingFace labels would have
trained the model to reproduce the system instruction, the behavioural
state, and the risk score instead of the supportive reply.

Design constraints, mirroring the Engine I loop:

* the loss is computed from the collator's **response-only** labels, so
  the prompt contributes exactly nothing to the objective;
* the base model is loaded from a **local directory only** — a remote
  repository identifier is refused, because a run whose weights cannot be
  pinned is not reproducible;
* the LoRA target modules are **verified against the real architecture**
  before the adapter is attached, using the shared verifier rather than a
  copy of it;
* checkpoints are written atomically and carry the trainable-parameter
  count and the model configuration, so a later run can tell *what* it is
  loading;
* the run is bounded by a wall-clock budget and an early-stopping rule,
  and a non-finite loss stops the run with an explicit error instead of
  silently poisoning the adapter;
* every dependency that is only needed for a *real* run (``transformers``,
  ``peft``, ``bitsandbytes``) is imported lazily, so this module imports
  and the trainer is testable with a tiny stand-in model on a machine with
  no weights and no CUDA.
"""

from __future__ import annotations

import contextlib
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from neura_twin.generation.collator import IGNORE_INDEX, AuraPromptResponseCollator
from neura_twin.generation.model import BackendUnavailable, LoraConfig, verify_target_modules
from neura_twin.utils.checkpoints import CheckpointInfo, save_checkpoint
from neura_twin.utils.logging import get_logger

LOGGER = get_logger("generation.train")

#: Metrics that may be used for checkpoint selection, and their direction.
#: The direction is explicit: guessing it would let a run select its
#: *worst* epoch, which is the failure mode this table exists to prevent.
SELECTION_METRIC_DIRECTIONS: dict[str, str] = {
    "val_loss": "lower",
    "val_perplexity": "lower",
    "val_token_accuracy": "higher",
}


class TrainingError(RuntimeError):
    """Raised when training cannot continue safely."""


class NonFiniteLossError(TrainingError):
    """Raised when the loss becomes NaN or Inf."""


class MissingDependencyError(BackendUnavailable, TrainingError):
    """Raised when an optional dependency needed for the requested path is absent.

    It inherits from :class:`~neura_twin.generation.model.BackendUnavailable`
    so that the existing "Engine II is not installed" handling in the
    project catches it too.
    """


def metric_direction(metric: str) -> str:
    """Return ``"lower"`` or ``"higher"`` — the direction that counts as better.

    Raises
    ------
    ValueError
        For an unknown metric. An unknown name would otherwise default to
        "higher is better" and silently select the wrong epoch.
    """
    name = str(metric).strip().lower()
    if name not in SELECTION_METRIC_DIRECTIONS:
        raise ValueError(
            f"unknown selection metric {metric!r}; expected one of "
            f"{sorted(SELECTION_METRIC_DIRECTIONS)}"
        )
    return SELECTION_METRIC_DIRECTIONS[name]


def resolve_local_model_path(identifier: str) -> Path:
    """Resolve a base-model identifier to an existing local directory.

    A bare name (``"gpt2"``) is a remote repository identifier and is
    refused outright: this project trains and serves from local weights so
    that every run is pinned to a directory that can be hashed. A name that
    *looks* like a path but does not exist is refused as well, because it is
    almost always a hub identifier that was written with an organisation
    prefix.
    """
    text = str(identifier).strip()
    if not text:
        raise TrainingError(
            "base_model_path is empty; provide a local directory containing the "
            "base model weights"
        )
    candidate = Path(text)
    if candidate.is_dir():
        return candidate
    if "/" not in text and "\\" not in text:
        raise TrainingError(
            f"{text!r} is a remote model identifier, not a local path. This "
            "project loads base models from a local directory only (no hub "
            "downloads), so that a run is pinned to weights that can be "
            "hashed. Point base_model_path at the local model directory."
        )
    raise TrainingError(
        f"the model path {text!r} does not exist locally. Remote model "
        "identifiers are not accepted; download the weights first and point "
        "base_model_path at the local directory."
    )


def masked_lm_loss(
    logits: Any, labels: Any, ignore_index: int = IGNORE_INDEX
) -> Any:
    """Causal language-modelling loss over the supervised positions only.

    The shift matches the standard causal-LM convention: the label at
    position *t* is scored against the logits at position *t-1*. Labels
    equal to ``ignore_index`` (the masked prompt) are excluded from both
    the numerator and the denominator, so the masked positions cannot
    influence the loss in any way.
    """
    import torch

    if logits.dim() != 3:
        raise TrainingError(
            f"expected logits of shape (batch, time, vocab), got {tuple(logits.shape)}"
        )
    shift_logits = logits[..., :-1, :].reshape(-1, logits.size(-1))
    shift_labels = labels[..., 1:].reshape(-1)
    if not bool((shift_labels != ignore_index).any()):
        raise TrainingError(
            "the batch contains no supervised tokens: every label is masked "
            "out, so the loss is undefined. Check that the collator is "
            "producing response labels."
        )
    return torch.nn.functional.cross_entropy(
        shift_logits.float(), shift_labels, ignore_index=ignore_index
    )


@dataclass
class EngineIITrainConfig:
    """Everything that defines one Engine II training run."""

    # Local directory holding the base model. Never a hub identifier.
    base_model_path: str | None = None
    epochs: int = 3
    per_device_batch_size: int = 1
    gradient_accumulation: int = 8
    learning_rate: float = 2e-4
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    max_len: int = 1024
    # LoRA / QLoRA adapter.
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    gradient_checkpointing: bool = True
    precision: str = "bf16"
    load_in_4bit: bool = True
    seed: int = 20261022
    # Hard wall-clock budget for the whole run.
    max_runtime_seconds: int = 43_200
    # Evaluations without an improvement before the run stops.
    patience: int = 2
    selection_metric: str = "val_loss"
    output_dir: str = "checkpoints/engine2"
    # Logging / bookkeeping.
    log_every_steps: int = 10
    checkpoint_every_steps: int = 0
    device: str = "auto"
    num_workers: int = 0
    warmup_ratio: float = 0.03
    # Verify on the first batch that the prompt really is masked out.
    verify_masking: bool = True

    def validate(self) -> None:
        """Fail fast on a configuration that cannot produce a valid run."""
        if self.epochs < 1:
            raise TrainingError(f"epochs must be >= 1, got {self.epochs}")
        if self.per_device_batch_size < 1:
            raise TrainingError(
                f"per_device_batch_size must be >= 1, got {self.per_device_batch_size}"
            )
        if self.gradient_accumulation < 1:
            raise TrainingError(
                f"gradient_accumulation must be >= 1, got {self.gradient_accumulation}"
            )
        if self.max_len < 8:
            raise TrainingError(f"max_len must be >= 8, got {self.max_len}")
        if self.precision not in ("fp16", "bf16", "fp32"):
            raise TrainingError(
                f"precision must be one of 'fp16', 'bf16', 'fp32'; got {self.precision!r}"
            )
        if self.patience < 0:
            raise TrainingError(f"patience must be >= 0, got {self.patience}")
        if self.lora_r < 1 or self.lora_alpha < 1:
            raise TrainingError("lora_r and lora_alpha must be >= 1")
        if not 0.0 <= self.warmup_ratio < 1.0:
            raise TrainingError(
                f"warmup_ratio must be in [0, 1), got {self.warmup_ratio}"
            )
        if self.learning_rate <= 0:
            raise TrainingError(
                f"learning_rate must be > 0, got {self.learning_rate}"
            )
        # Raises for an unknown metric rather than guessing the direction.
        metric_direction(self.selection_metric)

    @property
    def selection_direction(self) -> str:
        """``"lower"`` or ``"higher"`` — the direction that counts as better."""
        return metric_direction(self.selection_metric)

    def to_dict(self) -> dict[str, Any]:
        """A JSON-serialisable description of the run configuration."""
        return {
            "base_model_path": self.base_model_path,
            "epochs": self.epochs,
            "per_device_batch_size": self.per_device_batch_size,
            "gradient_accumulation": self.gradient_accumulation,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "grad_clip": self.grad_clip,
            "max_len": self.max_len,
            "lora": {
                "r": self.lora_r,
                "lora_alpha": self.lora_alpha,
                "lora_dropout": self.lora_dropout,
                "target_modules": list(self.lora_target_modules),
            },
            "gradient_checkpointing": self.gradient_checkpointing,
            "precision": self.precision,
            "load_in_4bit": self.load_in_4bit,
            "seed": self.seed,
            "max_runtime_seconds": self.max_runtime_seconds,
            "patience": self.patience,
            "selection_metric": self.selection_metric,
            "selection_direction": self.selection_direction,
            "output_dir": str(self.output_dir),
            "log_every_steps": self.log_every_steps,
            "checkpoint_every_steps": self.checkpoint_every_steps,
            "device": self.device,
            "num_workers": self.num_workers,
            "warmup_ratio": self.warmup_ratio,
            "verify_masking": self.verify_masking,
        }


@dataclass
class EngineIITrainResult:
    """Outcome of one Engine II training run."""

    run_id: str
    config: dict[str, Any] = field(default_factory=dict)
    n_train_samples: int = 0
    n_eval_samples: int = 0
    steps: int = 0
    epochs: list[dict[str, Any]] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)
    best_epoch: int = -1
    best_metric: float | None = None
    best_checkpoint: str | None = None
    adapter_path: str | None = None
    n_trainable_parameters: int = 0
    n_total_parameters: int = 0
    stopped_early: bool = False
    stop_reason: str = "completed"
    elapsed_seconds: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """A JSON-serialisable description of the run."""
        return {
            "run_id": self.run_id,
            "config": dict(self.config),
            "n_train_samples": self.n_train_samples,
            "n_eval_samples": self.n_eval_samples,
            "steps": self.steps,
            "epochs": list(self.epochs),
            "history": list(self.history),
            "best_epoch": self.best_epoch,
            "best_metric": self.best_metric,
            "best_checkpoint": self.best_checkpoint,
            "adapter_path": self.adapter_path,
            "n_trainable_parameters": self.n_trainable_parameters,
            "n_total_parameters": self.n_total_parameters,
            "stopped_early": self.stopped_early,
            "stop_reason": self.stop_reason,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "warnings": list(self.warnings),
        }


def build_lora_config(
    config: EngineIITrainConfig, model: Any
) -> tuple[LoraConfig, dict[str, Any]]:
    """Build the LoRA configuration and verify it against the real architecture.

    The verification is delegated to the shared
    :func:`~neura_twin.generation.model.verify_target_modules` so that the
    trainer and the evaluation backends cannot disagree about which module
    names an adapter was attached to.
    """
    lora = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=tuple(config.lora_target_modules),
    )
    report = verify_target_modules(model, lora)
    if not report["all_targets_present"]:
        raise TrainingError(
            f"LoRA target modules are missing from the architecture: "
            f"{report['targets_missing']}. Inspect the module names with "
            "`named_modules()` and set config.lora_target_modules accordingly."
        )
    return lora, report


class QLoraTrainer:
    """Train a local causal LM with a LoRA (optionally 4-bit) adapter.

    The model and the tokenizer can be injected, and the adapter can be
    attached by an injected callable. That separation is deliberate: it lets
    the whole training loop — masking, accumulation, checkpointing, the
    stopping rule — be exercised without weights, on a CPU, by a test with a
    tiny stand-in model.
    """

    def __init__(
        self,
        config: EngineIITrainConfig,
        *,
        model: Any | None = None,
        tokenizer: Any | None = None,
        model_loader: Callable[[EngineIITrainConfig], Any] | None = None,
        tokenizer_loader: Callable[[EngineIITrainConfig], Any] | None = None,
        adapter_applier: Callable[[Any, LoraConfig], Any] | None = None,
        device: str | None = None,
    ) -> None:
        config.validate()
        self.config = config
        self._model = model
        self._tokenizer = tokenizer
        self._model_loader = model_loader
        self._tokenizer_loader = tokenizer_loader
        self._adapter_applier = adapter_applier
        self._device_override = device
        self._device: Any = None
        self._adapter_applied = False
        self._optimizer: Any = None
        self._scheduler: Any = None
        self._masking_verified = False
        self._collators: list[AuraPromptResponseCollator] = []
        self.lora_config: LoraConfig | None = None
        self.lora_report: dict[str, Any] = {}
        self.n_trainable_parameters = 0
        self.n_total_parameters = 0

    # ------------------------------------------------------------------
    # Model / tokenizer
    # ------------------------------------------------------------------
    @property
    def model(self) -> Any:
        """The model, loaded and adapted if that has not happened yet."""
        if self._model is None:
            self.ensure_model()
        return self._model

    @property
    def tokenizer(self) -> Any:
        """The tokenizer, loaded if necessary."""
        if self._tokenizer is None:
            self._tokenizer = self.load_tokenizer()
        return self._tokenizer

    def resolve_device(self) -> str:
        """Resolve the configured device string to a concrete device."""
        import torch

        requested = self._device_override or self.config.device
        if requested != "auto":
            return requested
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _torch_device(self) -> Any:
        import torch

        if self._device is None:
            self._device = torch.device(self.resolve_device())
        return self._device

    def load_tokenizer(self) -> Any:
        """Load the tokenizer from the local model directory, offline."""
        if not self.config.base_model_path:
            raise TrainingError(
                "config.base_model_path is required to load a tokenizer"
            )
        model_path = resolve_local_model_path(self.config.base_model_path)
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise MissingDependencyError(
                "transformers is not installed, so Engine II cannot load a "
                "tokenizer. Install it with "
                "`pip install -r requirements/optional_llm.txt` (or the `llm` "
                "extra)."
            ) from exc
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                str(model_path), local_files_only=True, trust_remote_code=False
            )
        except Exception as exc:
            raise TrainingError(
                f"could not load the tokenizer from {model_path}: {exc}"
            ) from exc
        if getattr(tokenizer, "pad_token", None) is None:
            # The collator tolerates a missing pad token, but the model
            # needs a pad id for batched forward passes.
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer

    def build_quantization_config(self) -> Any | None:
        """Build the 4-bit quantization configuration, or ``None``.

        ``bitsandbytes`` is required *only* on this path: an
        unquantised fine-tune must work without it, and asking for 4-bit
        without it must fail with an actionable message rather than a
        silent fallback to full precision.
        """
        if not self.config.load_in_4bit:
            return None
        try:
            import bitsandbytes  # noqa: F401 - presence check only
        except Exception as exc:
            raise MissingDependencyError(
                "4-bit loading requires bitsandbytes, which is not available "
                f"({type(exc).__name__}: {exc}). Install it with "
                "`pip install -r requirements/optional_llm.txt` on a CUDA host, "
                "or set config.load_in_4bit=False to fine-tune the base model "
                "without quantisation (which needs substantially more memory)."
            ) from exc
        try:
            from transformers import BitsAndBytesConfig
        except ImportError as exc:
            raise MissingDependencyError(
                "transformers is not installed, so the 4-bit quantization "
                "configuration cannot be built. Install it with "
                "`pip install -r requirements/optional_llm.txt`."
            ) from exc
        from neura_twin.generation.model import patch_quantization_runtime

        patch_quantization_runtime()
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=self._compute_dtype(),
            bnb_4bit_use_double_quant=True,
        )

    def _compute_dtype(self) -> Any:
        import torch

        if self.config.precision == "bf16":
            return torch.bfloat16
        if self.config.precision == "fp16":
            return torch.float16
        return torch.float32

    def _parameter_dtype(self) -> Any:
        import torch

        if self.config.load_in_4bit:
            return self._compute_dtype()
        if self.config.precision == "fp32":
            return torch.float32
        return self._compute_dtype()

    def _dtype_kwargs(self, dtype: Any) -> dict[str, Any]:
        """Return the dtype keyword the installed transformers expects.

        transformers 5 renamed ``torch_dtype`` to ``dtype``; the older name
        still works but emits a deprecation warning.
        """
        try:
            import transformers

            major = int(str(transformers.__version__).split(".")[0])
        except Exception:  # pragma: no cover - defensive
            major = 5
        if major >= 5:
            return {"dtype": dtype}
        return {"torch_dtype": dtype}

    def load_base_model(self) -> Any:
        """Load the base causal LM from a local directory, offline."""
        if not self.config.base_model_path:
            raise TrainingError(
                "config.base_model_path is required; it must point at a local "
                "model directory"
            )
        model_path = resolve_local_model_path(self.config.base_model_path)
        try:
            from transformers import AutoModelForCausalLM
        except ImportError as exc:
            raise MissingDependencyError(
                "transformers is not installed, so Engine II cannot load a "
                "base model. Install it with "
                "`pip install -r requirements/optional_llm.txt` (or the `llm` "
                "extra)."
            ) from exc
        quantization = self.build_quantization_config()
        kwargs: dict[str, Any] = {
            "local_files_only": True,
            "trust_remote_code": False,
            "low_cpu_mem_usage": True,
        }
        kwargs.update(self._dtype_kwargs(self._parameter_dtype()))
        if quantization is not None:
            kwargs["quantization_config"] = quantization
            kwargs["device_map"] = "auto"
        try:
            return AutoModelForCausalLM.from_pretrained(str(model_path), **kwargs)
        except Exception as exc:
            raise TrainingError(
                f"could not load the base model from {model_path}: {exc}"
            ) from exc

    def _apply_adapter(self, model: Any, lora: LoraConfig) -> Any:
        """Attach the LoRA adapter to the base model."""
        if self._adapter_applier is not None:
            return self._adapter_applier(model, lora)
        try:
            from peft import LoraConfig as PeftLoraConfig
            from peft import get_peft_model
        except ImportError as exc:
            raise MissingDependencyError(
                "peft is not installed, so the LoRA adapter cannot be attached. "
                "Install it with `pip install -r requirements/optional_llm.txt`."
            ) from exc
        peft_config = PeftLoraConfig(
            r=lora.r,
            lora_alpha=lora.lora_alpha,
            lora_dropout=lora.lora_dropout,
            bias=lora.bias,
            target_modules=list(lora.target_modules),
            task_type="CAUSAL_LM",
        )
        try:
            return get_peft_model(model, peft_config)
        except Exception as exc:
            raise TrainingError(
                f"peft could not attach the LoRA adapter: {exc}"
            ) from exc

    def _enable_gradient_checkpointing(self) -> None:
        """Turn on gradient checkpointing with the non-reentrant implementation."""
        model = self._model
        if model is None or not hasattr(model, "gradient_checkpointing_enable"):
            LOGGER.warning(
                "the model does not support gradient checkpointing; continuing "
                "without it (activation memory will be higher)"
            )
            return
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            # Older transformers releases do not accept the kwargs mapping.
            model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            # Required so that the checkpointed blocks receive a gradient
            # when only the adapter parameters are trainable.
            model.enable_input_require_grads()
        if hasattr(model, "config"):
            # Caching and checkpointing are mutually exclusive.
            with contextlib.suppress(Exception):
                model.config.use_cache = False

    def ensure_model(self) -> Any:
        """Load the model if needed, verify and attach the adapter."""
        if self._model is None:
            if self._model_loader is not None:
                self._model = self._model_loader(self.config)
            else:
                self._model = self.load_base_model()
        if not self._adapter_applied:
            self.lora_config, self.lora_report = build_lora_config(
                self.config, self._model
            )
            self._model = self._apply_adapter(self._model, self.lora_config)
            self._adapter_applied = True
            if self.config.gradient_checkpointing:
                self._enable_gradient_checkpointing()
        self.n_total_parameters = sum(p.numel() for p in self._model.parameters())
        self.n_trainable_parameters = sum(
            p.numel() for p in self._model.parameters() if p.requires_grad
        )
        return self._model

    # ------------------------------------------------------------------
    # Batching and loss
    # ------------------------------------------------------------------
    def build_collator(self) -> AuraPromptResponseCollator:
        """Build the response-only collator for this run."""
        return AuraPromptResponseCollator(
            self.tokenizer, self.config.max_len, seed=self.config.seed
        )

    def _make_loader(self, examples: Sequence[Mapping[str, Any]], *, shuffle: bool) -> Any:
        import torch
        from torch.utils.data import DataLoader

        generator = torch.Generator()
        generator.manual_seed(self.config.seed)
        collator = self.build_collator()
        # The collator is kept so that the truncation counters can be
        # reported in the run record: silently dropping the start of a prompt
        # would otherwise be invisible.
        self._collators.append(collator)
        return DataLoader(
            list(examples),
            batch_size=self.config.per_device_batch_size,
            shuffle=shuffle,
            collate_fn=collator,
            num_workers=self.config.num_workers,
            generator=generator,
            drop_last=False,
        )

    def truncation_report(self) -> dict[str, int]:
        """How much data the collator had to truncate during this run."""
        return {
            "prompts_truncated_from_the_left": sum(
                collator.n_prompts_truncated for collator in self._collators
            ),
            "sequences_longer_than_max_len": sum(
                collator.n_sequences_over_length for collator in self._collators
            ),
        }

    def _forward_logits(self, input_ids: Any, attention_mask: Any) -> Any:
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = getattr(outputs, "logits", None)
        if logits is None:
            logits = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
        return logits

    def compute_loss(self, batch: Mapping[str, Any]) -> Any:
        """Compute the response-only loss for one batch.

        The prompt tokens are in ``input_ids`` (they are the conditioning
        context) but their labels are ``-100``, so they contribute nothing
        to the objective.
        """
        device = self._torch_device()
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        logits = self._forward_logits(input_ids, attention_mask)
        return masked_lm_loss(logits, labels)

    def assert_prompt_masked(self, batch: Mapping[str, Any]) -> None:
        """Check on the first batch that no prompt token carries a label.

        This is a cheap guard against the exact failure the collator exists
        to prevent: a trainer that quietly scores the prompt teaches the
        model to emit the conditioning back to the user.
        """
        prompt_lengths = batch.get("prompt_lengths")
        labels = batch["labels"]
        if prompt_lengths is None:
            return
        for row, prompt_len in enumerate(prompt_lengths.tolist()):
            supervised = labels[row, :prompt_len]
            if bool((supervised != IGNORE_INDEX).any()):
                raise TrainingError(
                    "the prompt tokens are not masked out of the loss "
                    f"(row {row}, first {prompt_len} positions). The training "
                    "signal would include the system instruction and the "
                    "conditioning, which is the failure this collator prevents."
                )
        self._masking_verified = True

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    def evaluate(self, loader: Any) -> dict[str, float]:
        """Compute the validation metrics used for checkpoint selection."""
        import torch

        model = self.model
        was_training = getattr(model, "training", False)
        model.eval()
        device = self._torch_device()
        total_loss = 0.0
        total_tokens = 0
        correct = 0
        try:
            with torch.no_grad():
                for batch in loader:
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    labels = batch["labels"].to(device)
                    logits = self._forward_logits(input_ids, attention_mask)
                    loss = masked_lm_loss(logits, labels)
                    supervised = labels[:, 1:] != IGNORE_INDEX
                    n_supervised = int(supervised.sum())
                    total_loss += float(loss.item()) * n_supervised
                    total_tokens += n_supervised
                    predictions = logits[..., :-1, :].argmax(dim=-1)
                    matches = (predictions == labels[:, 1:]) & supervised
                    correct += int(matches.sum())
        finally:
            if was_training:
                model.train()
        if total_tokens == 0:
            raise TrainingError(
                "the validation split produced no supervised tokens, so no "
                "validation metric can be computed"
            )
        val_loss = total_loss / total_tokens
        return {
            "val_loss": val_loss,
            "val_perplexity": math.exp(min(val_loss, 20.0)),
            "val_token_accuracy": correct / total_tokens,
        }

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------
    def _model_state(self) -> dict[str, Any]:
        model = self.model
        if hasattr(model, "peft_config"):
            try:
                from peft import get_peft_model_state_dict

                return dict(get_peft_model_state_dict(model))
            except Exception as exc:  # pragma: no cover - defensive
                LOGGER.warning("could not extract the adapter state: %s", exc)
        return {key: value.detach().cpu() for key, value in model.state_dict().items()}

    def _model_config(self) -> dict[str, Any]:
        model_config = getattr(self.model, "config", None)
        if model_config is None:
            return {}
        if hasattr(model_config, "to_dict"):
            try:
                return dict(model_config.to_dict())
            except Exception:  # pragma: no cover - defensive
                return {}
        if hasattr(model_config, "__dict__"):
            return dict(vars(model_config))
        return {}

    def _write_checkpoint(
        self,
        path: Path,
        *,
        epoch: int,
        global_step: int,
        metrics: Mapping[str, Any],
    ) -> CheckpointInfo:
        import torch

        from neura_twin.utils.integrity import hash_json
        from neura_twin.utils.reproducibility import capture_environment

        rng_state: dict[str, Any] = {"torch": torch.get_rng_state()}
        try:
            import numpy as np

            rng_state["numpy"] = np.random.get_state()
        except Exception:  # pragma: no cover - numpy is a core dependency
            pass
        return save_checkpoint(
            path,
            model_state=self._model_state(),
            model_config=self._model_config(),
            optimizer_state=self._optimizer.state_dict() if self._optimizer else None,
            scheduler_state=self._scheduler.state_dict() if self._scheduler else None,
            rng_state=rng_state,
            epoch=epoch,
            global_step=global_step,
            config_hash=hash_json(self.config.to_dict()),
            split_fingerprint="",
            metrics=dict(metrics),
            extra={
                "trainable_parameters": self.n_trainable_parameters,
                "total_parameters": self.n_total_parameters,
                "lora": self.lora_config.to_dict() if self.lora_config else {},
                "lora_report": self.lora_report,
                "base_model_path": self.config.base_model_path,
                "load_in_4bit": self.config.load_in_4bit,
                "precision": self.config.precision,
                "engine": "engine2",
                "environment": capture_environment().to_dict(),
            },
        )

    def save_adapter(self, path: Path | str) -> Path | None:
        """Save the adapter in the layout the evaluation backend expects.

        ``LocalCausalLMBackend`` loads an adapter with
        ``PeftModel.from_pretrained``, which needs ``adapter_config.json``
        next to the adapter weights. Saving the adapter in any other layout
        would produce a checkpoint that the serving path cannot load.
        """
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        model = self.model
        if not hasattr(model, "save_pretrained"):
            LOGGER.warning(
                "the model cannot be saved in the PEFT adapter layout; no "
                "adapter directory was written"
            )
            return None
        model.save_pretrained(str(directory), safe_serialization=True)
        return directory

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def _build_optimizer(self) -> Any:
        import torch

        parameters = [p for p in self.model.parameters() if p.requires_grad]
        if not parameters:
            raise TrainingError(
                "the model exposes no trainable parameters; the LoRA adapter "
                "was not attached, so the run would not train anything"
            )
        return torch.optim.AdamW(
            parameters,
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

    def _build_scheduler(self, optimizer: Any, loader: Any) -> Any:
        import torch

        steps_per_epoch = max(
            1, math.ceil(len(loader) / self.config.gradient_accumulation)
        )
        total_steps = max(1, steps_per_epoch * self.config.epochs)
        warmup = int(total_steps * self.config.warmup_ratio)

        def lr_lambda(step: int) -> float:
            if warmup > 0 and step < warmup:
                return (step + 1) / warmup
            remaining = max(1, total_steps - step)
            return remaining / max(1, total_steps - warmup)

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    def _autocast_context(self) -> Any:
        import torch

        device = self._torch_device()
        # Autocast is only enabled on CUDA: a CPU run stays in full
        # precision so that the loss stays reproducible on a machine
        # without a GPU.
        if device.type != "cuda" or self.config.precision == "fp32":
            return torch.autocast(device_type=device.type, enabled=False)
        return torch.autocast(
            device_type=device.type, dtype=self._compute_dtype(), enabled=True
        )

    def _gpu_memory_mb(self) -> float | None:
        import torch

        if not torch.cuda.is_available():
            return None
        try:
            return float(torch.cuda.max_memory_allocated()) / (1024 * 1024)
        except Exception:  # pragma: no cover - defensive
            return None

    def train(
        self,
        train_examples: Sequence[Mapping[str, Any]],
        eval_examples: Sequence[Mapping[str, Any]] | None = None,
        *,
        run_id: str = "engine2",
    ) -> EngineIITrainResult:
        """Run the training loop and return the run record.

        The loop is bounded by ``max_runtime_seconds`` and by an
        early-stopping rule on the validation metric. The best checkpoint is
        selected on **validation** data only; the test partition is never
        consulted.
        """
        import torch

        from neura_twin.utils.reproducibility import seed_everything

        seed_everything(self.config.seed)
        model = self.ensure_model()
        device = self._torch_device()
        if not self.config.load_in_4bit:
            model.to(device)
        if self._tokenizer is None:
            self._tokenizer = self.load_tokenizer()

        train_loader = self._make_loader(train_examples, shuffle=True)
        eval_loader = (
            self._make_loader(eval_examples, shuffle=False)
            if eval_examples
            else None
        )
        self._optimizer = self._build_optimizer()
        self._scheduler = self._build_scheduler(self._optimizer, train_loader)

        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        result = EngineIITrainResult(
            run_id=run_id,
            config=self.config.to_dict(),
            n_train_samples=len(train_loader.dataset),
            n_eval_samples=len(eval_loader.dataset) if eval_loader is not None else 0,
            n_trainable_parameters=self.n_trainable_parameters,
            n_total_parameters=self.n_total_parameters,
        )
        if eval_loader is None:
            result.warnings.append(
                "no validation split was supplied: the run cannot select a "
                "checkpoint on validation data, so the final adapter is kept"
            )

        direction = self.config.selection_direction
        best_score = float("inf") if direction == "lower" else float("-inf")
        evaluations_without_improvement = 0
        global_step = 0
        micro_step = 0
        started = time.perf_counter()
        tokens_seen = 0

        for epoch in range(1, self.config.epochs + 1):
            model.train()
            epoch_loss = 0.0
            epoch_batches = 0
            n_batches = len(train_loader)
            for batch_index, batch in enumerate(train_loader):
                if self.config.verify_masking and not self._masking_verified:
                    self.assert_prompt_masked(batch)
                with self._autocast_context():
                    loss = self.compute_loss(batch)
                if not torch.isfinite(loss):
                    raise NonFiniteLossError(
                        f"non-finite loss at epoch {epoch}, step {global_step}: "
                        f"{float(loss.item())}. The run was stopped instead of "
                        "writing a poisoned adapter."
                    )
                (loss / self.config.gradient_accumulation).backward()
                micro_step += 1
                last_micro_batch = batch_index == n_batches - 1
                if (
                    micro_step % self.config.gradient_accumulation == 0
                    or last_micro_batch
                ):
                    if self.config.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.config.grad_clip
                        )
                    self._optimizer.step()
                    self._scheduler.step()
                    self._optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    n_supervised = int((batch["labels"] != IGNORE_INDEX).sum())
                    tokens_seen += n_supervised
                    elapsed = time.perf_counter() - started
                    record = {
                        "step": global_step,
                        "epoch": epoch,
                        "loss": float(loss.item()),
                        "tokens_per_s": (
                            tokens_seen / elapsed if elapsed > 0 else float("nan")
                        ),
                        "elapsed_seconds": round(elapsed, 2),
                        "gpu_memory_mb": self._gpu_memory_mb(),
                    }
                    result.history.append(record)
                    if self.config.log_every_steps and (
                        global_step % self.config.log_every_steps == 0
                    ):
                        LOGGER.info(
                            "run %s step %d epoch %d loss=%.5f tokens/s=%.1f "
                            "elapsed=%.1fs",
                            run_id,
                            global_step,
                            epoch,
                            float(loss.item()),
                            record["tokens_per_s"],
                            elapsed,
                            extra={"run_id": run_id, "step": global_step, "epoch": epoch},
                        )
                    if (
                        self.config.checkpoint_every_steps
                        and global_step % self.config.checkpoint_every_steps == 0
                    ):
                        self._write_checkpoint(
                            output_dir / "checkpoint_latest.pt",
                            epoch=epoch,
                            global_step=global_step,
                            metrics={"step_loss": float(loss.item())},
                        )

                epoch_loss += float(loss.item())
                epoch_batches += 1

                if time.perf_counter() - started > self.config.max_runtime_seconds:
                    result.stopped_early = True
                    result.stop_reason = "max_runtime_seconds exceeded"
                    self._write_checkpoint(
                        output_dir / "checkpoint_latest.pt",
                        epoch=epoch,
                        global_step=global_step,
                        metrics={"train_loss": epoch_loss / max(epoch_batches, 1)},
                    )
                    LOGGER.warning(
                        "run %s stopped: the wall-clock budget was exhausted", run_id
                    )
                    result.elapsed_seconds = time.perf_counter() - started
                    result.steps = global_step
                    self._record_truncation(result)
                    return result

            train_loss = epoch_loss / max(epoch_batches, 1)
            if eval_loader is not None:
                metrics = self.evaluate(eval_loader)
            else:
                metrics = {"val_loss": train_loss}
            result.epochs.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_metrics": dict(sorted(metrics.items())),
                    "steps": global_step,
                }
            )
            LOGGER.info(
                "run %s epoch %d/%d train_loss=%.5f val=%s",
                run_id,
                epoch,
                self.config.epochs,
                train_loss,
                {key: round(value, 4) for key, value in sorted(metrics.items())},
                extra={"run_id": run_id, "epoch": epoch},
            )

            if self.config.selection_metric not in metrics:
                raise TrainingError(
                    f"the validation metrics do not contain "
                    f"{self.config.selection_metric!r}; available: {sorted(metrics)}"
                )
            score = metrics[self.config.selection_metric]
            improved = (
                score < best_score - 1e-9
                if direction == "lower"
                else score > best_score + 1e-9
            )
            if improved:
                best_score = score
                evaluations_without_improvement = 0
                result.best_epoch = epoch
                result.best_metric = score
                checkpoint = self._write_checkpoint(
                    output_dir / "best.pt",
                    epoch=epoch,
                    global_step=global_step,
                    metrics={
                        **metrics,
                        "best_metric": score,
                        "best_epoch": epoch,
                    },
                )
                result.best_checkpoint = str(checkpoint.path)
                adapter = self.save_adapter(output_dir / "adapter")
                result.adapter_path = str(adapter) if adapter else None
            else:
                evaluations_without_improvement += 1
                if (
                    self.config.patience
                    and evaluations_without_improvement >= self.config.patience
                ):
                    result.stopped_early = True
                    result.stop_reason = (
                        f"early stopping: no {self.config.selection_metric} "
                        f"improvement for {self.config.patience} evaluations"
                    )
                    LOGGER.info("run %s: %s", run_id, result.stop_reason)
                    break

        result.steps = global_step
        result.elapsed_seconds = time.perf_counter() - started
        if result.best_checkpoint is None:
            # No validation-selected checkpoint exists; keep the last state
            # so the run still produces a usable artefact.
            self._write_checkpoint(
                output_dir / "checkpoint_latest.pt",
                epoch=len(result.epochs),
                global_step=global_step,
                metrics={"train_loss": result.epochs[-1]["train_loss"] if result.epochs else None},
            )
            adapter = self.save_adapter(output_dir / "adapter")
            result.adapter_path = str(adapter) if adapter else None
            result.warnings.append(
                "no checkpoint was selected on validation data; the final "
                "adapter was saved instead"
            )
        self._record_truncation(result)
        return result

    def _record_truncation(self, result: EngineIITrainResult) -> None:
        """Add the truncation counters to the run record.

        Silent truncation would be a reporting failure: a run whose prompts
        were cut would look identical to one whose prompts were not.
        """
        report = self.truncation_report()
        result.config["truncation"] = report
        if report["sequences_longer_than_max_len"]:
            result.warnings.append(
                f"{report['sequences_longer_than_max_len']} sequences were "
                f"longer than max_len={self.config.max_len}: the response was "
                "kept intact and the prompt was dropped for those examples"
            )
        if report["prompts_truncated_from_the_left"]:
            LOGGER.info(
                "%d prompts were truncated from the left to fit max_len=%d",
                report["prompts_truncated_from_the_left"],
                self.config.max_len,
            )


def build_training_records(
    examples: Sequence[Any],
    *,
    variant: str = "text_only",
    risk_bands: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Render dialogue examples into ``(prompt, response)`` training records.

    The prompt is rendered with the shared template builder
    (:func:`neura_twin.coupling.conditioning.build_prompt`), so the prompt
    the model is trained on is byte-identical to the prompt it is served at
    — the divergence the audit flagged as the classic way a prefixed
    instruction tune appears to work while learning nothing.
    """
    from neura_twin.coupling.conditioning import Conditioning, build_prompt

    records: list[dict[str, Any]] = []
    for example in examples:
        conditioning = Conditioning(
            variant=variant,
            behavioural_state=example.behavioural_state,
            risk_score=example.risk_score,
            risk_band=(risk_bands or {}).get(example.conversation_id),
        )
        prompt = build_prompt(example.context, conditioning, variant=variant)
        records.append(
            {
                "prompt": prompt,
                "response": example.response,
                "metadata": {
                    "example_id": example.example_id,
                    "conversation_id": example.conversation_id,
                    "variant": variant,
                },
            }
        )
    return records


def train_engine_ii(
    config: EngineIITrainConfig,
    train_examples: Sequence[Mapping[str, Any]],
    eval_examples: Sequence[Mapping[str, Any]] | None = None,
    *,
    run_id: str = "engine2",
    model: Any | None = None,
    tokenizer: Any | None = None,
    model_loader: Callable[[EngineIITrainConfig], Any] | None = None,
    tokenizer_loader: Callable[[EngineIITrainConfig], Any] | None = None,
    adapter_applier: Callable[[Any, LoraConfig], Any] | None = None,
    device: str | None = None,
) -> EngineIITrainResult:
    """Train an Engine II adapter and return the run record.

    This is the convenience entry point: it builds the trainer, runs the
    loop, and returns everything a run manifest needs.
    """
    trainer = QLoraTrainer(
        config,
        model=model,
        tokenizer=tokenizer,
        model_loader=model_loader,
        tokenizer_loader=tokenizer_loader,
        adapter_applier=adapter_applier,
        device=device,
    )
    return trainer.train(train_examples, eval_examples, run_id=run_id)

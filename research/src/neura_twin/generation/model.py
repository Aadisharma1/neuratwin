"""Engine II backends.

Three backends are provided:

* :class:`MockBackend` — a deterministic stand-in used for interface tests.
  It is explicitly **not** a trained model and every artefact it produces is
  tagged ``mock`` so it can never be reported as a language-model result.
* :class:`LocalCausalLMBackend` — a local HuggingFace causal LM, optionally
  with a PEFT adapter. Used for evaluation and for the ablation variants.
* :class:`QLoraTrainer` — the training path: 4-bit quantised base plus
  low-rank adapters, with target modules verified against the actual
  architecture rather than assumed.

All backends load **offline**: local paths only, ``local_files_only=True``
and ``trust_remote_code=False``. No call in this module reaches the network.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence


class BackendUnavailable(RuntimeError):
    """Raised when a backend cannot be constructed, with an actionable message."""


@dataclass
class GenerationConfig:
    """Decoding configuration. Mirrors the audited settings."""

    max_new_tokens: int = 150
    temperature: float = 0.6
    top_p: float = 0.9
    repetition_penalty: float = 1.1
    do_sample: bool = True
    seed: int = 20261022
    # Model identity, recorded in every artefact.
    base_model_path: str | None = None
    adapter_path: str | None = None
    # Quantisation is recorded even when a non-quantised backend is used.
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    compute_dtype: str = "float16"

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "repetition_penalty": self.repetition_penalty,
            "do_sample": self.do_sample,
            "seed": self.seed,
            "base_model_path": self.base_model_path,
            "adapter_path": self.adapter_path,
            "load_in_4bit": self.load_in_4bit,
            "bnb_4bit_quant_type": self.bnb_4bit_quant_type,
            "bnb_4bit_use_double_quant": self.bnb_4bit_use_double_quant,
            "compute_dtype": self.compute_dtype,
        }


class GenerationBackend(Protocol):
    """Interface every generation backend satisfies."""

    kind: str

    def generate(self, prompts: Sequence[str]) -> list[str]:  # pragma: no cover
        ...

    def describe(self) -> dict[str, Any]:  # pragma: no cover
        ...


class MockBackend:
    """Deterministic placeholder backend for interface tests.

    It returns a fixed, obviously-synthetic string. It exists so that the
    pipeline, the safety harness, and the reporting layer can be tested
    without weights, and it is tagged so it can never be mistaken for a
    model result.
    """

    kind = "mock"

    def __init__(self, response: str = "[mock backend: no model was loaded]") -> None:
        self.response = response
        self.n_prompts = 0

    def generate(self, prompts: Sequence[str]) -> list[str]:
        self.n_prompts += len(prompts)
        return [self.response for _ in prompts]

    def describe(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "is_trained_model": False,
            "warning": "mock backend output must never be reported as a model result",
            "n_prompts": self.n_prompts,
        }


def _accepts_dtype_kwarg() -> bool:
    """Whether the installed transformers accepts ``dtype=`` (v5+) or
    ``torch_dtype=`` (v4)."""
    try:
        import inspect

        from transformers import AutoModelForCausalLM
    except Exception:
        return False
    try:
        return "dtype" in inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
    except (TypeError, ValueError):
        return False


def check_optional_dependencies() -> dict[str, bool]:
    """Report which Engine II dependencies are importable."""
    status: dict[str, bool] = {}
    for name in ("transformers", "peft", "accelerate", "bitsandbytes", "datasets", "safetensors"):
        try:
            __import__(name)
            status[name] = True
        except Exception:
            status[name] = False
    return status


def require_llm_dependencies() -> dict[str, bool]:
    """Raise a clear error when Engine II cannot run.

    The message states exactly what to install and where the weights must
    be placed, so the blocker is actionable without documentation lookup.
    """
    status = check_optional_dependencies()
    missing = sorted(name for name, present in status.items() if not present)
    if missing:
        raise BackendUnavailable(
            "Engine II requires optional dependencies that are not installed: "
            f"{missing}. Install them with "
            "`pip install -r requirements/optional_llm.txt` (or the `llm` "
            "extra) on a host with the CUDA wheels, then place the base "
            "model under the configured local path. Engine I and the rest of "
            "the project remain fully functional without them."
        )
    return status


def patch_quantization_runtime() -> None:
    """transformers 5.4's ``quantization_config`` module references
    ``torch.dtype`` inside :class:`BitsAndBytesConfig` without importing
    torch in that branch (upstream NameError, hit on the DGX A100 run of
    2026-11-05). Inject the caller's torch module so the isinstance
    branch can evaluate. Harmless when upstream is fixed: a name that
    already exists is left untouched."""
    import transformers.utils.quantization_config as _qc

    import torch  # noqa: PLC0415

    if not hasattr(_qc, "torch"):
        _qc.torch = torch



class LocalCausalLMBackend:
    """A local HuggingFace causal language model, optionally with a PEFT adapter."""

    kind = "local_causal_lm"

    def __init__(self, config: GenerationConfig, *, device: str = "auto") -> None:
        require_llm_dependencies()
        if not config.base_model_path:
            raise BackendUnavailable(
                "config.base_model_path must point at a local model directory; "
                "remote model identifiers are not accepted by this project."
            )
        base_path = Path(config.base_model_path)
        if not (base_path / "config.json").exists():
            raise BackendUnavailable(
                f"no model configuration found at {base_path}. Expected a local "
                "HuggingFace model directory containing config.json."
            )
        self.config = config
        self.device = device
        self._tokenizer: Any = None
        self._model: Any = None
        self._peft_model: Any = None

    # ------------------------------------------------------------------
    def _quantization_config(self) -> Any | None:
        if not self.config.load_in_4bit:
            return None
        import torch
        from transformers import BitsAndBytesConfig

        patch_quantization_runtime()

        compute_dtype = (
            torch.bfloat16
            if self.config.compute_dtype == "bfloat16"
            else torch.float16
        )
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=self.config.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=self.config.bnb_4bit_use_double_quant,
        )

    def load(self) -> None:
        """Load the tokenizer, base model, and optional adapter."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.config.base_model_path,
            local_files_only=True,
            trust_remote_code=False,
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        quantization = self._quantization_config()
        kwargs: dict[str, Any] = {
            "local_files_only": True,
            "trust_remote_code": False,
            "low_cpu_mem_usage": True,
        }
        # transformers 5 renamed ``torch_dtype`` to ``dtype``. The
        # keyword is selected by inspecting the installed signature, so the
        # same code works on 4.x and 5.x.
        dtype_key = "dtype" if _accepts_dtype_kwarg() else "torch_dtype"
        if quantization is not None:
            kwargs["quantization_config"] = quantization
            kwargs[dtype_key] = (
                torch.bfloat16
                if self.config.compute_dtype == "bfloat16"
                else torch.float16
            )
            kwargs["device_map"] = "auto"
        else:
            kwargs[dtype_key] = torch.float32

        self._model = AutoModelForCausalLM.from_pretrained(
            self.config.base_model_path, **kwargs
        )
        if self.config.adapter_path:
            from peft import PeftModel

            adapter_path = Path(self.config.adapter_path)
            if not (adapter_path / "adapter_config.json").exists():
                raise BackendUnavailable(
                    f"no adapter_config.json found at {adapter_path}; the LoRA "
                    "adapter directory is incomplete or absent."
                )
            self._peft_model = PeftModel.from_pretrained(
                self._model, str(adapter_path), local_files_only=True
            )
        else:
            self._peft_model = self._model
        self._peft_model.eval()

    # ------------------------------------------------------------------
    def generate(self, prompts: Sequence[str]) -> list[str]:
        if self._model is None:
            self.load()
        import torch

        torch.manual_seed(self.config.seed)
        outputs: list[str] = []
        for prompt in prompts:
            inputs = self._tokenizer(prompt, return_tensors="pt").to(
                self._peft_model.device
            )
            with torch.no_grad():
                generated = self._peft_model.generate(
                    **inputs,
                    max_new_tokens=self.config.max_new_tokens,
                    do_sample=self.config.do_sample,
                    temperature=self.config.temperature,
                    top_p=self.config.top_p,
                    repetition_penalty=self.config.repetition_penalty,
                    pad_token_id=self._tokenizer.pad_token_id,
                )
            prompt_length = inputs["input_ids"].shape[1]
            text = self._tokenizer.decode(
                generated[0][prompt_length:], skip_special_tokens=True
            )
            outputs.append(text.strip())
        return outputs

    def describe(self) -> dict[str, Any]:
        info = {
            "kind": self.kind,
            "is_trained_model": True,
            "base_model_path": self.config.base_model_path,
            "adapter_path": self.config.adapter_path,
            "load_in_4bit": self.config.load_in_4bit,
            "compute_dtype": self.config.compute_dtype,
        }
        if self._model is not None:
            info["n_parameters"] = sum(
                p.numel() for p in self._model.parameters()
            )
            info["trainable_parameters"] = sum(
                p.numel() for p in self._model.parameters() if p.requires_grad
            )
        return info


# ---------------------------------------------------------------------------
# LoRA configuration
# ---------------------------------------------------------------------------
DEFAULT_LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")


@dataclass
class LoraConfig:
    """LoRA hyper-parameters, verified against the actual architecture."""

    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    bias: str = "none"
    target_modules: tuple[str, ...] = DEFAULT_LORA_TARGETS

    def to_dict(self) -> dict[str, Any]:
        return {
            "r": self.r,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "bias": self.bias,
            "target_modules": list(self.target_modules),
        }


def verify_target_modules(
    model: Any, config: LoraConfig
) -> dict[str, Any]:
    """Confirm that the requested LoRA targets exist and count the parameters.

    The audit required this to be verified programmatically rather than
    assumed: an architecture with different module names (or a
    grouped-query attention layout) changes the adapter size materially.
    """
    named = dict(model.named_modules())
    found: list[str] = []
    missing: list[str] = []
    for target in config.target_modules:
        matches = [name for name in named if name.endswith(target)]
        if matches:
            found.append(target)
        else:
            missing.append(target)

    trainable = 0
    for name, module in named.items():
        if any(name.endswith(t) for t in config.target_modules):
            in_features = getattr(module, "in_features", None)
            out_features = getattr(module, "out_features", None)
            if in_features is not None and out_features is not None:
                trainable += config.r * (in_features + out_features)

    return {
        "targets_found": sorted(found),
        "targets_missing": sorted(missing),
        "all_targets_present": not missing,
        "n_modules": len(named),
        "trainable_parameter_estimate": trainable,
        "note": (
            "The estimate counts one adapter per matching module; the exact "
            "count is confirmed by the trainer after PEFT wrapping."
        ),
    }


def build_lora_config(
    model: Any, **overrides: Any
) -> tuple[LoraConfig, dict[str, Any]]:
    """Build and verify a LoRA configuration against a real model."""
    config = LoraConfig(**overrides)
    report = verify_target_modules(model, config)
    if not report["all_targets_present"]:
        raise BackendUnavailable(
            f"LoRA target modules are missing from the architecture: "
            f"{report['targets_missing']}. Inspect the module names with "
            "`named_modules()` and set config.target_modules accordingly."
        )
    return config, report

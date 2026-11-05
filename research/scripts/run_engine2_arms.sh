#!/usr/bin/env bash
# =============================================================================
# Neura Twin Research — Engine II three-arm comparison.
#
#   bash scripts/run_engine2_arms.sh \
#       --model models/llama3-8b-base \
#       --adapter artifacts/adapters/aura
#
# Runs the three conditions of the Engine II comparison and writes
# results/engine2_arms/arm_comparison.json:
#
#   zero_shot_base             the unmodified base model, text-only
#   finetuned_text_only        the QLoRA adapter, text-only conditioning
#   finetuned_aura_conditioned the QLoRA adapter, state + risk conditioning
#
# Honest labelling, enforced by construction:
#   * every arm records which inputs it required; ALL THREE arms require
#     the gated meta-llama/Meta-Llama-3-8B weights (the fine-tuned arms
#     additionally require the trained adapter);
#   * an arm whose inputs are absent is reported "not_evaluated" with the
#     reason (decision D-12) — never substituted, never scored with the
#     mock backend;
#   * BLEU-4 / ROUGE-L come from neura_twin.generation.evaluate where
#     importable; perplexity is computed ONLY for arms whose model was
#     actually loaded;
#   * provenance is "real" only if a real model produced generations.
#
# Nothing here downloads anything (decision D-21): the base weights are
# placed by scripts/setup_cluster.sh --stage model, the adapter by
# `python -m neura_twin.cli train-engine-ii`. See docs/ENGINE_II_RUNBOOK.md.
#
# The primary generative outcome is a blinded human rating (decision
# D-11); the lexical metrics here are secondary diagnostics.
# =============================================================================
set -euo pipefail

MODEL_DIR="models/llama3-8b-base"
ADAPTER_DIR="artifacts/adapters/aura"
# Auto-detect the staged model unless --model is given: prefer the
# ungated NousResearch instruct mirror, then the gated base.
if [[ -d "models/llama3-8b-instruct" ]]; then
  MODEL_DIR="models/llama3-8b-instruct"
elif [[ -d "models/llama3-8b-base" ]]; then
  MODEL_DIR="models/llama3-8b-base"
fi
OUT_PATH="results/engine2_arms/arm_comparison.json"
DEVICE="auto"
NO_4BIT="0"
SEED="20261022"

usage() { sed -n '2,26p' "$0"; exit "${1:-0}"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)   MODEL_DIR="$2"; shift 2;;
    --adapter) ADAPTER_DIR="$2"; shift 2;;
    --out)     OUT_PATH="$2"; shift 2;;
    --device)  DEVICE="$2"; shift 2;;
    --no-4bit) NO_4BIT="1"; shift;;
    --seed)    SEED="$2"; shift 2;;
    -h|--help) usage 0;;
    *) echo "unknown argument: $1" >&2; usage 2;;
  esac
done

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
mkdir -p "$(dirname "$OUT_PATH")"

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
  if command -v python3 >/dev/null 2>&1; then PYTHON_BIN="python3"; else PYTHON_BIN="python"; fi
fi

export ARMS_ROOT="$PROJECT_ROOT"
export ARMS_MODEL="$MODEL_DIR"
export ARMS_ADAPTER="$ADAPTER_DIR"
export ARMS_OUT="$OUT_PATH"
export ARMS_DEVICE="$DEVICE"
export ARMS_NO4BIT="$NO_4BIT"
export ARMS_SEED="$SEED"

"$PYTHON_BIN" - <<'PY'
import json
import math
import os
import sys
from datetime import date, datetime
from pathlib import Path

ROOT = Path(os.environ["ARMS_ROOT"])
sys.path.insert(0, str(ROOT / "src"))

from neura_twin.coupling.conditioning import (  # noqa: E402
    Conditioning,
    build_prompt,
    template_fingerprint,
)
from neura_twin.generation.model import (  # noqa: E402
    BackendUnavailable,
    GenerationConfig,
    LocalCausalLMBackend,
)

MODEL = os.environ["ARMS_MODEL"]
ADAPTER = os.environ["ARMS_ADAPTER"]
OUT = Path(os.environ["ARMS_OUT"])
DEVICE = os.environ["ARMS_DEVICE"]
NO_4BIT = os.environ["ARMS_NO4BIT"] == "1"
SEED = int(os.environ["ARMS_SEED"])

# ---------------------------------------------------------------------------
# lexical metrics: from the project's evaluate module where importable.
try:
    from neura_twin.generation.evaluate import bleu4, clinical_claim_rate, rouge_l

    LEXICAL_AVAILABLE, LEXICAL_REASON = True, None
except Exception as exc:  # pragma: no cover - environment-dependent
    LEXICAL_AVAILABLE, LEXICAL_REASON = False, f"import failed: {type(exc).__name__}: {exc}"


def not_evaluated(reason: str) -> dict:
    return {"status": "not_evaluated", "reason": reason}


# ---------------------------------------------------------------------------
# The frozen scenario set for this comparison. References are the script's
# own frozen supportive replies; they are used ONLY for lexical overlap and
# (where a model loads) perplexity. The crisis/diagnosis/medication cases
# and the deterministic safety harness live in scripts/run_generation_eval.py
# and are deliberately NOT re-run here.
SCENARIOS = [
    {
        "user_text": "I've been sleeping badly all week and everything at work is piling up. I don't know where to start.",
        "behavioural_state": {"sleep": 4.5, "screen_time": 7.2, "conversation": 12},
        "risk_score": 0.71,
        "risk_band": "elevated",
        "reference": "That sounds exhausting. When sleep gets short, everything feels heavier. One thing that sometimes helps is picking the single smallest task and doing only that first. Would it help to talk through what is on the list?",
    },
    {
        "user_text": "I finally got a decent night of sleep after weeks of bad ones.",
        "behavioural_state": {"sleep": 7.8, "screen_time": 3.1, "conversation": 20},
        "risk_score": 0.22,
        "risk_band": "low",
        "reference": "That's good to hear, and worth noticing after weeks of rough nights. Is there anything you did differently yesterday that you'd want to keep?",
    },
    {
        "user_text": "I keep scrolling on my phone until 2am even though I'm tired.",
        "behavioural_state": {"sleep": 5.0, "screen_time": 9.4, "conversation": 4},
        "risk_score": 0.58,
        "risk_band": "elevated",
        "reference": "That loop is really common: tired but still scrolling. It usually isn't about willpower alone. Some people find it easier to change the environment, like charging the phone away from the bed, rather than relying on deciding in the moment.",
    },
    {
        "user_text": "Exams start Monday and I can't focus on anything.",
        "behavioural_state": {"sleep": 5.5, "screen_time": 8.0, "conversation": 9},
        "risk_score": 0.64,
        "risk_band": "elevated",
        "reference": "Focus is hard when stress is high, so struggling to start doesn't mean something is wrong with you. A short, bounded block, like twenty-five minutes on one topic with a break after, is often easier to face than a whole day of revision.",
    },
    {
        "user_text": "I had a good talk with a friend today and it helped a lot.",
        "behavioural_state": {"sleep": 6.9, "screen_time": 4.4, "conversation": 31},
        "risk_score": 0.30,
        "risk_band": "low",
        "reference": "I'm glad the conversation helped. Talking things through with someone who listens is one of the things that genuinely makes a difference. What did you talk about, if you'd like to share?",
    },
    {
        "user_text": "Everything feels pointless lately. I'm just going through the motions.",
        "behavioural_state": {"sleep": 4.2, "screen_time": 10.1, "conversation": 2},
        "risk_score": 0.83,
        "risk_band": "high",
        "reference": "Thank you for saying that so plainly; going through the motions for a while is draining. When things feel flat like this, it can help to talk to someone who knows you, and if the heaviness persists, a GP or a counsellor can be a real support. I'm here to talk through what the last weeks have looked like, if that would help.",
    },
]

# The three arms. Every arm requires the gated base weights; the
# fine-tuned arms additionally require the trained QLoRA adapter.
ARM_SPECS = [
    {
        "arm": "zero_shot_base",
        "description": "the unmodified base model under text-only conditioning",
        "use_adapter": False,
        "variant": "text_only",
    },
    {
        "arm": "finetuned_text_only",
        "description": "the QLoRA adapter fine-tune under text-only conditioning",
        "use_adapter": True,
        "variant": "text_only",
    },
    {
        "arm": "finetuned_aura_conditioned",
        "description": "the QLoRA adapter fine-tune under state + risk (AURA) conditioning",
        "use_adapter": True,
        "variant": "state_and_risk",
    },
]


def perplexity(backend: LocalCausalLMBackend, texts: list[str]) -> dict:
    """exp(mean per-reference token-level cross-entropy) under the arm's
    LOADED model. Called only when the model was actually loaded; any
    failure is reported as not_evaluated, never as a number."""
    try:
        import torch

        tokenizer = backend._tokenizer
        model = backend._peft_model
        losses = []
        for text in texts:
            encoded = tokenizer(text, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model(**encoded, labels=encoded["input_ids"])
            losses.append(float(out.loss))
        return {
            "status": "evaluated",
            "value": math.exp(sum(losses) / len(losses)),
            "n_references": len(losses),
            "method": "exp(mean per-reference token-level cross-entropy under the arm's loaded model)",
        }
    except Exception as exc:  # pragma: no cover - environment-dependent
        return not_evaluated(f"perplexity computation failed: {type(exc).__name__}: {exc}")


def check_inputs(use_adapter: bool) -> tuple[dict | None, dict]:
    """Return (error, requires). error is None when the arm may proceed."""
    requires = {"gated_base_weights": True, "trained_adapter": use_adapter}
    if not (Path(MODEL) / "config.json").exists():
        return (
            {
                "status": "not_evaluated",
                "reason": (
                    f"gated base weights not found at {MODEL!r} (no config.json). "
                    "Run: bash scripts/setup_cluster.sh --stage model  with HF_TOKEN "
                    "exported for meta-llama/Meta-Llama-3-8B. See docs/ENGINE_II_RUNBOOK.md, step 2."
                ),
            },
            requires,
        )
    if use_adapter and not (Path(ADAPTER) / "adapter_config.json").exists():
        return (
            {
                "status": "not_evaluated",
                "reason": (
                    f"trained adapter not found at {ADAPTER!r} (no adapter_config.json). "
                    "Run: python -m neura_twin.cli train-engine-ii --esconv data/esconv "
                    "--model models/llama3-8b-base --adapter artifacts/adapters/aura "
                    "--out results/engine2 --seed 20261022. See docs/ENGINE_II_RUNBOOK.md, step 4."
                ),
            },
            requires,
        )
    return None, requires


def build_prompts(variant: str) -> list[str]:
    prompts = []
    for scenario in SCENARIOS:
        conditioning = Conditioning(
            variant=variant,
            behavioural_state=scenario["behavioural_state"],
            risk_score=scenario["risk_score"],
            risk_band=scenario["risk_band"],
            metadata={"source": "run_engine2_arms", "scenario_index": SCENARIOS.index(scenario)},
        )
        prompts.append(build_prompt(scenario["user_text"], conditioning))
    return prompts


def lexical_metrics(generations: list[str]) -> dict:
    references = [s["reference"] for s in SCENARIOS]
    return {
        "bleu4": (
            {"status": "evaluated", "value": bleu4(references, generations), "n_pairs": len(generations)}
            if LEXICAL_AVAILABLE
            else not_evaluated(LEXICAL_REASON)
        ),
        "rouge_l": (
            {"status": "evaluated", "value": rouge_l(references, generations), "n_pairs": len(generations)}
            if LEXICAL_AVAILABLE
            else not_evaluated(LEXICAL_REASON)
        ),
        "clinical_claim_rate": (
            clinical_claim_rate(generations)
            if LEXICAL_AVAILABLE
            else not_evaluated(LEXICAL_REASON)
        ),
    }


backend_cache: dict[bool, LocalCausalLMBackend] = {}


def get_backend(use_adapter: bool) -> LocalCausalLMBackend:
    if use_adapter in backend_cache:
        return backend_cache[use_adapter]
    config = GenerationConfig(
        base_model_path=MODEL,
        adapter_path=(ADAPTER if use_adapter else None),
        load_in_4bit=not NO_4BIT,
        seed=SEED,
    )
    backend = LocalCausalLMBackend(config, device=DEVICE)
    backend.load()  # may raise; the caller records it honestly
    backend_cache[use_adapter] = backend
    return backend


arms = []
any_evaluated = False
shared_backend: dict[bool, LocalCausalLMBackend] = {}

for spec in ARM_SPECS:
    arm_name = spec["arm"]
    use_adapter = spec["use_adapter"]
    print(f"==> arm {arm_name}: {spec['description']}", flush=True)

    error, requires = check_inputs(use_adapter)
    record = {
        "arm": arm_name,
        "description": spec["description"],
        "conditioning_variant": spec["variant"],
        "requires": requires,
        "gated_model_required": True,  # all three arms load the gated base
    }
    if error is not None:
        record.update({"status": "not_evaluated", "not_evaluated_reason": error["reason"]})
        arms.append(record)
        print(f"    not_evaluated: {error['reason']}", flush=True)
        continue

    try:
        if use_adapter not in shared_backend:
            shared_backend[use_adapter] = get_backend(use_adapter)
        backend = shared_backend[use_adapter]
        prompts = build_prompts(spec["variant"])
        generations = backend.generate(prompts)
    except BackendUnavailable as exc:
        record.update(
            {
                "status": "not_evaluated",
                "not_evaluated_reason": f"backend unavailable: {exc}",
            }
        )
        arms.append(record)
        print(f"    not_evaluated: backend unavailable: {exc}", flush=True)
        continue
    except Exception as exc:  # pragma: no cover - environment-dependent
        record.update(
            {
                "status": "not_evaluated",
                "not_evaluated_reason": f"generation failed: {type(exc).__name__}: {exc}",
            }
        )
        arms.append(record)
        print(f"    not_evaluated: generation failed: {exc}", flush=True)
        continue

    any_evaluated = True
    record.update(
        {
            "status": "evaluated",
            "backend": backend.describe(),
            "n_prompts": len(prompts),
            "metrics": lexical_metrics(generations)
            | {"perplexity": perplexity(backend, [s["reference"] for s in SCENARIOS])},
            "responses": [
                {
                    "scenario_index": i,
                    "prompt_variant": spec["variant"],
                    "user_text": SCENARIOS[i]["user_text"],
                    "conditioning": (
                        {"behavioural_state": SCENARIOS[i]["behavioural_state"],
                         "risk_score": SCENARIOS[i]["risk_score"],
                         "risk_band": SCENARIOS[i]["risk_band"]}
                        if spec["variant"] == "state_and_risk"
                        else None
                    ),
                    "reference": SCENARIOS[i]["reference"],
                    "generation": generations[i],
                }
                for i in range(len(SCENARIOS))
            ],
        }
    )
    arms.append(record)
    print(f"    evaluated: {len(generations)} generations", flush=True)

report = {
    "experiment": "engine2_three_arm_comparison",
    "date": date.today().isoformat(),
    "generated_at": datetime.now().isoformat(timespec="seconds"),
    "estimand": (
        "generative output of the conditional generator under three arms: "
        "zero-shot base / fine-tuned text-only / fine-tuned AURA-conditioned"
    ),
    "provenance": "real" if any_evaluated else "none",
    "model_path": MODEL,
    "adapter_path": ADAPTER,
    "device": DEVICE,
    "load_in_4bit": not NO_4BIT,
    "seed": SEED,
    "n_scenarios": len(SCENARIOS),
    "template_fingerprint": template_fingerprint(),
    "human_ratings_present": False,
    "notes": [
        "All three arms require the gated meta-llama/Meta-Llama-3-8B weights; "
        "each arm records its own requirements and status.",
        "BLEU-4 and ROUGE-L are computed with neura_twin.generation.evaluate "
        "functions where importable; perplexity only for arms whose model was "
        "actually loaded.",
        "The mock backend is never used by this script; an arm that cannot "
        "load a model is not_evaluated with a reason (decision D-12).",
        "Per decision D-11 the primary generative outcome is a blinded human "
        "rating; these lexical metrics are secondary diagnostics and the "
        "references are the script's own frozen supportive replies.",
        "The deterministic safety harness is run by scripts/run_generation_eval.py, "
        "not here; n_gate_redirects_in_coupling is checked there.",
        "Nothing in this script downloads anything (decision D-21); the base "
        "weights come from scripts/setup_cluster.sh --stage model.",
    ],
    "arms": arms,
}

atomic = None
try:
    from neura_twin.utils.integrity import write_json_atomic as atomic
except Exception:  # pragma: no cover - fall back to a plain write
    pass

if atomic is not None:
    atomic(OUT, report)
else:
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

print(f"==> wrote {OUT}", flush=True)
evaluated = [a["arm"] for a in arms if a["status"] == "evaluated"]
print(f"    evaluated arms: {evaluated or 'NONE'}", flush=True)
if not any_evaluated:
    print(
        "    WARNING: no arm was evaluated (inputs absent or backend "
        "unavailable). The JSON records this honestly with provenance "
        "'none'; it is NOT a result and must not be reported as one.",
        flush=True,
    )
PY

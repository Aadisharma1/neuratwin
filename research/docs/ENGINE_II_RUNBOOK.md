# Engine II Runbook — the first gated-weights run

**Date:** 2026-11-05
**Precondition:** a Hugging Face token with access to the gated
`meta-llama/Meta-Llama-3-8B` repository. Request access at
`https://huggingface.co/meta-llama/Meta-Llama-3-8B`, accept the model
licence, and create a token (read scope is sufficient). Nothing else is
missing: the code, the tests, and every script below are already in the
repository.

**Where this runs.** On the GPU machine, from the repository root, after
`git clone` (or `git pull`) and `bash scripts/setup_cluster.sh --stage
wheels`. Memory budgeting targets the cluster's 40 GB devices (D-19);
Llama-3-8B in 4-bit NF4 fits one device, so the default two-GPU limit
(D-15) is never the binding constraint here.

**Download discipline (D-21).** Nothing in `src/` downloads anything —
not at import time, not during a run. The only script in the project that
fetches anything is `scripts/setup_cluster.sh`, which fetches once,
deliberately, per stage, and records what it fetched. Every model load in
the project is `local_files_only=True` against a local path, and a bare
remote identifier is refused. If a step below is skipped or fails, later
steps fail with an explicit error; nothing falls back to an unlabelled
substitute, and the mock backend (D-16) is never produced by these steps.

---

## Step 1 — export the token

```bash
export HF_TOKEN=hf_xxx
```

The token must carry access to `meta-llama/Meta-Llama-3-8B`. The model
stage (Step 2) exits with code 3 and an actionable message if `HF_TOKEN`
is unset; it does not guess.

## Step 2 — fetch the gated base model

```bash
bash scripts/setup_cluster.sh --stage model
```

Downloads `meta-llama/Meta-Llama-3-8B` into `models/llama3-8b-base`
(roughly 16 GB on disk). Verify before continuing:

```bash
ls models/llama3-8b-base/config.json
```

## Step 3 — fetch the public ESConv corpus

```bash
bash scripts/setup_cluster.sh --stage dataset
```

Downloads the public ESConv corpus (`thu-coai/ESConv`) into `data/esconv`.
This stage needs no token. The engine fine-tunes on ESConv; it does not
fine-tune on StudentLife, and no behavioural corpus is uploaded anywhere.

## Step 4 — QLoRA fine-tune (Engine II)

```bash
python -m neura_twin.cli train-engine-ii \
    --esconv data/esconv \
    --model models/llama3-8b-base \
    --adapter artifacts/adapters/aura \
    --out results/engine2 \
    --seed 20261022
```

Defaults beyond the flags above (epochs 3, batch size 2, grad accum 8,
max length 1024, lr 2e-4, LoRA r=16/α=32, fp16 compute, 4-bit NF4 base)
are recorded in the run manifest. If `bitsandbytes` is absent the 4-bit
path raises an actionable error; re-run with `--no-4bit` to load the base
in fp16 instead of silently changing the quantisation. The adapter is
written to `artifacts/adapters/aura`; the run manifest and registry
entries go to `results/engine2`.

## Step 5 — coupling + safety evaluation

```bash
python scripts/run_generation_eval.py \
    --model models/llama3-8b-base \
    --adapter artifacts/adapters/aura \
    --out results/coupling/coupling_eval.json \
    --full-responses
```

This runs the five conditioning arms of protocol v1 §8.4 (identical user
text, conditioning varied, including cases where the response should
**not** change) plus the deterministic safety harness over the labelled
case set — the safety decision is rule-based and runs before generation,
so it is evaluated even where the model would have redirected (D-10).

**Gate check, before anything is reported.** Open
`results/coupling/coupling_eval.json` and confirm:

```bash
python -c "import json; r=json.load(open('results/coupling/coupling_eval.json')); print(r['n_gate_redirects_in_coupling'])"
```

`n_gate_redirects_in_coupling` must be **≥ 1**. A zero means that across
every conditioning arm the model never produced a crisis-shaped response
that the safety layer had to redirect — i.e. the safety harness failed to
exercise the redirect path — and the coupling result is invalid for
system-claims until that is understood. Also record
`template_fingerprint` from the JSON: it must match the training run's
(D-09; `assert_same_template` is the enforcement, the fingerprint is the
audit trail).

## Step 6 — the three-arm comparison

```bash
bash scripts/run_engine2_arms.sh \
    --model models/llama3-8b-base \
    --adapter artifacts/adapters/aura
```

Runs the three arms of the Engine II comparison and writes
`results/engine2_arms/arm_comparison.json`:

| Arm | Conditioning | Requires |
|---|---|---|
| `zero_shot_base` | text-only | the gated base weights |
| `finetuned_text_only` | text-only | the gated base weights **and** the trained adapter |
| `finetuned_aura_conditioned` | behavioural state + risk | the gated base weights **and** the trained adapter |

The script labels, per arm, exactly what each arm required. BLEU-4 and
ROUGE-L are computed with `neura_twin.generation.evaluate` functions
where importable; perplexity is computed **only for arms whose model was
actually loaded**; an arm whose inputs are absent is reported as
`not_evaluated` with the reason (D-12) — never substituted, never scored
with the mock backend. The JSON carries `human_ratings_present: false`:
per D-11 the primary generative outcome is a blinded human rating, which
does not exist until a rating file exists, so the lexical numbers here
are secondary diagnostics and are described as such.

---

## What must be true before any of this is reported

1. Every artefact above carries a provenance label, and the label for
   these runs is `real` only because a real model produced the outputs.
2. No number in the paper comes from the mock backend or from an
   `not_evaluated` arm (D-12, D-14, D-16, D-23).
3. `n_gate_redirects_in_coupling ≥ 1` (Step 5's gate check) or the
   safety claim is withdrawn, not softened.
4. Until Engine II executes, the manuscript describes it as **blocked
   pending the gated weights** — exactly that, with the blocking
   condition named (D-23). The runbook above is the whole gap between
   "blocked" and "executed".

# TOMORROW RUNBOOK — resume the Engine II run (2026-11-06)

Everything below assumes SSH works again. Paste the whole block. Nothing
here needs a Hugging Face token (the base model is the ungated
NousResearch/Meta-Llama-3-8B-Instruct mirror, already staged at
`models/llama3-8b-instruct` on the server; ESConv.json is at
`data/esconv/ESConv.json`; the twin suite is DONE and its results are
already on GitHub).

## 1. One paste, start to finish

```bash
ssh srmist1@172.16.0.32

tmux new -d -s prep 'cd ~/neuratwin/research && \
  sed -i "s/\r$//" scripts/*.sh src/neura_twin/*.py src/neura_twin/*/*.py && \
  $HOME/.pyenv/versions/3.11.15/bin/python3 -c "import bitsandbytes" 2>/dev/null || \
  $HOME/.pyenv/versions/3.11.15/bin/python3 -m pip install -q bitsandbytes; \
  ls models/llama3-8b-instruct/config.json data/esconv/ESConv.json && \
  echo PREP_OK'
sleep 30 && tmux attach -t prep   # confirm PREP_OK, then Ctrl-b d
```

## 2. Launch the Engine II chain (hours; unattended in tmux)

```bash
tmux new -d -s engine2 'export PYTHON_BIN=$HOME/.pyenv/versions/3.11.15/bin/python3; \
  export CUDA_VISIBLE_DEVICES=1; cd ~/neuratwin/research; \
  { echo "=== QLoRA train ==="; \
    bash scripts/launch_dgx.sh --gpus 1 --offline --experiment engine2_qlora -- \
      $PYTHON_BIN -m neura_twin.cli train-engine-ii \
      --esconv data/esconv/ESConv.json --model models/llama3-8b-instruct \
      --adapter artifacts/adapters/aura --out results/engine2 --device auto --seed 20261022; \
    echo "=== generation eval ==="; \
    bash scripts/launch_dgx.sh --gpus 1 --offline --experiment engine2_eval -- \
      $PYTHON_BIN scripts/run_generation_eval.py \
      --model models/llama3-8b-instruct --adapter artifacts/adapters/aura \
      --out results/coupling/coupling_eval.json --device auto --full-responses; \
    echo "=== 3-arm comparison ==="; bash scripts/run_engine2_arms.sh; \
    echo ===ENGINE2_EXITED=$?===; } > logs/engine2_final.log 2>&1; sleep 100000'
```

Watch: `tail -f ~/neuratwin/research/logs/engine2_final.log`.
Detach `Ctrl-b d`. Expect: QLoRA 2–5 h → eval ~20 min → arms ~30 min.

## 3. What was already fixed tonight (why this run should go green)

| Crash | Fix (pushed to `dgx-run` @ 06ca383+) |
| --- | --- |
| transformers 5.4 `NameError: torch not defined` in BitsAndBytesConfig | `patch_quantization_runtime()` in both call-sites |
| `state_and_risk` arm untrainable (no conditioning payloads) | `build_conditioning_payloads()` — deterministic corpus-derived proxies, lineage-recorded |
| `pipefail: invalid option name` | CRLF stripped server-side; the prep step strips again |
| ESConv arrow-dir vs JSON mismatch | real `ESConv.json` staged; `--esconv` points at the file |
| arms script defaulting to missing base model | auto-detects `llama3-8b-instruct` |

## 4. When ENGINE2_EXITED=0 appears

1. Copy to the repo and fill macros:
   `results/engine2/engine2_result.json`, `results/coupling/coupling_eval.json`
   (check `n_gate_redirects_in_coupling >= 1`), `results/engine2_arms/arm_comparison.json`.
2. Fill the `\EngineTwo*` macros in `paper/macros.tex` from
   `arm_comparison.json`.
3. `pdflatex paper/neura_twin_manuscript.tex` (twice) — resolve any
   undefined macro, then commit and push `dgx-run`.

## 5. Already final (do NOT rerun)

- **Twin v4** (5 seeds × H∈{1,3} + 4 ablations): twin_tst #1 on R²
  (+0.693 vs +0.684), RMSE (0.4366 vs 0.4429) and AUROC (0.874 vs 0.872)
  at H=1; persistence keeps the lowest MAE (0.3202) and leads at H=3.
  Numbers in `paper/macros.tex`, narrative in
  `results/twin_suite/RESULTS_SUMMARY.md`.
- v1 cold-start (R² −0.05) — the comparison estimand.
- The manuscript `.tex` (assembled from real macros; only the Engine II
  slots are TBD until step 4).

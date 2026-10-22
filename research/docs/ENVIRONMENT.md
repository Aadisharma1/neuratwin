# Environment Inventory

Recorded 2026-10-22. This file states what the development machine can and
cannot do, so that no capability is assumed.

## 1. Shell: unavailable to the implementing agent at the start of the session, available to delegated agents and (from 03:0x) to the implementing agent itself

Every command execution path fails identically:

```
spawn C:\Program Files\Git\bin\bash.exe ENOENT
```

Verified for: the agent's own Bash tool (with and without
`dangerouslyDisableSandbox`), background execution, and a delegated
sub-agent. `cmd.exe`, PowerShell, and `bash.exe` at alternative paths are
all unreachable because the tool always spawns the same binary. The binary
file itself exists (confirmed via the file API), so the failure is in the
spawn path, not in the file's absence.

**Consequence, as originally recorded.** No command could be executed at the
start of the session. This changed mid-session: delegated reviewer agents
reported a working shell, and the shell then became available to the
implementing agent as well. The suite, the CPU smoke script and the
preflight have since been executed; their literal output is in
`docs/REVIEW_LOG.md` §3d and the commands are in `docs/REPRODUCIBILITY.md` §4.
The environment section below is retained as the original record.

## 2. Interpreter and packages

| Item | State |
|---|---|
| Python | 3.13 (Anaconda3, `base` env) |
| torch | 2.9.1+cpu — **CPU-only build, no CUDA** |
| numpy | 2.3.5 (the pins target 1.26.4; the code is numpy-2 compatible) |
| pandas / scipy / scikit-learn | 2.3.3 / 1.16.3 / 1.7.2 |
| matplotlib / pytest / PyYAML / mypy / psutil | 3.10.6 / 8.4.2 / 6.0.3 / 1.17.1 / present |
| ruff | present (version not determined) |
| transformers, peft, accelerate, bitsandbytes, datasets, safetensors, huggingface_hub | **absent** → Engine II cannot run here |
| fastapi, uvicorn, httpx | absent (irrelevant: the rebuild has no web layer) |
| GPU | none: the `nvidia` pip namespace is absent and no CUDA Toolkit was found at the standard paths |

## 3. Data and weights

| Artefact | State |
|---|---|
| GLOBEM (any form) | **absent** |
| ESConv | **absent** |
| Llama-3-8B weights | **absent** |
| LoRA adapter | **absent** |
| Synthetic surrogate (in the original project) | present — an oracle fixture, not data |

## 4. The original project

Present and intact at `D:\projects\urop\neura-twin` (backend, frontend,
paper, `firestore.rules`, `README.md`). It is **read-only input** for this
rebuild (decision D-20). It is not under version control, and its
`frontend/node_modules` was never installed, so its `next build` result
could not be re-verified after the move.

One stray artefact was created during this session by a mistyped path and
should be deleted: `C:\Users\Aadi Sharma\OneDrive\Desktop\urop\neura-twin\research\src\neura_twin\forecasting\evaluate.py`
(the file was rewritten to its correct location in the rebuild; the stray
copy and its empty parent directories remain).

## 5. Consequences for the readiness assessment

| Gate | Effect |
|---|---|
| G0 | PASS_WITH_LIMITATIONS — the structure and policies are in place; the environment cannot execute them |
| G3, G4 | The leakage and regression tests are written but **unexecuted**; the "PASS" claims are therefore unavailable |
| G5 | Blocked additionally by the absence of data and weights |
| Everything else | Blocked on the missing artefacts, which no amount of local work can supply |

## 6. What the owner needs to supply

1. Run the commands in `docs/REPRODUCIBILITY.md` §4 and return the results.
2. Authorised GLOBEM (or equivalent) files under `data/raw/`, with the
   assessment schedule.
3. The ESConv release.
4. A licensed local base-model checkpoint.
5. Cluster execution of the preflight and the run cards in
   `docs/GPU_RUNBOOK.md`.
6. A decision on `docs/DECISIONS.md` D-01 (the primary target).

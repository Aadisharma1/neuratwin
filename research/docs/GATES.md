# Acceptance Gates

Machine-readable state for every gate. A gate marked `PASS` means its
evidence requirements were **actually satisfied** — code that merely exists
does not satisfy a runtime gate.

| Gate | State | Evidence | Blocking issue |
|---|---|---|---|
| **G0** Environment and project integrity | `PASS_WITH_LIMITATIONS` | `docs/ENVIRONMENT.md`; project structure created; dependency policy documented; every check invocable via a documented command. A shell **is** available and the suite, the smoke script and the preflight have all been executed | The executing environment violates every dependency pin (see G4) |
| **G1** Data provenance | `BLOCKED` | `docs/DATA_PROVENANCE.md`; `scripts/audit_data.py` implemented | No authorised GLOBEM/ESConv data exists on this machine; the seven channels have no verified source; open item O-01 (the provenance gate has no consumer) |
| **G2** Outcome and temporal validity | `BLOCKED` | `docs/SCIENTIFIC_AUDIT.md` §2; `docs/ADVERSARIAL_SCIENTIFIC_AUDIT.md` §2.1–2.2; `src/neura_twin/data/windows.py` enforces cutoff + horizon and rejects duplicate rows | The original target is a function of the model's own inputs; no independently observed future outcome is available to replace it (decision D-01 is open) |
| **G3** Splitting and leakage resistance | `PASS_WITH_LIMITATIONS` | `src/neura_twin/data/splits.py`; `tests/scientific_validity/test_no_leakage.py`; `tests/scientific_validity/test_metamorphic.py`; six critical defects fixed (ID normalisation, duplicate rejection, cross-participant imputation leak, fraction-key typo, out-of-range flattening, split-key validation). **Suite green: 289 passed, 1 skipped** | The tests are self-tests: they prove the *code* is safe, not that the *data* is |
| **G4** CPU implementation and reliability | `PASS_WITH_LIMITATIONS` | Suite written: 4 unit files, 3 scientific-validity files, 1 integration file. First execution (by a reviewer, before the fixes): **21 failed, 100 passed, 4 errors**; 12 critical defects found and fixed, including one that made the whole project unimportable. After every fix, across three review rounds: **289 passed, 1 skipped, 0 failed** (pytest 8.3.4, Python 3.14.2, torch 2.10.0+cpu, numpy 2.4.2). Exit code 0. The second round found 6 regressions introduced by the round-1 fixes, all corrected. The CPU smoke script exits 0 with "SMOKE GATE PASSED"; the preflight reports "PASSED" with 0 failures | The executed environment violates every pin in `pyproject.toml` (torch 2.10 vs `<2.6`, numpy 2.4 vs `<2.3`); the suite must be re-run in a venv that satisfies the pins before the results are treated as authoritative |
| **G5** DGX execution readiness | `BLOCKED` | `scripts/preflight.py` (CPU + GPU checks), `scripts/launch_dgx.sh` (now narrows an oversized allocation to two devices and uses an atomic `mkdir` lock), `scripts/launch_dgx.slurm`, `docs/GPU_RUNBOOK.md` | Requires the human to execute the preflight on the cluster; also blocked by G1 (no data) and G1/G5 (no model weights); open items O-05, O-15 |
| **G6** Experimental validity | `NOT_STARTED` | `docs/EXPERIMENT_PROTOCOL.md` and `docs/STATISTICAL_ANALYSIS_PLAN.md` are frozen; the run registry enforces provenance labelling and the verifier now checks the manifest hash, provenance, completion checklist, participant partition, and recomputed metrics | Requires P0–P1 to execute |
| **G7** Statistical and scientific review | `PASS_WITH_LIMITATIONS` | **Six** independent reviews completed (methodology, data engineering, time-series ML, statistics, LLM/safety, red team) plus a **second round** over the fixed code; three of the reviewers executed the suite. `docs/REVIEW_LOG.md` records every finding, its disposition, the fix-induced regressions, and the literal verification output | 18 open items remain, of which O-01 (provenance enforcement) and O-10 (the Engine II trainer) are the substantive ones |
| **G8** Engineering readiness | `NOT_STARTED` | — | Depends on G4 and G7 |

**Passing G8 does not authorise writing a paper.** The manuscript lock
remains in force until the exact approval phrase is supplied by the project
owner.

## State vocabulary

`NOT_STARTED` · `IN_PROGRESS` · `PASS` · `PASS_WITH_LIMITATIONS` ·
`BLOCKED` · `FAIL` · `NOT_APPLICABLE`

## Critical blockers (a project with any of these open is not ready)

1. **G2 — no valid future outcome.** The primary forecasting experiment
   cannot be defined until an independently measured outcome is available
   in valid temporal form. Requires a decision from the project owner
   (see `docs/DECISIONS.md` D-01).
2. **G1 — no authorised data.** Nothing about the seven channels can be
   verified. Requires authorised local files.
3. **G4 — the test suite has never been executed.** The environment has no
   shell; every test in this repository is currently unverified. The exact
   command is in `docs/REPRODUCIBILITY.md` §4.
4. **G5 — no cluster access.** Every hardware statement in this project is
   unverified by construction.
5. **Model weights absent.** The Llama-3 base and any adapter are not
   present; Engine II is untested beyond its interface.

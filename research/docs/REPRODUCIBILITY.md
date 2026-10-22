# Reproducibility

## 1. What is reproducible, and what is not

| Property | Status | How |
|---|---|---|
| The synthetic fixture data | **Deterministic** | `SyntheticConfig.seed`; `numpy.random.default_rng` / `random.Random` with a fixed seed |
| The participant / conversation split | **Deterministic** | Stable hash of the identifier under a recorded salt; independent of file order and population size |
| The fitted preprocessor | **Deterministic** | Derived from training rows only; serialised into the run manifest |
| Window construction | **Deterministic** | A pure function of the observations and the configuration |
| The baseline fits (ridge, mean, persistence) | **Deterministic** | Closed-form arithmetic; no RNG |
| Neural training | **Reproducible up to GPU nondeterminism** | Seeds are set for Python, NumPy, and torch; `use_deterministic_algorithms(True, warn_only=True)` and cuDNN determinism are requested. Residual nondeterminism is recorded in `EnvironmentReport.deterministic_limits` and is not hidden |
| The safety classifier | **Deterministic** | Rule-based; no RNG, no model |
| The verifier | **Deterministic** | Recomputes metrics from saved predictions |

## 2. Provenance recorded for every run

`RunRecord` (see `src/neura_twin/experiments/runner.py`) captures: run ID,
experiment, seed, status, start/end timestamps, elapsed seconds,
configuration hash, split fingerprint, dataset manifest hash, code revision,
environment capture (Python, platform, package versions, torch/CUDA/cuDNN
versions, device names and memory, determinism limits), per-seed metrics,
artefact paths, warnings, error text, and the data provenance label.

`scripts/verify_results.py` independently recomputes every reported metric
from the saved predictions and checks them against the manifest.

## 3. Environment capture

`python scripts/preflight.py --cpu` writes `results/preflight.json` with the
full environment description. Run it on the same machine that produced a
result and keep the file alongside it.

## 4. The exact commands

**These have now been executed** (the agent's shell recovered mid-session).
The recorded result of the suite is (after the master continuation):

```
python -m pytest tests/ -q
289 passed, 1 skipped, 3 warnings in 40.29s      (exit code 0)
```

reproduced identically on a second run. The CPU smoke script exits 0 with
"SMOKE GATE PASSED"; the preflight reports "PASSED" with 0 failures.

**One caveat, and it matters.** The environment that produced those numbers
does **not** satisfy the project's own pins: torch 2.10.0+cpu (declared
`>=2.4,<2.6`), numpy 2.4.2 (declared `>=1.24,<2.3`), scikit-learn 1.8.0
(declared `<1.7`), scipy 1.17.0 (declared `<1.15`), and `mypy` /
`pytest-cov` are not installed at all. The suite passes on an
*unsupported* version combination. Please re-run the commands below in a
venv that satisfies the pins before the results are treated as authoritative.

```bash
# 1. environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements/core.txt
pip install -e ".[baselines,plots,config,dev]"

# 2. the full suite (unit + integration + scientific_validity)
python -m pytest tests/ -q

# 3. with coverage over the critical paths
python -m pytest tests/ --cov=neura_twin --cov-report=term-missing

# 4. static checks
ruff check src tests scripts
mypy src/neura_twin

# 5. the end-to-end pipeline on synthetic fixtures
python scripts/run_cpu_smoke.py --out results/smoke

# 6. the environment inventory
python scripts/preflight.py --cpu --out results/preflight.json
```

**What to return:** the exit status and the final summary line of each
command, plus any failure output in full. A summary of the pytest run
(the counts per test file) is enough; please do not paste the whole log
unless a failure needs it.

## 5. Reproducing a specific result

1. Read the run manifest: `results/<run_id>.manifest.json`.
2. Check `config_hash`, `split_fingerprint`, and `dataset_manifest_hash`
   against the current configuration and split. A mismatch means the run
   belongs to a different protocol.
3. Re-run the command recorded in `run_context.env` with the same seed.
4. Compare the recomputed metrics with `scripts/verify_results.py`.

## 6. What would falsify a result

* `scripts/verify_results.py` reporting a metric mismatch.
* A re-run of the same seed producing a materially different metric
  (beyond the recorded nondeterminism).
* A participant appearing in two partitions of the split manifest.
* A changed source file that no longer matches the recorded dataset
  manifest hash.
* A test in `tests/scientific_validity/` that fails after a change.

Each of these is a hard stop, not a warning.

## 7. Version pinning

`requirements/core.txt` pins `torch==2.4.1` and `numpy==1.26.4`;
`requirements/gpu.txt` adds the CUDA 12.1 index; `requirements/optional_llm.txt`
pins the Engine II stack. The **development** machine currently has
torch 2.9.1+cpu and numpy 2.3.5, which does **not** match the pins — the
code is written to work with both (numpy 2 compatible, torch 2.4+ AMP API),
but the pinned versions are the ones the cluster should use.

## 8. Randomness inventory

| Source | Seeded by | Note |
|---|---|---|
| Python `random` | `seed_everything` | |
| NumPy | `seed_everything` | |
| torch CPU/CUDA | `seed_everything` | |
| DataLoader shuffling | a dedicated `torch.Generator` seeded per run | keeps the batch order reproducible |
| Cluster bootstrap | a `random.Random` seeded from the run seed | recorded in the output's `unit` field |
| Synthetic generator | `SyntheticConfig.seed` | |

# Offline and License Audit

**Posture.** The runtime requires no paid API, no hosted inference, no
telemetry, and no network access. Data and weights are transferred by an
authorised human and used locally.

Three questions are kept distinct, because passing one does not imply
passing the others:

1. Is the software free to obtain?
2. Is its licence compatible with the intended research use?
3. Are the data and weights legally and practically available?

## 1. Core runtime (required)

| Package | Version | Licence | Purpose | Required? | Network at runtime? | Fallback |
|---|---|---|---|---|---|---|
| torch | 2.4.1 | BSD-3-Clause | Engine I tensors, training, inference | Yes (for the modelling code) | No | The data layer, audits, and statistics run numpy-only |
| numpy | 1.26.4 | BSD-3-Clause | Arrays, linear algebra | Yes | No | None needed |

## 2. Optional extras

| Package | Version | Licence | Purpose | Fallback when absent |
|---|---|---|---|---|
| scikit-learn | ≥1.3,<1.7 | BSD-3-Clause | Gradient-boosted tree baseline | The ridge/mean/persistence baselines cover the comparison; the tree baseline raises a message naming the missing package |
| scipy | ≥1.10,<1.15 | BSD-3-Clause | Statistical utilities | Pure-numpy implementations are used for the bootstrap and metrics |
| pandas | optional | BSD-3-Clause | Tabular convenience | The auditor uses the standard-library `csv` module |
| matplotlib | optional | PSF-based | Result plots | Plots are never required for a computation |
| PyYAML | optional | MIT | YAML configuration overlays | The dataclass defaults in `config.py` are a complete, valid configuration |
| pytest | ≥8.0 | MIT | Test execution | n/a (development only) |
| ruff | ≥0.5 | MIT | Linting | n/a |
| mypy | ≥1.10 | MIT | Type checking | n/a |

## 3. Engine II (optional; absent in this environment)

| Package | Version | Licence | Purpose | Fallback |
|---|---|---|---|---|
| transformers | 4.44.2 | Apache-2.0 | Tokenizer, model loading, generation | `neura_twin.generation.model` exposes a tagged mock backend |
| peft | 0.12.0 | Apache-2.0 | LoRA adapters | No adapter training; the interface is untested beyond mocks |
| accelerate | 0.33.0 | Apache-2.0 | Distributed launch helpers | Single-process training works without it |
| bitsandbytes | 0.43.3 | BSD-3-Clause (with a BSD-3 notice) | 4-bit NF4 quantisation | Falls back to a non-quantised load; the change is recorded in the run manifest |
| datasets | 2.21.0 | Apache-2.0 | Dataset loading | ESConv is read directly from JSON/JSONL by this project |
| safetensors | 0.4.5 | Apache-2.0 | Safe weight loading | n/a |

**Licence note.** The model *weights* carry their own licence, separate from
the libraries. `meta-llama/Meta-Llama-3-8B` is distributed under the Llama
Community Licence, which is **not** an OSI-approved open-source licence and
imposes an acceptable-use policy and a naming/attribution requirement. Its
use here is permitted only if that licence's terms are satisfied for the
intended use; confirmation is required before the weights are transferred
and is recorded in the run manifest. A different base model may be used, but
it must be recorded as a *different* experiment, never as the same one.

## 4. Data licences

| Artefact | Access | Note |
|---|---|---|
| GLOBEM | Registered access, data-use agreement | Not fetched automatically. Requires an authorised human to place the files locally. |
| ESConv | Public research release | Same: transferred by a human, never downloaded at run time. |

No dataset is downloaded, re-hosted, or redistributed by this project.

## 5. Runtime offline guarantees

* `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`,
  `HF_HUB_DISABLE_TELEMETRY=1` are exported by `scripts/launch_dgx.sh`
  under `--offline`.
* Model loading uses `local_files_only=True` and
  `trust_remote_code=False`; a remote repository identifier is rejected
  outright by `LocalCausalLMBackend.__init__`.
* `NO_PROXY='*'` is exported with `--offline`.
* No module in `src/` imports `requests` or `httpx`.
* No experiment uses a hosted model. The GPT-3.5 comparison from the
  original manuscript is **excluded** from the protocol: it requires a paid
  API and is not reproducible offline. If it is ever run, it must be
  reported as a non-reproducible external reference, never as a project
  result.

## 6. Installation procedure for an air-gapped cluster

1. On a staging host with internet access:
   `pip download -r requirements/gpu.txt -r requirements/optional_llm.txt -d wheels/`
2. Transfer `wheels/`, the authorised `data/raw/`, and the licensed model
   directory to the cluster.
3. On the cluster:
   `pip install --no-index --find-links=wheels -r requirements/gpu.txt`
   and `pip install --no-index --find-links=wheels -r requirements/optional_llm.txt`.
4. Verify with `python scripts/preflight.py --cpu` that no import attempts a
   network call, and with `pip check` that the environment is consistent.

## 7. Known compatibility limitations

* The pins target numpy 1.26 and torch 2.4.1; the development machine has
  numpy 2.3.5 and torch 2.9.1+cpu. The code avoids APIs removed in numpy 2
  and uses the torch ≥2.4 AMP API, but the pinned versions are the ones the
  cluster should use.
* `bitsandbytes` requires a CUDA device; on a CPU-only machine the
  quantisation path is unavailable and the backend reports it rather than
  silently loading an unquantised model.
* Exact GPU bitwise determinism is not guaranteed; the residual
  nondeterminism is enumerated in `EnvironmentReport.deterministic_limits`
  and reported with every result.

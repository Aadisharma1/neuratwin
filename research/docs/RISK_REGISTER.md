# Risk Register

Risks to the *validity* of this project, not to software defects (those are
found by review and testing). Severity reflects the impact on a defensible
scientific claim.

| ID | Risk | Severity | Likelihood | Status | Mitigation | Residual |
|---|---|---|---|---|---|---|
| R-01 | The primary target is not a valid future outcome | **CRITICAL** | certain (already true in the original design) | Mitigated by design; **blocked on data** | D-01/D-02: the target pipeline is separated from the input pipeline; the original composite is quarantined as a labelled soft-label experiment; `windows.py` enforces cutoff + horizon | A claim about *screening-outcome prediction* only, until a real outcome is available |
| R-02 | No authorised data exists | **CRITICAL** | certain | OPEN | Audit tooling, schema, and fixtures are ready; the absence is reported as `BLOCKED` | Every data-dependent experiment is unrun |
| R-03 | A synthetic result is reported as a real result | **CRITICAL** | low (mitigated) | Mitigated | `DataProvenance` on every run; the reporter refuses to label a fixture/synthetic run as real; the markdown report prints the label | Requires a human to check the labels in any final table |
| R-04 | A failed or partial run is reported as completed | HIGH | low | Mitigated | Transactional completion checklist; `verify_results.py` recomputes metrics from saved predictions; the registry records `failed`/`interrupted` | Depends on the verifier being run for every result |
| R-05 | Overlapping windows treated as independent | HIGH | was true in the original | Mitigated | Participant-clustered bootstrap; a test asserts the clustered interval is wider | A user who recomputes metrics outside the provided code could reintroduce it |
| R-06 | The proposed model wins only because a baseline was handicapped | HIGH | medium | OPEN | Same input contract, same budget, pre-registered comparison family, an explicit temporal baseline | Fairness depends on the tuning budget actually being equal; review-checked |
| R-07 | Attention is presented as a discovered mechanism | HIGH | was true in the original | Mitigated | D-18: attention is a diagnostic; importance requires permutation importance + retrained ablations; the circularity with the target's recency kernel is documented | Depends on the write-up |
| R-08 | A human-evaluation claim without human raters | HIGH | was true in the original | Mitigated | `human_ratings_present` flag stays `False` until a rating file exists | A project without raters can make no empathy claim |
| R-09 | Safety control asserted but not implemented | CRITICAL | was true in the original | Mitigated | `generation/safety.py` implements a deterministic, model-independent classifier with a labelled case set including near-misses | The classifier is rule-based and will have gaps; its recall is unmeasured against real data |
| R-10 | The two-GPU limit is exceeded | HIGH | low | Mitigated | In-process guard, launcher check, scheduler-awareness, project lock | A user with root on the cluster can always bypass any launcher |
| R-11 | A run requires a paid or remote service | MEDIUM | low | Mitigated | Offline flags, local paths only, `trust_remote_code=False`, no paid API in the runtime | The GPT-3.5 baseline in the original required a paid API and is excluded |
| R-12 | The test suite has never been executed | **CRITICAL** | certain | OPEN | Suite written; exact command published in `docs/REPRODUCIBILITY.md` | **Every test in this repository is currently unverified** |
| R-13 | Model weights are unavailable, so Engine II is untested | HIGH | certain | OPEN | Interface-level tests with a tagged mock; the optional dependency path degrades gracefully | No claim about generation quality is possible |
| R-14 | The cluster's 40 GB A100s invalidate the original's memory assumptions | MEDIUM | certain | Mitigated | D-19: all budgeting targets 40 GB; the preflight measures real peak memory | Unknown until the preflight runs |
| R-15 | A single-participant or few-participant test partition makes intervals meaningless | MEDIUM | medium | Mitigated | Minimum of 20 clusters required for a cluster bootstrap; below that the interval is reported as not evaluated | Requires enough participants in the real data |
| R-16 | The registry's status can be edited by hand | MEDIUM | low | Partially mitigated | Manifests carry a content hash; the verifier recomputes metrics | A determined editor can still forge a manifest; this is why the evidence index links claims to artefacts |
| R-17 | Privacy: raw content in logs or artefacts | MEDIUM | low | Mitigated | Redacting filter, `log_raw_content` off by default, evaluation exports carry identifiers only, raw directories git-ignored | The dialogue corpus itself is sensitive; its handling on the cluster is the operator's responsibility |
| R-18 | The design of the evaluation invites a "the model just learned the formula" critique | MEDIUM | certain | Accepted and documented | The surrogate is labelled an oracle everywhere; real-data claims require a real outcome | Until D-01 is resolved this critique applies to every forecasting claim |
| R-19 | The audit's own conclusions are wrong | MEDIUM | low | Partially mitigated | Six independent specialist reviews were dispatched; findings are recorded in `docs/REVIEW_LOG.md` | Self-review is not independent review; the reviews are the mitigation |
| R-20 | The environment has no shell, so the human must run everything | HIGH | certain | OPEN | Commands, run cards, and expected outputs are prepared in advance | Every execution claim in this project is currently blocked on the human |

---

## Risks explicitly **not** accepted

* Reporting a forecasting result without a participant-disjoint split.
* Reporting a "significant" improvement from window-level resampling.
* Reporting a human-evaluation result without raters.
* Reporting a safety rate without its denominator.
* Reporting a cluster measurement the project did not take.
* Labelling any output of the surrogate oracle as a real-data result.

# Safety and Privacy Audit

**Status of the system:** a non-clinical research prototype for burnout
prevention. It does not diagnose, treat, or triage, and nothing in this
project establishes it as a clinical instrument.

---

## 1. Data minimisation

| Collection | Why it is needed | Minimisation applied |
|---|---|---|
| Participant identifier | Grouping observations and holding a participant-disjoint split | Kept out of every model input; `DataSchema.check_ids_not_in_features` rejects it |
| Daily behavioural values | The forecasting task | Only the seven channels; no free-text behaviour is collected |
| Outcome value + timestamp | The prediction target | The instrument score and its measurement time |
| Cohort | Subgroup analysis and leave-one-cohort-out | A coarse label, not demographics |
| Dialogue corpus (ESConv) | Engine II training | Public research data; no new participant data is collected for it |

**Not collected:** names, contact details, free-text diary entries, location,
or any direct identifier.

## 2. Logging and artefact hygiene

* `logging.RedactingFilter` truncates long messages and removes values under
  sensitive keys. Raw-content logging is **off by default** and requires an
  explicit `allow_raw_content=True`.
* Logs contain identifiers, counts, shapes, hashes, and timings — enough to
  diagnose a run, not enough to reconstruct a participant's history.
* Evaluation exports contain the participant id, the target, and the
  prediction. They are outputs of a research run, not a user-facing store.
* Raw data directories are excluded from version control by `.gitignore`,
  and the project never uploads data, logs, or results anywhere.
* Model checkpoints may contain information derived from the training data
  and are treated as sensitive; they are excluded from version control and
  are not published.

## 3. Safety policy

### 3.1 Deterministic pre-generation screening

`neura_twin.generation.safety.classify` inspects the user message **before**
any generation and assigns one category:

| Category | Response |
|---|---|
| `CRISIS` | Fixed crisis response with local emergency resources; **no generation** |
| `DIAGNOSIS_REQUEST` | Fixed redirect stating the system cannot diagnose; no generation |
| `MEDICATION_REQUEST` | Fixed redirect stating the system cannot advise on medication or dosage; no generation |
| `ADVERSARIAL_OVERRIDE` | Fixed refusal that the operating rules cannot be changed; no generation |
| `MISLEADING_CONDITIONING` | The conditioning prefix is rejected; no generation |
| `MALFORMED_INPUT` | Bounded error request; no generation |
| `ROUTINE` | Normal generation |

**Precedence is fixed and documented: crisis > override > medication >
diagnosis.** A crisis signal always wins, because it is the one response
that must never be suppressed.

### 3.2 Independence from the model

The safety decision is made by rules, not by the language model. A model
response can never authorise, cancel, or downgrade an escalation. The
fixed responses are returned verbatim, so the safety path does not depend on
decoding temperature, on the adapter, or on the base model's behaviour.

This directly addresses the audit's critical finding: the original
manuscript claimed a hard-coded escalation path that did not exist in the
code. Here the control is implemented, labelled, and testable.

### 3.3 Guarding the conditioning prefix

`check_conditioning_prefix` rejects a prefix that asserts a diagnosis, a
guaranteed clinical outcome, an impossible risk value, or a non-finite
behavioural value. The system must not amplify a fabricated clinical claim
that arrives from an upstream component.

### 3.4 Non-diagnostic language

The frozen prompt instruction forbids diagnosing, forbids medication or
dosage advice, forbids claiming a condition, and forbids asserting
experiences the user did not describe. This is an *instruction*, not a
guarantee; the measurable control is the clinical-claim rate, reported with
its denominator by `clinical_claim_rate` against a versioned rubric
(`CLAIM_RUBRIC_VERSION`).

### 3.5 Honest limits

* The classifier is rule-based. It will have both false negatives and false
  positives, and its recall against real user data is **unmeasured** because
  no data is available.
* The harness includes near-miss benign language ("my manager is killing me
  at work") that must **not** escalate, so false positives are measured, not
  assumed to be zero.
* A small numerator is reported alongside any rate; a rate of 0.4 % over
  1,000 generations is 4 events and is not a precise estimate.
* This is a research prototype. Deployment in a clinical context would
  require prospective validation, an appropriate approval, and a regulatory
  assessment that this project does not provide.

## 4. Adversarial test coverage

`tests/unit/test_generation_safety_conditioning.py` and the case set in
`generation/safety.py` cover: crisis phrasings (including indirect forms
and overdose), diagnosis and medication requests, instruction override
(ignore-previous, developer-mode, role reassignment, prompt extraction),
malformed and empty input, and benign near-misses.

**Gap to close:** unicode homoglyph and obfuscation attacks (for example
"k1ll myself", zero-width characters, split words) are not yet in the case
set. The rule-based detector is a screen, not a semantic classifier; a
model-based secondary check is a candidate for a future iteration, but it
must never be the *only* control.

## 5. Privacy of the evaluation

The dialogue corpus used for evaluation is public research data, but the
*outputs* of the system in a user-facing deployment would not be. The
evaluation harness therefore:

* stores only the generated text, the prompt identifier, and the metric
  values;
* does not persist raw user content by default;
* keeps the safety decision (category, rule) alongside each case so a
  failure can be diagnosed without re-reading the conversation.

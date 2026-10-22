# Data directories

**Nothing in this directory is committed.** Raw data is excluded by
`.gitignore`, and the project never uploads data anywhere.

```
data/
├── raw/        authorised source files, exactly as supplied (never modified)
├── processed/  derived arrays produced by the pipeline
└── manifests/  provenance manifests, split manifests, audit reports
```

## Placing data

1. Obtain the data through the provider's own access process (GLOBEM
   requires a registered data-use agreement).
2. Copy the files into `data/raw/` preserving the original layout.
3. Run the audit:

   ```bash
   python scripts/audit_data.py data/raw --out results/data_audit.json
   ```

4. The audit writes a provenance manifest into `data/manifests/`. Its hash
   is recorded in every run manifest, so a changed source file invalidates
   the derived data.

## Rules

* Raw files are **read-only**. The audit and the pipeline never write to
  `data/raw/`.
* No data leaves the machine. No upload, no telemetry, no remote model
  download during a run.
* Any file placed here is treated as sensitive: identifiers stay out of
  model inputs, and logs record counts and hashes rather than records.
* Derived files under `data/processed/` are reproducible from `raw/` plus
  the recorded code revision; they are regenerable and are not committed.

## Current state

Empty. No authorised dataset is present in this environment, so every
data-dependent experiment is `BLOCKED` — see `docs/DATA_PROVENANCE.md`.
The only dataset-shaped artefact anywhere in the project is the synthetic
oracle in `src/neura_twin/data/synthetic.py`, which is a test fixture and
is labelled as such in every result that touches it.

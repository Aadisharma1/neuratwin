#!/usr/bin/env python
"""Ingest the StudentLife corpus into the project's observation format.

    python scripts/ingest_studentlife.py                 # download + ingest
    python scripts/ingest_studentlife.py --source data/studentlife   # ingest only

StudentLife (Wang et al., UbiComp 2014) is a public corpus: 60 undergraduate
students' phone logs with daily self-reported stress EMAs. It is the
executed instantiation of the study's screening-outcome task because GLOBEM
is under a registered data-use agreement this project does not hold.

What this script writes, in order:

1. ``data/studentlife/``            the downloaded daily-aggregate CSVs;
2. ``data/processed/observations.jsonl``  one participant-day record per line;
3. ``data/manifests/provenance.json``     the provenance manifest the gate reads;
4. ``data/manifests/dataset_fingerprint.txt`` the corpus content hash;
5. ``data/processed/split_manifest.json`` the stable participant partition.

Nothing here trains anything. The forecasting suite refuses to start until
the manifest and the split manifest exist and pass the provenance gate.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from neura_twin.data.provenance import (  # noqa: E402
    DatasetKind,
    DatasetProvenance,
    FeatureProvenance,
)
from neura_twin.data.splits import assign_participants, save_split_manifest  # noqa: E402
from neura_twin.data.studentlife import (  # noqa: E402
    download_studentlife,
    build_studentlife_schema,
    load_studentlife_observations,
)
from neura_twin.utils.integrity import hash_directory, write_json_atomic  # noqa: E402
from neura_twin.utils.logging import configure_logging, get_logger  # noqa: E402

LOGGER = get_logger("ingest.studentlife")

# The same salt and fractions the forecasting suite uses, so the manifest
# written here and the partition recomputed there agree.
SPLIT_SALT = "neura_twin_research/v1"
SPLIT_FRACTIONS = {"train": 0.70, "validation": 0.10, "test": 0.20}


def observation_record(observation) -> dict:
    """The flat JSONL record ``to_observation`` reads back."""
    record = {
        "participant_id": observation.participant_id,
        "timestamp": observation.timestamp.isoformat(),
    }
    record.update({name: observation.features.get(name) for name in observation.features})
    if observation.outcome_value is not None:
        record["outcome_value"] = observation.outcome_value
    if observation.outcome_timestamp is not None:
        record["outcome_timestamp"] = observation.outcome_timestamp.isoformat()
    if observation.cohort:
        record["cohort"] = observation.cohort
    if observation.source:
        record["source"] = observation.source
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        default="data/studentlife",
        help="directory holding (or receiving) the per-student CSVs",
    )
    parser.add_argument(
        "--download",
        dest="download",
        action="store_true",
        default=True,
        help="download missing per-student CSVs from the public mirror",
    )
    parser.add_argument(
        "--no-download",
        dest="download",
        action="store_false",
        help="ingest only; never touch the network",
    )
    parser.add_argument(
        "--out",
        default="data/processed/observations.jsonl",
        help="where the observation records are written",
    )
    parser.add_argument(
        "--manifest",
        default="data/manifests/provenance.json",
        help="where the provenance manifest is written",
    )
    parser.add_argument(
        "--split-manifest",
        default="data/processed/split_manifest.json",
        help="where the split manifest is written",
    )
    args = parser.parse_args(argv)

    configure_logging("INFO")
    source = Path(args.source)
    schema = build_studentlife_schema()

    if args.download and not any(source.glob("*.csv")):
        LOGGER.info("downloading the StudentLife corpus into %s", source)
        written = download_studentlife(source)
        LOGGER.info("downloaded %d student files", len(written))

    observations = load_studentlife_observations(source)
    participants = sorted({o.participant_id for o in observations})
    if not observations:
        print(
            f"ERROR: no usable observations under {source}; nothing ingested.",
            file=sys.stderr,
        )
        return 2

    # 2 — observations.jsonl ------------------------------------------------
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for observation in observations:
            handle.write(json.dumps(observation_record(observation)) + "\n")

    # 3-4 — provenance manifest + fingerprint -------------------------------
    fingerprint = hash_directory(source, pattern="*.csv")
    manifest = DatasetProvenance(
        dataset_id="studentlife",
        dataset_version="2014-public-mirror",
        kind=DatasetKind.REAL,
        fingerprint=fingerprint,
        schema_version=schema.version,
        features={
            spec.name: FeatureProvenance(
                name=spec.name,
                source_file=spec.source_id,
                units=spec.unit,
                documented=True,
                verified=spec.provenance_verified,
                notes=spec.description,
            )
            for spec in schema.features
        },
        outcome_name=schema.outcome.name,
        outcome_instrument=schema.outcome.instrument,
        licence="public research corpus (Wang et al., UbiComp 2014)",
        n_participants=len(participants),
        n_observations=len(observations),
        notes=(
            "StudentLife daily aggregates: phone-sensor channel statistics "
            "with a daily stress EMA outcome (1-4). A screening-outcome "
            "study, not a clinical one."
        ),
    )
    manifest_path = write_json_atomic(Path(args.manifest), manifest.to_dict())
    fingerprint_path = manifest_path.parent / "dataset_fingerprint.txt"
    fingerprint_path.parent.mkdir(parents=True, exist_ok=True)
    fingerprint_path.write_text(fingerprint + "\n", encoding="utf-8")

    # 5 — the stable participant split ---------------------------------------
    split = assign_participants(participants, SPLIT_FRACTIONS, salt=SPLIT_SALT)
    save_split_manifest(Path(args.split_manifest), split)
    partition_counts = split.counts()

    summary = {
        "dataset": "studentlife",
        "kind": DatasetKind.REAL,
        "fingerprint": fingerprint,
        "n_participants": len(participants),
        "n_observations": len(observations),
        "n_outcome_days": sum(
            1 for o in observations if o.outcome_value is not None
        ),
        "features": list(schema.feature_names),
        "outcome": schema.outcome.name,
        "observations_file": str(out_path),
        "provenance_manifest": str(manifest_path),
        "split_manifest": str(args.split_manifest),
        "split_counts": partition_counts,
    }
    write_json_atomic(Path("results/ingest_studentlife.json"), summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

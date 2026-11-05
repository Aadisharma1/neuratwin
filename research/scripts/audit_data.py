#!/usr/bin/env python
"""Inventory a raw data directory and emit a provenance manifest.

    python scripts/audit_data.py data/raw --out results/data_audit.json

The script never modifies the input data. It reports, for every file: size,
content hash, format, row count, and a per-column profile (type, missingness,
range, uniqueness). It then reports, for every schema feature, whether a
matching column was found and whether its provenance is documented.

Features that cannot be traced are reported as unverified and are therefore
excluded from a primary analysis. Nothing is invented to satisfy a schema.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from neura_twin.data.audit import audit_directory  # noqa: E402
from neura_twin.data.provenance import (  # noqa: E402
    DatasetKind,
    build_manifest_from_audit,
    save_provenance_manifest,
)
from neura_twin.data.schema import (  # noqa: E402
    default_behavioural_schema,
    to_observation,
    validate_observations,
)
from neura_twin.utils.integrity import hash_file, write_json_atomic  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="directory (or file) to audit")
    parser.add_argument("--out", default="results/data_audit.json")
    parser.add_argument(
        "--observations",
        default=None,
        help="optional JSON/JSONL file of parsed observations to validate",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="also write a provenance manifest here (the gate requires one)",
    )
    parser.add_argument("--dataset-id", default="local-dataset")
    parser.add_argument("--dataset-version", default="unversioned")
    parser.add_argument(
        "--kind",
        default=DatasetKind.REAL,
        choices=list(DatasetKind.ALL),
        help="what the dataset actually is; a fixture must say so",
    )
    args = parser.parse_args(argv)

    report: dict = {"audit": audit_directory(args.path)}

    if args.observations:
        source = Path(args.observations)
        schema = default_behavioural_schema()
        records = []
        if source.suffix.lower() == ".jsonl":
            rows = [
                json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()
            ]
        else:
            payload = json.loads(source.read_text(encoding="utf-8"))
            rows = payload if isinstance(payload, list) else [payload]
        errors = 0
        for index, row in enumerate(rows):
            try:
                records.append(to_observation(row, schema))
            except Exception as exc:  # noqa: BLE001 - reported, not raised
                errors += 1
                report.setdefault("record_errors", []).append(
                    {"index": index, "error": f"{type(exc).__name__}: {exc}"}
                )
        validation = validate_observations(records, schema)
        report["validation"] = validation
        report["feature_provenance"] = feature_provenance(
            records, schema, report["audit"]["profiles"]
        )

    write_json_atomic(Path(args.out), report)
    print(f"audit written to {args.out}")

    if args.manifest:
        manifest = build_manifest_from_audit(
            report,
            dataset_id=args.dataset_id,
            dataset_version=args.dataset_version,
            kind=args.kind,
            fingerprint=hash_file(Path(args.out)),
            schema_version=report.get("schema_version", "1.0.0"),
            outcome_name=(
                (report.get("validation") or {}).get("outcome_name") or "phq4_total"
            ),
            outcome_instrument="PHQ-4",
        )
        save_provenance_manifest(args.manifest, manifest)
        print(f"provenance manifest written to {args.manifest}")
        if manifest.unverified_features():
            print(
                "  WARNING: unverified features (a primary run is refused "
                "while these remain): "
                + ", ".join(manifest.unverified_features())
            )
    if "feature_provenance" in report:
        provenance = report["feature_provenance"]
        print(
            f"verified features: {provenance['usable_in_primary_analysis'] or 'none'}"
        )
        print(f"unverified features: {provenance['unverified_features']}")
    return 0


def feature_provenance(records, schema, profiles):
    from neura_twin.data.audit import feature_provenance_report

    return feature_provenance_report(records, schema, file_profiles=profiles)


if __name__ == "__main__":
    raise SystemExit(main())

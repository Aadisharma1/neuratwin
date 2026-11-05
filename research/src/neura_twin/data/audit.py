"""Data auditing: inventory raw inputs and verify feature provenance.

The audit answers, for every candidate feature, the questions the directive
requires: which file and column it came from, what its units and range are,
how much is missing, and whether the source is documented and authorised.

Crucially, a feature that cannot be traced is reported as ``unverified`` and
is therefore excluded from the primary analysis. Nothing is imputed into
existence to satisfy a seven-column shape.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from neura_twin.data.schema import DataSchema, Observation
from neura_twin.utils.integrity import build_manifest, hash_file

# File formats the auditor understands. Anything else is reported as
# "unsupported" rather than guessed at.
CSV_SUFFIXES = {".csv", ".tsv"}
JSONL_SUFFIXES = {".jsonl", ".ndjson"}
JSON_SUFFIXES = {".json"}
NPZ_SUFFIXES = {".npz"}


@dataclass
class ColumnProfile:
    """Per-column profile of a tabular file."""

    name: str
    inferred_type: str
    n_present: int
    n_missing: int
    n_unique: int
    minimum: float | None = None
    maximum: float | None = None
    example_values: list[Any] = field(default_factory=list)

    @property
    def missing_fraction(self) -> float:
        total = self.n_present + self.n_missing
        return (self.n_missing / total) if total else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "inferred_type": self.inferred_type,
            "n_present": self.n_present,
            "n_missing": self.n_missing,
            "n_unique": self.n_unique,
            "missing_fraction": round(self.missing_fraction, 4),
            "minimum": self.minimum,
            "maximum": self.maximum,
            "example_values": self.example_values[:5],
        }


@dataclass
class FileProfile:
    """Profile of one input file."""

    path: str
    size_bytes: int
    sha256: str
    format: str
    n_rows: int
    columns: list[ColumnProfile] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "format": self.format,
            "n_rows": self.n_rows,
            "columns": [c.to_dict() for c in self.columns],
            "notes": list(self.notes),
        }


def _infer_type(values: Sequence[Any]) -> str:
    non_null = [v for v in values if v not in (None, "")]
    if not non_null:
        return "empty"
    if all(isinstance(v, bool) for v in non_null):
        return "boolean"
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in non_null):
        return "numeric"
    if all(isinstance(v, str) for v in non_null):
        # A string column of ISO dates is a date column.
        if all(_looks_like_date(v) for v in non_null[:50]):
            return "date"
        return "string"
    return "mixed"


def _looks_like_date(value: str) -> bool:
    text = value.strip()
    if len(text) < 8:
        return False
    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y/%m/%d", "%d/%m/%Y"):
        try:
            datetime.strptime(text[: len(fmt) + 6], fmt)
            return True
        except ValueError:
            continue
    return False


def _open_text(path: Path):
    """Open a text file, tolerating a BOM and a non-UTF-8 encoding.

    The auditor must survive the files it exists to characterise: a
    latin-1 CSV or a UTF-8-with-BOM export must be profiled, not crash
    the run.
    """
    import csv as _csv

    # Long free-text fields are legitimate in behavioural exports.
    _csv.field_size_limit(min(2**31 - 1, 16 * 1024 * 1024))
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            handle = path.open("r", encoding=encoding, newline="")
            handle.read(0)  # force a decode check
            handle.seek(0)
            return handle, encoding
        except UnicodeDecodeError:
            continue
    return path.open("r", encoding="utf-8", errors="replace"), "utf-8/replace"


def profile_delimited(path: Path, delimiter: str = ",") -> FileProfile:
    """Profile a CSV/TSV file without loading it fully into memory.

    Missingness is counted from the stream itself, not derived from a
    truncated sample: deriving it from a retained tail reports fabricated
    missingness for any file larger than the buffer.
    """
    notes: list[str] = []
    columns: dict[str, ColumnProfile] = {}
    order: list[str] = []
    n_rows = 0
    present: dict[str, int] = {}
    missing: dict[str, int] = {}
    numeric_values: dict[str, list[float]] = {}
    string_values: dict[str, list[str]] = {}
    uniques: dict[str, set[str]] = {}
    examples: dict[str, list[str]] = {}

    handle, encoding = _open_text(path)
    with handle:
        import csv as _csv

        reader = _csv.DictReader(handle, delimiter=delimiter)
        fieldnames = list(reader.fieldnames or [])
        if not fieldnames:
            notes.append("file has no header row")
        for name in fieldnames:
            present[name] = 0
            missing[name] = 0
            numeric_values[name] = []
            string_values[name] = []
            uniques[name] = set()
            examples[name] = []
        for row in reader:
            n_rows += 1
            for name in fieldnames:
                value = row.get(name)
                if value is None or value == "":
                    missing[name] += 1
                    continue
                present[name] += 1
                if len(string_values[name]) < 200_000:
                    string_values[name].append(value)
                if len(numeric_values[name]) < 200_000:
                    try:
                        numeric_values[name].append(float(value))
                    except (TypeError, ValueError):
                        pass
                if len(uniques[name]) < 10_000:
                    uniques[name].add(value)
                if len(examples[name]) < 3:
                    examples[name].append(value)

    for name in fieldnames:
        values = string_values[name]
        numeric = numeric_values[name]
        if values and len(numeric) == len(values):
            inferred = "numeric"
        elif values:
            inferred = _infer_type(values)
        else:
            inferred = "empty"
        columns[name] = ColumnProfile(
            name=name,
            inferred_type=inferred,
            n_present=present[name],
            n_missing=missing[name],
            n_unique=len(uniques[name]),
            minimum=min(numeric) if numeric else None,
            maximum=max(numeric) if numeric else None,
            example_values=[str(v) for v in examples[name]],
        )
        order.append(name)
    if encoding not in ("utf-8", "utf-8-sig"):
        notes.append(f"file decoded with {encoding}; it is not valid UTF-8")
    return FileProfile(
        path=str(path),
        size_bytes=path.stat().st_size,
        sha256=hash_file(path),
        format="csv" if delimiter == "," else "tsv",
        n_rows=n_rows,
        columns=[columns[name] for name in order],
        notes=notes,
    )


def profile_jsonl(path: Path) -> FileProfile:
    """Profile a JSON Lines file by inspecting the first N records."""
    notes: list[str] = []
    keys: list[str] = []
    values: dict[str, list[Any]] = {}
    n_rows = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            n_rows += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                notes.append("at least one line is not valid JSON")
                continue
            if not isinstance(record, dict):
                continue
            for key, value in record.items():
                if key not in values:
                    values[key] = []
                    keys.append(key)
                values[key].append(value)
    columns = []
    for key in keys:
        series = values[key]
        numeric = []
        for value in series:
            try:
                numeric.append(float(value))
            except (TypeError, ValueError):
                numeric = []
                break
        columns.append(
            ColumnProfile(
                name=key,
                inferred_type=_infer_type(series),
                n_present=len(series),
                n_missing=max(n_rows - len(series), 0),
                n_unique=len(set(map(str, series))),
                minimum=min(numeric) if numeric else None,
                maximum=max(numeric) if numeric else None,
                example_values=[str(v) for v in series[:3]],
            )
        )
    return FileProfile(
        path=str(path),
        size_bytes=path.stat().st_size,
        sha256=hash_file(path),
        format="jsonl",
        n_rows=n_rows,
        columns=columns,
        notes=notes,
    )


def profile_file(path: Path) -> FileProfile:
    """Profile a single file, dispatching on its suffix."""
    suffix = path.suffix.lower()
    if suffix in CSV_SUFFIXES:
        return profile_delimited(path, delimiter="\t" if suffix == ".tsv" else ",")
    if suffix in JSONL_SUFFIXES:
        return profile_jsonl(path)
    if suffix in JSON_SUFFIXES:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            rows = payload
        elif isinstance(payload, dict):
            # A mapping of id -> record is a common export shape. Its KEYS
            # are identifiers, not columns, so the inner records are what
            # must be profiled.
            inner = [v for v in payload.values() if isinstance(v, dict)]
            rows = inner if inner else [payload]
        else:
            rows = [payload]
        import tempfile

        # The temporary file goes to the system temp directory, never into
        # the input directory: the raw data area may be read-only, and a
        # leftover temp file would be collected by the next audit run.
        with tempfile.NamedTemporaryFile(
            "w", suffix=".jsonl", delete=False, encoding="utf-8"
        ) as handle:
            temp_path = Path(handle.name)
            for row in rows:
                handle.write(json.dumps(row) + "\n")
        try:
            profile = profile_jsonl(temp_path)
        finally:
            temp_path.unlink(missing_ok=True)
        profile.path = str(path)
        profile.format = "json"
        return profile
    if suffix in NPZ_SUFFIXES:
        notes = ["numpy archive; contents not interpreted as behavioural records"]
        return FileProfile(
            path=str(path),
            size_bytes=path.stat().st_size,
            sha256=hash_file(path),
            format="npz",
            n_rows=0,
            columns=[],
            notes=notes,
        )
    return FileProfile(
        path=str(path),
        size_bytes=path.stat().st_size,
        sha256=hash_file(path),
        format="unsupported",
        n_rows=0,
        columns=[],
        notes=["file format is not interpretable by the auditor"],
    )


def audit_directory(path: Path | str, *, pattern: str = "*") -> dict[str, Any]:
    """Inventory every file in a directory tree and profile the data files."""
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"data directory not found: {root}")
    files = [p for p in sorted(root.rglob(pattern)) if p.is_file()]
    profiles = [profile_file(p) for p in files]
    manifest = build_manifest(files, root=root)
    return {
        "root": str(root.resolve()),
        "n_files": len(files),
        "profiles": [p.to_dict() for p in profiles],
        "manifest": manifest,
    }


def feature_provenance_report(
    observations: Sequence[Observation],
    schema: DataSchema,
    *,
    file_profiles: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Report, per feature, whether a documented source could be identified.

    A feature is ``verified`` only when a profiled file contains a column
    with the same name (or a declared alias) and the schema has been marked
    as provenance-verified. Everything else is listed as unverified with the
    reason, so it can be excluded explicitly rather than quietly.
    """
    available_columns: set[str] = set()
    for profile in file_profiles:
        for column in profile.get("columns", []):
            available_columns.add(str(column["name"]))

    observed_counts: dict[str, int] = {}
    for obs in observations:
        for name in schema.feature_names:
            value = obs.features.get(name)
            if value is not None and name not in obs.missing:
                observed_counts[name] = observed_counts.get(name, 0) + 1

    per_feature: dict[str, Any] = {}
    for spec in schema.features:
        present_in_file = spec.name in available_columns
        per_feature[spec.name] = {
            "source_id": spec.source_id,
            "declared_verified": spec.provenance_verified,
            "column_found_in_supplied_files": present_in_file,
            "n_observed_rows": observed_counts.get(spec.name, 0),
            "unit": spec.unit,
            "range": [spec.minimum, spec.maximum],
            "status": (
                "verified"
                if spec.provenance_verified and present_in_file
                else "source_not_identified"
                if not present_in_file
                else "documentation_missing"
            ),
        }

    unverified = sorted(
        name for name, info in per_feature.items() if info["status"] != "verified"
    )
    return {
        "per_feature": per_feature,
        "n_unverified": len(unverified),
        "unverified_features": unverified,
        "usable_in_primary_analysis": [
            name for name, info in per_feature.items() if info["status"] == "verified"
        ],
        "n_observations": len(observations),
        "n_participants": len({o.participant_id for o in observations}),
    }


def write_audit_report(path: Path | str, report: Mapping[str, Any]) -> Path:
    """Write an audit report as pretty JSON."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
    return destination

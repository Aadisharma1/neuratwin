"""Hashing, manifests, and integrity verification.

Every artefact that a claim depends on must be traceable: the dataset files
that were read, the split that was used, the configuration, the checkpoint
that produced a prediction, and the predictions themselves. This module
provides the primitives for that chain.

All hashes are SHA-256 and are computed over canonical byte serialisations,
so two environments agree on a fingerprint.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

_CHUNK = 1 << 20


def hash_bytes(payload: bytes) -> str:
    """SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(payload).hexdigest()


def hash_text(text: str) -> str:
    """SHA-256 hex digest of UTF-8 encoded text."""
    return hash_bytes(text.encode("utf-8"))


def hash_file(path: Path | str) -> str:
    """SHA-256 hex digest of a file's contents."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def hash_json(payload: Any) -> str:
    """SHA-256 of a canonical JSON rendering (sorted keys, compact separators)."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hash_text(canonical)


def hash_directory(path: Path | str, pattern: str = "*") -> str:
    """Order-independent digest of a directory tree.

    The digest covers each relative path and its content hash, so renaming,
    adding, removing, or editing any file changes the result.
    """
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"cannot hash missing directory: {root}")
    entries: list[str] = []
    for item in sorted(root.rglob(pattern)):
        if not item.is_file():
            continue
        entries.append(f"{item.relative_to(root).as_posix()}:{hash_file(item)}")
    return hash_text("\n".join(entries))


def stable_hash_partition(
    participant_id: str,
    salt: str,
    fractions: Mapping[str, float],
) -> str:
    """Assign a participant to a partition deterministically by hash.

    Hash-based assignment is stable: the same participant always lands in the
    same partition for a given salt, regardless of how many participants
    exist, in what order they are encountered, or whether the dataset is
    re-read. This is what makes the split manifest reproducible.

    The salt is part of the manifest so a split can be reproduced exactly.
    """
    digest = hashlib.sha256(f"{salt}\x00{participant_id}".encode()).digest()
    # Use the first 8 bytes as a uniform value in [0, 1).
    unit = int.from_bytes(digest[:8], "big") / float(1 << 64)
    cumulative = 0.0
    for name in ("train", "validation", "test"):
        cumulative += float(fractions.get(name, 0.0))
        if unit < cumulative:
            return name
    return "test"


def write_json_atomic(path: Path | str, payload: Any, *, indent: int = 2) -> Path:
    """Write JSON to ``path`` atomically (temp file + fsync + rename).

    A crash can leave a temporary file behind, but never a half-written
    document that a reader would mistake for a complete artefact.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    )
    tmp_path = Path(handle.name)
    try:
        with handle:
            json.dump(payload, handle, indent=indent, sort_keys=True, default=str)
            handle.flush()
            os.fsync(handle.fileno())
        tmp_path.replace(destination)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return destination


def write_text_atomic(path: Path | str, text: str) -> Path:
    """Write UTF-8 text atomically."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    )
    tmp_path = Path(handle.name)
    try:
        with handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        tmp_path.replace(destination)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return destination


def read_json(path: Path | str) -> Any:
    """Read a JSON document."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_manifest(
    files: Iterable[Path | str],
    *,
    root: Path | str | None = None,
) -> dict[str, Any]:
    """Build a provenance manifest for a collection of input files.

    The manifest records the absolute path, the size, the modification time,
    and the content hash of each file. It never copies the data.
    """
    base = Path(root).resolve() if root is not None else None
    entries: list[dict[str, Any]] = []
    for item in sorted({Path(f) for f in files}):
        if not item.exists():
            entries.append({"path": str(item), "exists": False})
            continue
        stat = item.stat()
        entry: dict[str, Any] = {
            "path": str(item.resolve()),
            "exists": True,
            "size_bytes": stat.st_size,
            "sha256": hash_file(item),
        }
        if base is not None:
            try:
                entry["relative_path"] = item.resolve().relative_to(base).as_posix()
            except ValueError:
                entry["relative_path"] = None
        entries.append(entry)
    return {
        "n_files": len(entries),
        "files": entries,
        "manifest_hash": hash_json(entries),
    }


def verify_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Re-check a manifest against the files it describes.

    Returns a report rather than raising, so a partially changed dataset
    produces a diagnosable result instead of an opaque failure.
    """
    missing: list[str] = []
    changed: list[str] = []
    ok: list[str] = []
    for entry in manifest.get("files", []):
        path = Path(entry["path"])
        if not entry.get("exists", False) or not path.exists():
            missing.append(str(path))
            continue
        if hash_file(path) != entry.get("sha256"):
            changed.append(str(path))
        else:
            ok.append(str(path))
    return {
        "ok": not missing and not changed,
        "n_ok": len(ok),
        "missing": missing,
        "changed": changed,
    }

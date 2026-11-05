"""Stable, leakage-resistant partitioning.

Two partition types are provided:

* **Participant splits** for forecasting. All observations of a participant
  belong to exactly one partition, so a participant can never appear in
  both training and evaluation. Assignment is hash-based, which makes the
  split reproducible without depending on file order or participant count.
* **Conversation splits** for generation. The same property holds at the
  level of the original conversation, so an augmented or repeated
  conditioning of one conversation cannot land in a different partition
  than its source.

The manifest is written once and fingerprinted. Every run records that
fingerprint, and the verifier refuses a run whose split differs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from neura_twin.utils.integrity import hash_json, write_json_atomic

PARTITION_NAMES = ("train", "validation", "test")
DEFAULT_SALT = "neura_twin_research/v1"


class SplitError(ValueError):
    """Raised when a split would violate a disjointness invariant."""


@dataclass(frozen=True)
class SplitManifest:
    """An immutable, fingerprinted partition assignment."""

    kind: str
    salt: str
    fractions: Mapping[str, float]
    assignment: Mapping[str, str]

    @property
    def fingerprint(self) -> str:
        return hash_json(
            {
                "kind": self.kind,
                "salt": self.salt,
                "fractions": dict(sorted(self.fractions.items())),
                "assignment": dict(sorted(self.assignment.items())),
            }
        )

    def partition_of(self, key: str) -> str | None:
        return self.assignment.get(key)

    def members(self, partition: str) -> list[str]:
        return sorted(k for k, v in self.assignment.items() if v == partition)

    def counts(self) -> dict[str, int]:
        return {name: len(self.members(name)) for name in PARTITION_NAMES}

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "salt": self.salt,
            "fractions": dict(sorted(self.fractions.items())),
            "counts": self.counts(),
            "fingerprint": self.fingerprint,
            "assignment": dict(sorted(self.assignment.items())),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SplitManifest":
        return cls(
            kind=str(payload["kind"]),
            salt=str(payload["salt"]),
            fractions={k: float(v) for k, v in payload["fractions"].items()},
            assignment={str(k): str(v) for k, v in payload["assignment"].items()},
        )

    def verify(self) -> None:
        """Check internal consistency and disjointness."""
        counts = self.counts()
        for name in PARTITION_NAMES:
            if counts.get(name, 0) < 0:
                raise SplitError(f"negative member count for partition {name}")
        # The fraction keys must be exactly the three known partitions. A
        # typo ("val" for "validation") would sum to 1.0 and pass a naive
        # sum check while the hasher silently routes every member to
        # "test" — emptying validation and inflating the test partition.
        unknown = sorted(set(self.fractions) - set(PARTITION_NAMES))
        if unknown:
            raise SplitError(
                f"unknown partition key(s) in fractions: {unknown}; expected "
                f"{list(PARTITION_NAMES)}"
            )
        missing = [name for name in PARTITION_NAMES if name not in self.fractions]
        if missing:
            raise SplitError(f"missing partition key(s) in fractions: {missing}")
        for name, fraction in self.fractions.items():
            if fraction < 0:
                raise SplitError(f"negative fraction for partition {name}")
            if fraction <= 0:
                raise SplitError(
                    f"fraction for partition {name!r} must be > 0; a zero "
                    "fraction would empty that partition"
                )
        total = sum(self.fractions.values())
        if abs(total - 1.0) > 1e-6:
            raise SplitError(f"fractions must sum to 1.0; got {total}")
        # Every key must land in exactly one partition.
        invalid = sorted(
            key for key, value in self.assignment.items() if value not in PARTITION_NAMES
        )
        if invalid:
            raise SplitError(f"keys assigned to unknown partitions: {invalid[:20]}")


def assign_participants(
    participant_ids: Iterable[str],
    fractions: Mapping[str, float],
    *,
    salt: str = DEFAULT_SALT,
) -> SplitManifest:
    """Assign participants to partitions by stable hash.

    The assignment does not depend on the order of ``participant_ids``, on
    how many participants there are, or on how often the function is called.
    It changes only when the salt or the fractions change.
    """
    from neura_twin.utils.integrity import stable_hash_partition

    unique = sorted({str(p) for p in participant_ids})
    assignment = {
        pid: stable_hash_partition(pid, salt, fractions) for pid in unique
    }
    manifest = SplitManifest(
        kind="participant",
        salt=salt,
        fractions=dict(fractions),
        assignment=assignment,
    )
    manifest.verify()
    return manifest


def assign_conversations(
    conversation_ids: Iterable[str],
    fractions: Mapping[str, float],
    *,
    salt: str = DEFAULT_SALT,
) -> SplitManifest:
    """Assign whole conversations to partitions.

    Conversation-level, not utterance-level: an augmented sample inherits
    its source conversation's partition.
    """
    from neura_twin.utils.integrity import stable_hash_partition

    unique = sorted({str(c) for c in conversation_ids})
    assignment = {
        cid: stable_hash_partition(cid, f"{salt}/conversation", fractions)
        for cid in unique
    }
    manifest = SplitManifest(
        kind="conversation",
        salt=salt,
        fractions=dict(fractions),
        assignment=assignment,
    )
    manifest.verify()
    return manifest


def save_split_manifest(path: Path | str, manifest: SplitManifest) -> Path:
    """Persist a split manifest atomically."""
    manifest.verify()
    return write_json_atomic(Path(path), manifest.to_dict())


def load_split_manifest(path: Path | str) -> SplitManifest:
    """Load and verify a persisted split manifest."""
    from neura_twin.utils.integrity import read_json

    payload = read_json(path)
    manifest = SplitManifest.from_dict(payload)
    manifest.verify()
    return manifest


def assert_participant_disjoint(
    manifest: SplitManifest,
    train_keys: Sequence[str],
    eval_keys: Sequence[str],
) -> None:
    """Fail loudly if an evaluation key also appears in training."""
    overlap = sorted(set(train_keys) & set(eval_keys))
    if overlap:
        raise SplitError(
            f"{len(overlap)} key(s) appear in both partitions, e.g. {overlap[:5]}. "
            "Participant-disjoint evaluation is a hard requirement."
        )


def assert_lineage_respects_split(
    manifest: SplitManifest,
    derived_partition: str,
    source_conversations: Iterable[str],
) -> None:
    """Fail if an augmented sample's source conversation is in another split.

    This is the mechanism that prevents a repeated or re-conditioned copy of
    a training conversation from appearing in the test partition.
    """
    offenders = sorted(
        cid for cid in source_conversations if manifest.partition_of(cid) != derived_partition
    )
    if offenders:
        raise SplitError(
            f"{len(offenders)} source conversation(s) belong to a different "
            f"partition than the derived sample, e.g. {offenders[:5]}"
        )


def split_report(manifest: SplitManifest) -> dict[str, Any]:
    """Human- and machine-readable summary of a split."""
    counts = manifest.counts()
    total = sum(counts.values()) or 1
    return {
        "kind": manifest.kind,
        "salt": manifest.salt,
        "fingerprint": manifest.fingerprint,
        "counts": counts,
        "proportions": {k: round(v / total, 4) for k, v in counts.items()},
    }

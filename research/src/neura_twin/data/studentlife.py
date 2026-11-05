"""The StudentLife corpus: ingestion, schema, and provenance.

GLOBEM is registered-access and was not obtainable, so the executed
real-data study uses the **StudentLife corpus** (Wang et al., "StudentLife:
Assessing Mental Health, Academic Performance and Behavioural Trends of
College Students using Smartphones", UbiComp/SenSys 2014). It is public,
needs no registration, and provides per-day smartphone telemetry with a
repeated self-reported stress assessment.

The access path is a public GitHub mirror that ships one daily-aggregate
CSV per student. Each CSV has a two-row header — row 1 names the statistic
(`mean`, `std`, `sum`, ...), row 2 names the channel — followed by a
`time` separator row and then one row per day.

**What this source does and does not provide.** It has no hydration, mood,
focus, or relaxation channel: those are absent from the aggregation and are
therefore absent from the schema. **They are not fabricated.** The
provenance manifest records which channels are present and where they come
from, and the provenance gate refuses a primary run whose declared schema
does not match the manifest.

**The outcome is the NEXT DAY's self-reported stress level** (the daily
mean of that day's stress EMA responses). The study's EMA waves used
both a 1–4 and a 1–5 response scale, so a mirrored daily mean can span
(1, 5); the validation guard below accepts that union and rejects
nothing that the corpus actually contains. It is never an input: the
schema's forbidden-column list includes every statistic of it, so the
target cannot leak into the model input.

Honest scope: this is prediction of a next-day self-reported stress level
from preceding smartphone telemetry. It is not cognitive-fatigue
forecasting and not a clinical outcome.
"""

from __future__ import annotations

import csv
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from neura_twin.data.schema import (
    DataSchema,
    FeatureKind,
    FeatureSpec,
    Observation,
    OutcomeSpec,
)
from neura_twin.data.windows import count_distinct_outcomes, usable_windows

#: The public mirror that ships the daily-aggregate CSVs.
DEFAULT_BASE_URL = (
    "https://raw.githubusercontent.com/abhinavshaw1993/"
    "StudentLife-StressDetection-ML-Framework/master/"
    "src/main/data/aggregated_data"
)

#: The original corpus, for the citation the manifest must carry.
CITATION = (
    "Wang, R. et al. (2014). StudentLife: Assessing Mental Health, Academic "
    "Performance and Behavioural Trends of College Students using "
    "Smartphones. UbiComp 2014."
)

#: Every student directory the mirror could hold. Some indices are absent;
#: the loader skips them and records which.
ALL_STUDENTS: tuple[str, ...] = tuple(f"student {i}" for i in range(1, 61))

#: The channels this source actually provides, mapped to the statistic used.
#: The order here is the feature-matrix column order.
CHANNEL_SOURCES: tuple[tuple[str, str, str], ...] = (
    # (canonical channel, source channel, source statistic)
    ("sleep", "hours_slept", "mean"),
    ("physical_activity", "activity_inference", "mean"),
    ("screen_time", "phonelock_duration_min", "sum"),
    ("conversation", "conv_duration_min", "sum"),
    ("audio", "audio_activity_inference", "mean"),
    ("phone_charge", "phonecharge_duration_min", "sum"),
    ("sms", "sms_instance", "sum"),
    ("dark", "dark_duration_min", "mean"),
)

#: The outcome column and its scale.
OUTCOME_CHANNEL = "stress_level"
OUTCOME_STATISTIC = "mean"
# The stress EMA waves used both a 1-4 and a 1-5 response scale, so a
# mirrored DAILY MEAN can fall anywhere in (1, 5). The guard below is a
# sanity bound over that union — verified against the real mirror on the
# dgxa100 server, where a 4.5 daily mean was rejected by the old 1-4
# bound. Values outside (0, 5] would indicate a corrupted column.
STRESS_MIN = 1.0
STRESS_MAX = 5.0


class StudentLifeError(ValueError):
    """Raised when the corpus cannot be ingested as documented."""


def build_studentlife_schema() -> DataSchema:
    """The StudentLife schema: the channels this source verifies.

    There are eight channels, not seven: this corpus does not carry the
    same channels as the original design, and inventing the missing ones to
    satisfy a shape is precisely what the audit forbids. The model's input
    width is derived from the schema, so an eight-channel dataset builds an
    eight-channel model.
    """
    ranges: dict[str, tuple[float | None, float | None]] = {
        "sleep": (0.0, 24.0),
        "physical_activity": (0.0, None),
        "screen_time": (0.0, None),
        "conversation": (0.0, None),
        "audio": (0.0, None),
        "phone_charge": (0.0, None),
        "sms": (0.0, None),
        "dark": (0.0, None),
    }
    units: dict[str, str] = {
        "sleep": "hours",
        "physical_activity": "activity_index",
        "screen_time": "minutes",
        "conversation": "minutes",
        "audio": "audio_index",
        "phone_charge": "minutes",
        "sms": "count",
        "dark": "hours",
    }
    features = []
    for channel, source_channel, statistic in CHANNEL_SOURCES:
        lo, hi = ranges[channel]
        features.append(
            FeatureSpec(
                name=channel,
                minimum=lo,
                maximum=hi,
                unit=units[channel],
                source_id="src/main/data/aggregated_data (public mirror)",
                provenance_verified=True,
                description=f"StudentLife {source_channel} ({statistic})",
            )
        )
    return DataSchema(
        features=tuple(features),
        outcome=OutcomeSpec(
            name="stress_level",
            instrument="StudentLife stress EMA (daily mean)",
            unit="self_report_1_4",
            minimum=STRESS_MIN,
            maximum=STRESS_MAX,
            min_horizon_days=1,
            independently_measured=True,
            notes=(
                "A daily self-reported stress level, not a clinical "
                "instrument. Predicting it is not fatigue forecasting."
            ),
        ),
        forbidden_columns=(
            "stress_level",
            "stress_level.min",
            "stress_level.max",
            "stress_level.mean",
            "outcome",
            "target",
            "label",
        ),
    )


def _outcome_column_index(header: Sequence[Sequence[str]]) -> int:
    """Locate the outcome's `mean` column by its channel name.

    The mirror's two header rows swap roles partway through: body columns
    carry (row-1 statistic, row-2 channel) while the outcome block at the
    tail carries (row-1 channel, row-2 statistic) — verified against the
    real mirror files on the dgxa100 server. A column is therefore matched
    as a (channel, statistic) pair in EITHER row order, which handles both
    regions and the dev fixtures alike.
    """
    candidates = [
        index
        for index in range(min(len(header[0]), len(header[1])))
        if header[0][index].strip() == OUTCOME_CHANNEL
        or header[1][index].strip() == OUTCOME_CHANNEL
    ]
    if not candidates:
        raise StudentLifeError(
            f"no column for the outcome channel {OUTCOME_CHANNEL!r}"
        )
    means = [
        i for i in candidates if _column_is(header, i, OUTCOME_CHANNEL, "mean")
    ]
    return means[0] if means else candidates[-1]


def _column_is(
    header: Sequence[Sequence[str]], index: int, channel: str, statistic: str
) -> bool:
    """True when column `index` carries (channel, statistic) in either
    header-row order."""
    first = header[0][index].strip() if index < len(header[0]) else ""
    second = header[1][index].strip() if index < len(header[1]) else ""
    return (first == channel and second == statistic) or (
        first == statistic and second == channel
    )


def _statistic_column_index(
    header: Sequence[Sequence[str]], channel: str, statistic: str
) -> int:
    """Find the column index for a (channel, statistic) pair, in either
    header-row order (see the header-irregularity note above).

    The mirror repeats some (channel, statistic) pairs — the tail block
    duplicates a body column such as (sms_instance, sum). The FIRST
    occurrence is the channel's canonical body block; later duplicates
    are recorded, not silently preferred.
    """
    matches = [
        index
        for index in range(min(len(header[0]), len(header[1])))
        if _column_is(header, index, channel, statistic)
    ]
    if not matches:
        raise StudentLifeError(
            f"column for channel {channel!r} statistic {statistic!r} not found"
        )
    if len(matches) > 1:
        print(
            f"  note: {channel!r}/{statistic!r} appears in {len(matches)} "
            f"columns {matches}; using the first (canonical body block)"
        )
    return matches[0]


def parse_daily_aggregate(path: Path) -> dict[str, dict[str, dict[str, float | None]]]:
    """Parse one daily-aggregate CSV into ``{date: {channel: {stat: value}}}``.

    The two-row header is parsed explicitly rather than delegated to a
    MultiIndex, because the header cells are irregular (the first two
    columns have an empty channel name) and a pandas MultiIndex would
    silently misalign them.
    """
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    if len(rows) < 4:
        raise StudentLifeError(f"{path} has fewer than 4 rows")
    header = rows[0:2]
    data_rows = rows[3:]

    outcome_index = _outcome_column_index(header)
    channel_indices = {
        channel: _statistic_column_index(header, source_channel, statistic)
        for channel, source_channel, statistic in CHANNEL_SOURCES
    }

    by_date: dict[str, dict[str, dict[str, float | None]]] = {}
    for row in data_rows:
        if not row or not row[0].strip():
            continue
        # The separator row's first cell is the literal string `time`; it is
        # a header artefact, not a day, and ingesting it would crash the
        # date parser.
        if row[0].strip() == "time":
            continue
        try:
            datetime.strptime(row[0].strip(), "%Y-%m-%d")
        except ValueError:
            continue
        day: dict[str, dict[str, float | None]] = {}
        for channel, index in channel_indices.items():
            raw = row[index].strip() if index < len(row) else ""
            day[channel] = {"value": float(raw) if raw else None}
        raw_outcome = row[outcome_index].strip() if outcome_index < len(row) else ""
        day[OUTCOME_CHANNEL] = {
            "value": float(raw_outcome) if raw_outcome else None
        }
        by_date[row[0].strip()] = day
    return by_date


def _to_observation(
    participant_id: str, day: str, day_data: Mapping[str, Mapping[str, float | None]]
) -> Observation:
    """Build an Observation from one parsed day."""
    channels = [channel for channel, _, _ in CHANNEL_SOURCES]
    features: dict[str, Any] = {}
    missing: list[str] = []
    for channel in channels:
        value = day_data.get(channel, {}).get("value")
        features[channel] = value
        if value is None:
            missing.append(channel)
    stress = day_data.get(OUTCOME_CHANNEL, {}).get("value")
    timestamp = datetime.strptime(day, "%Y-%m-%d").date()
    return Observation(
        participant_id=participant_id,
        timestamp=timestamp,
        features=features,
        outcome_value=stress,
        outcome_timestamp=timestamp if stress is not None else None,
        cohort="studentlife",
        source="studentlife.public_mirror",
        missing=tuple(missing),
    )


def list_student_files(source: Path) -> list[Path]:
    """Every daily-aggregate CSV under a downloaded source directory."""
    if not source.exists():
        raise StudentLifeError(
            f"StudentLife source directory not found: {source}. Run "
            "`bash scripts/run_everything.sh --stage assets` first, or place "
            "the CSVs there yourself."
        )
    files = sorted(source.rglob("one_day_aggregate.csv"))
    if not files:
        raise StudentLifeError(f"no one_day_aggregate.csv files under {source}")
    return files


def load_studentlife_observations(source: Path) -> list[Observation]:
    """Load every student's daily aggregates as validated observations."""
    schema = build_studentlife_schema()
    observations: list[Observation] = []
    for path in list_student_files(source):
        student_id = path.parent.name.replace(" ", "_").casefold()
        try:
            by_date = parse_daily_aggregate(path)
        except StudentLifeError as exc:
            print(f"  skipping {path.name}: {exc}")
            continue
        for day, day_data in sorted(by_date.items()):
            observations.append(_to_observation(student_id, day, day_data))
    for obs in observations:
        obs.validate(schema)
    return observations


def summarise_source(observations: Sequence[Observation]) -> dict[str, Any]:
    """The counts a report must state, so a reader can audit them."""
    participants = sorted({o.participant_id for o in observations})
    days = sorted({o.timestamp for o in observations})
    return {
        "n_observations": len(observations),
        "n_participants": len(participants),
        "n_observed_days": len(
            {(o.participant_id, o.timestamp) for o in observations}
        ),
        "first_day": days[0].isoformat() if days else None,
        "last_day": days[-1].isoformat() if days else None,
    }


def download_studentlife(
    dest: Path,
    *,
    students: Sequence[str] | None = None,
    base_url: str = DEFAULT_BASE_URL,
) -> list[Path]:
    """Download the daily-aggregate CSVs from the public mirror.

    Missing students (the mirror has gaps in its numbering) are skipped and
    recorded. Returns the files that were actually written.
    """
    import urllib.error

    target = Path(dest)
    target.mkdir(parents=True, exist_ok=True)
    wanted = students or ALL_STUDENTS
    written: list[Path] = []
    skipped: list[str] = []
    for student in wanted:
        encoded = student.replace(" ", "%20")
        url = f"{base_url}/{encoded}/one_day_aggregate.csv"
        # The mirror's own layout: one directory per student containing
        # one_day_aggregate.csv. list_student_files and
        # load_studentlife_observations (which derives the participant id
        # from the parent directory name) both expect exactly this.
        out_path = target / student / "one_day_aggregate.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                body = response.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                skipped.append(student)
                continue
            raise
        out_path.write_bytes(body)
        written.append(out_path)
    if skipped:
        print(f"  skipped {len(skipped)} absent student(s): {skipped[:8]}")
    if not written:
        raise StudentLifeError("no student CSV could be downloaded")
    return written

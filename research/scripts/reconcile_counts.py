#!/usr/bin/env python
"""Reconcile window, participant-day, and outcome counts for a dataset.

    python scripts/reconcile_counts.py --synthetic 40 --days 120 --json results/counts.json
    python scripts/reconcile_counts.py --observations data/observations.jsonl

The tool answers one question precisely: how many *windows*, how many
*unique observed participant-days*, and how many *distinct outcome
measurements* does a dataset actually contain, and how do those numbers
relate to each other?

The manuscript arithmetic audited in ``docs/ADVERSARIAL_SCIENTIFIC_AUDIT.md``
§2.3 (N-01) read "15,842 windows of 14 days" as implying 221,788 distinct
person-days. That inference is not sound on its own: sliding windows
overlap, so the number of window-day *instances* is not the number of
*unique observed participant-days*. This tool computes both numbers
separately and checks the bound that does hold:

    n_windows <= n_unique_days - P * (L - 1)

where ``L`` is the window length, ``P`` is the number of participants
holding at least one window, and ``n_unique_days`` counts the observed
participant-days of those participants. The assumption behind the bound is
stated in the output and checked, not assumed.

Window construction, exclusions, splitting, and the outcome-reuse accounting
are delegated to the production functions; nothing is re-implemented here and
nothing is fabricated. A missing observations file is an error, not a cue to
invent data.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from neura_twin.data.schema import (  # noqa: E402
    DataSchema,
    Observation,
    SchemaError,
    default_behavioural_schema,
    to_observation,
)
from neura_twin.data.splits import (  # noqa: E402
    DEFAULT_SALT,
    PARTITION_NAMES,
    SplitManifest,
    assign_participants,
)
from neura_twin.data.synthetic import (  # noqa: E402
    SyntheticConfig,
    generate_synthetic_observations,
)
from neura_twin.data.windows import (  # noqa: E402
    build_windows,
    count_distinct_outcomes,
    exclusion_summary,
    usable_windows,
    window_reuse_factor,
)
from neura_twin.utils.integrity import write_json_atomic  # noqa: E402

#: The default partition fractions, matching ``neura_twin.config.DataConfig``.
DEFAULT_FRACTIONS: dict[str, float] = {"train": 0.70, "validation": 0.10, "test": 0.20}

#: The keys a machine-readable report is guaranteed to contain.
REQUIRED_JSON_KEYS: tuple[str, ...] = (
    "source",
    "parameters",
    "n_observations",
    "n_participants",
    "n_unique_participant_days",
    "n_outcome_records",
    "n_windows_candidate",
    "n_windows_usable",
    "n_windows_excluded",
    "exclusions",
    "exclusions_cumulative",
    "windows_per_participant",
    "usable_windows_per_participant",
    "n_window_day_instances",
    "n_window_day_instances_backed_by_observation",
    "n_unique_participant_days_in_windows",
    "n_windows_fully_observed",
    "splits",
    "n_distinct_outcome_measurements",
    "window_reuse_factor",
    "sliding_window_bound",
    "invariants",
)

#: The assumption under which the sliding-window bound is valid.
BOUND_ASSUMPTION = (
    "Each counted window must be a length-L block of L consecutive OBSERVED "
    "participant-days, and each participant's observed days must form one "
    "contiguous run. Then a participant with d observed days admits at most "
    "d - (L - 1) windows (one per observed day that can serve as a cutoff), "
    "and over the P participants holding at least one window: "
    "n_windows <= n_unique_days - P * (L - 1). Windows whose lookback reaches "
    "back before the participant's first observed day, or spans a gap between "
    "two runs of observed days, do NOT consume L distinct observed days and "
    "are therefore excluded from the headline check and counted separately. "
    "Exclusions (history / missing outcome) only reduce the window count, so "
    "the bound holds a fortiori for the usable subset."
)

#: Why the full candidate set cannot satisfy the bound.
BOUND_CANDIDATE_NOTE = (
    "The production windower emits exactly one candidate window per observed "
    "participant-day, including cutoffs whose L-day lookback reaches back "
    "before the participant's first observed day. The candidate count "
    "therefore equals the number of observed participant-days and cannot "
    "satisfy a bound of the form n <= D - P*(L - 1) unless L == 1. This is a "
    "property of the windower, not an arithmetic inconsistency, and the "
    "boundary windows are counted separately."
)


class ReconciliationError(RuntimeError):
    """Raised when the reconciliation cannot be produced from the input."""


# ---------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------


def load_observations(path: Path, schema: DataSchema) -> list[Observation]:
    """Load observations from JSON Lines (or a JSON array), failing loudly.

    Malformed rows are reported with their line number and refused; no row is
    silently dropped and no value is invented.
    """
    if not path.exists():
        raise ReconciliationError(
            f"observations file not found: {path}. Counts cannot be produced "
            "from a file that does not exist; use --synthetic to generate the "
            "fixture instead."
        )
    text = path.read_text(encoding="utf-8")
    payloads: list[tuple[int, Any]] = []
    if path.suffix.lower() == ".json":
        try:
            document = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ReconciliationError(f"{path}: invalid JSON: {exc}") from exc
        if not isinstance(document, list):
            raise ReconciliationError(
                f"{path}: expected a JSON array of observation records"
            )
        payloads = list(enumerate(document, start=1))
    else:
        for lineno, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                payloads.append((lineno, json.loads(line)))
            except json.JSONDecodeError as exc:
                raise ReconciliationError(
                    f"{path}: line {lineno}: invalid JSON: {exc}"
                ) from exc

    records: list[Observation] = []
    errors: list[str] = []
    for lineno, payload in payloads:
        if not isinstance(payload, dict):
            errors.append(
                f"line {lineno}: expected a JSON object, got {type(payload).__name__}"
            )
            continue
        try:
            records.append(to_observation(payload, schema))
        except (SchemaError, TypeError, ValueError) as exc:
            errors.append(f"line {lineno}: {exc}")
    if errors:
        head = "\n".join(f"  - {message}" for message in errors[:20])
        more = "" if len(errors) <= 20 else f"\n  ... and {len(errors) - 20} more"
        raise ReconciliationError(
            f"{path}: {len(errors)} malformed row(s) refused:\n{head}{more}"
        )
    if not records:
        raise ReconciliationError(f"{path}: contains no observation records")
    return records


def synthetic_observations(
    n_participants: int, n_days: int, horizon_days: int
) -> list[Observation]:
    """Generate the synthetic fixture used for the reproducible check."""
    config = SyntheticConfig(
        n_participants=n_participants,
        n_days=n_days,
        horizon_days=horizon_days,
    )
    return generate_synthetic_observations(config)


# ---------------------------------------------------------------------------
# Counting primitives
# ---------------------------------------------------------------------------


def check_sliding_window_bound(
    n_windows: int,
    n_unique_days: int,
    n_participants: int,
    window_days: int,
) -> dict[str, Any]:
    """Check ``n_windows <= n_unique_days - P * (L - 1)``.

    Returns the bound's right-hand side, whether it holds, and the slack.
    The check is deliberately a pure function of its four arguments so that a
    deliberately inconsistent count is detected rather than explained away.
    """
    rhs = int(n_unique_days) - int(n_participants) * (int(window_days) - 1)
    return {
        "n_windows": int(n_windows),
        "n_unique_days": int(n_unique_days),
        "n_participants": int(n_participants),
        "window_days": int(window_days),
        "bound_rhs": rhs,
        "holds": bool(int(n_windows) <= rhs),
        "slack": rhs - int(n_windows),
    }


def contiguous_runs(days: Sequence[date]) -> list[list[date]]:
    """Split sorted dates into maximal runs of consecutive calendar days."""
    runs: list[list[date]] = []
    for day in days:
        if runs and (day - runs[-1][-1]).days == 1:
            runs[-1].append(day)
        else:
            runs.append([day])
    return runs


def window_day_stats(
    windows: Sequence[Any],
    observed_days: set[tuple[str, date]],
) -> dict[str, Any]:
    """Count window-day instances and the unique participant-days in them.

    ``n_window_day_instances`` counts every (window, day) pair and therefore
    double-counts a participant-day whenever two windows overlap on it. The
    unique count is the number of distinct observed participant-day records
    that fall inside at least one window.
    """
    covered: set[tuple[str, date]] = set()
    instances = 0
    backed = 0
    fully_observed = 0
    for window in windows:
        n_backed = 0
        for offset in range(window.window_days):
            day = window.window_start + timedelta(days=offset)
            instances += 1
            key = (window.participant_id, day)
            if key in observed_days:
                n_backed += 1
                covered.add(key)
        backed += n_backed
        if n_backed == window.window_days:
            fully_observed += 1
    return {
        "n_window_day_instances": instances,
        "n_window_day_instances_backed_by_observation": backed,
        "n_unique_participant_days_in_windows": len(covered),
        "n_windows_fully_observed": fully_observed,
        "overlap_ratio": (instances / len(covered)) if covered else None,
    }


def _summarise_counts(values: Sequence[int]) -> dict[str, Any]:
    """Min / median / max / mean of a per-participant count sequence."""
    if not values:
        return {"min": 0, "median": 0.0, "max": 0, "mean": 0.0, "n": 0}
    return {
        "min": int(min(values)),
        "median": float(statistics.median(values)),
        "max": int(max(values)),
        "mean": float(sum(values) / len(values)),
        "n": len(values),
    }


# ---------------------------------------------------------------------------
# The reconciliation itself
# ---------------------------------------------------------------------------


def reconcile(
    observations: Sequence[Observation],
    schema: DataSchema,
    *,
    window_days: int = 14,
    horizon_days: int = 14,
    min_history_days: int = 7,
    fractions: Mapping[str, float] | None = None,
    salt: str = DEFAULT_SALT,
    source: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Reconstruct every count the report needs, from the production path.

    The window set is built by :func:`neura_twin.data.windows.build_windows`;
    exclusions come from :func:`exclusion_summary`; the partition comes from
    :func:`neura_twin.data.splits.assign_participants`; the outcome accounting
    comes from :func:`count_distinct_outcomes` and :func:`window_reuse_factor`.
    """
    split_fractions = dict(fractions or DEFAULT_FRACTIONS)
    windows = build_windows(
        observations,
        schema,
        window_days=window_days,
        horizon_days=horizon_days,
        min_history_days=min_history_days,
    )
    usable = usable_windows(windows)
    exclusions = exclusion_summary(windows)

    # --- participants and observed days -----------------------------------
    days_by_participant: dict[str, set[date]] = {}
    for obs in observations:
        days_by_participant.setdefault(obs.participant_id, set()).add(obs.timestamp)
    observed_days: set[tuple[str, date]] = {
        (pid, day) for pid, days in days_by_participant.items() for day in days
    }
    participants = sorted(days_by_participant)

    # --- per-participant window counts ------------------------------------
    windows_per_participant = Counter(w.participant_id for w in windows)
    usable_per_participant = Counter(w.participant_id for w in usable)
    counts_per_participant = [
        windows_per_participant.get(pid, 0)
        for pid in participants
        if windows_per_participant.get(pid, 0) > 0
    ]

    # --- window-day instances and the unique days they represent ----------
    candidate_stats = window_day_stats(windows, observed_days)
    usable_stats = window_day_stats(usable, observed_days)

    # --- splits -----------------------------------------------------------
    manifest: SplitManifest = assign_participants(
        participants, split_fractions, salt=salt
    )
    splits: dict[str, dict[str, int]] = {
        name: {
            "n_participants": 0,
            "n_windows": 0,
            "n_usable_windows": 0,
            "n_unique_participant_days": 0,
        }
        for name in PARTITION_NAMES
    }
    for pid in participants:
        partition = manifest.partition_of(pid)
        if partition is None:
            continue
        entry = splits[partition]
        entry["n_participants"] += 1
        entry["n_windows"] += int(windows_per_participant.get(pid, 0))
        entry["n_usable_windows"] += int(usable_per_participant.get(pid, 0))
        entry["n_unique_participant_days"] += len(days_by_participant.get(pid, ()))

    # --- outcome accounting ------------------------------------------------
    n_distinct_outcome_measurements = count_distinct_outcomes(usable)
    raw_reuse_factor = window_reuse_factor(usable)
    # An undefined reuse factor (no outcome measurement behind any window) is
    # reported as ``None`` rather than as NaN, so the JSON stays strict.
    reuse_factor = (
        float(raw_reuse_factor)
        if math.isfinite(float(raw_reuse_factor))
        else None
    )
    n_outcome_records = sum(1 for obs in observations if obs.outcome_value is not None)
    n_distinct_measurements_in_dataset = len(
        {
            (obs.participant_id, obs.outcome_timestamp or obs.timestamp)
            for obs in observations
            if obs.outcome_value is not None
        }
    )

    # --- the sliding-window bound -----------------------------------------
    participants_with_windows = sorted(windows_per_participant)
    n_participants_with_windows = len(participants_with_windows)
    n_unique_days_bound = sum(
        len(days_by_participant.get(pid, ())) for pid in participants_with_windows
    )

    per_participant_bound: list[dict[str, Any]] = []
    n_non_contiguous = 0
    n_short_participants = 0
    for pid in participants_with_windows:
        days = sorted(days_by_participant.get(pid, ()))
        runs = contiguous_runs(days)
        n_windows_p = int(windows_per_participant.get(pid, 0))
        check = check_sliding_window_bound(
            n_windows_p, len(days), 1, window_days
        )
        if len(runs) > 1:
            n_non_contiguous += 1
        if len(days) < window_days:
            n_short_participants += 1
        per_participant_bound.append(
            {
                "participant_id": pid,
                "n_observed_days": len(days),
                "n_contiguous_runs": len(runs),
                "n_windows": n_windows_p,
                "bound_rhs": check["bound_rhs"],
                "holds": check["holds"],
            }
        )

    fully_observed = int(candidate_stats["n_windows_fully_observed"])
    headline = check_sliding_window_bound(
        fully_observed, n_unique_days_bound, n_participants_with_windows, window_days
    )
    usable_check = check_sliding_window_bound(
        len(usable), n_unique_days_bound, n_participants_with_windows, window_days
    )
    candidate_check = check_sliding_window_bound(
        len(windows), n_unique_days_bound, n_participants_with_windows, window_days
    )

    bound = {
        "formula": "n_windows <= n_unique_days - P * (L - 1)",
        "window_days": int(window_days),
        "n_participants": int(n_participants_with_windows),
        "n_unique_days": int(n_unique_days_bound),
        "population": (
            "windows whose L-day lookback is fully backed by observed "
            "participant-days"
        ),
        "n_windows": fully_observed,
        "bound_rhs": headline["bound_rhs"],
        "holds": headline["holds"],
        "slack": headline["slack"],
        "assumption": BOUND_ASSUMPTION,
        "n_boundary_or_gap_spanning_windows": len(windows) - fully_observed,
        "participant_contiguity": {
            "n_contiguous": n_participants_with_windows - n_non_contiguous,
            "n_non_contiguous": n_non_contiguous,
            "n_with_fewer_than_window_days": n_short_participants,
        },
        "checks": {
            "fully_observed_windows": headline,
            "usable_windows": usable_check,
            "all_candidate_windows": candidate_check,
        },
        "notes": [
            BOUND_CANDIDATE_NOTE,
            (
                "The headline check is over windows fully backed by observed "
                "participant-days, because only those satisfy the bound's "
                "assumption. The 'usable_windows' and 'all_candidate_windows' "
                "checks use the same formula over other window populations and "
                "are reported for comparison."
            ),
        ],
        "per_participant": per_participant_bound,
    }

    # --- invariants --------------------------------------------------------
    # The partition check is a genuine reconstruction: attributing every
    # participant's windows to their single partition must reproduce the
    # per-partition window totals exactly, with no participant counted twice
    # and none dropped.
    attributed: Counter[str] = Counter()
    for pid in participants:
        partition = manifest.partition_of(pid)
        if partition is None:
            continue
        attributed[partition] += int(windows_per_participant.get(pid, 0))
    participants_never_span_partitions = (
        all(manifest.partition_of(pid) is not None for pid in participants)
        and sum(attributed.values()) == len(windows)
        and all(
            attributed[name] == splits[name]["n_windows"] for name in PARTITION_NAMES
        )
    )

    invariants = {
        "one_candidate_window_per_observed_day": len(windows) == len(observed_days),
        "window_values_length_equals_window_days": all(
            len(w.values) == window_days
            and len(w.missing) == len(w.values)
            and (w.window_end - w.window_start).days + 1 == window_days
            for w in windows
        ),
        "participants_never_span_partitions": participants_never_span_partitions,
        "usable_plus_excluded_equals_candidate": len(usable)
        + sum(exclusions.values())
        == len(windows),
        "overlap_present": candidate_stats["n_window_day_instances"]
        > candidate_stats["n_unique_participant_days_in_windows"],
    }
    invariants["all_invariants_hold"] = all(
        value
        for key, value in invariants.items()
        if key != "overlap_present"
    )

    cumulative: dict[str, int] = {}
    remaining = len(windows)
    for reason, count in exclusions.items():
        remaining -= count
        cumulative[reason] = remaining

    return {
        "source": dict(source or {}),
        "parameters": {
            "window_days": int(window_days),
            "horizon_days": int(horizon_days),
            "min_history_days": int(min_history_days),
            "split_fractions": split_fractions,
            "salt": salt,
            "schema_version": schema.version,
        },
        "n_observations": len(observations),
        "n_participants": len(participants),
        "n_unique_participant_days": len(observed_days),
        "n_outcome_records": n_outcome_records,
        "n_distinct_outcome_measurements_in_dataset": n_distinct_measurements_in_dataset,
        "n_windows_candidate": len(windows),
        "n_windows_usable": len(usable),
        "n_windows_excluded": sum(exclusions.values()),
        "exclusions": exclusions,
        "exclusions_cumulative": cumulative,
        "windows_per_participant": _summarise_counts(counts_per_participant),
        "usable_windows_per_participant": _summarise_counts(
            [
                usable_per_participant.get(pid, 0)
                for pid in participants
                if usable_per_participant.get(pid, 0) > 0
            ]
        ),
        "n_window_day_instances": candidate_stats["n_window_day_instances"],
        "n_window_day_instances_backed_by_observation": candidate_stats[
            "n_window_day_instances_backed_by_observation"
        ],
        "n_unique_participant_days_in_windows": candidate_stats[
            "n_unique_participant_days_in_windows"
        ],
        "n_windows_fully_observed": fully_observed,
        "n_window_day_instances_usable": usable_stats["n_window_day_instances"],
        "n_unique_participant_days_in_windows_usable": usable_stats[
            "n_unique_participant_days_in_windows"
        ],
        "overlap_ratio": candidate_stats["overlap_ratio"],
        "splits": splits,
        "n_distinct_outcome_measurements": n_distinct_outcome_measurements,
        "window_reuse_factor": reuse_factor,
        "sliding_window_bound": bound,
        "invariants": invariants,
    }


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _sanitize(value: Any) -> Any:
    """Replace non-finite floats with ``None`` so the JSON stays strict."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item) for item in value]
    return value


def _row(label: str, value: Any) -> str:
    return f"  {label:<50} {value}"


def _section(title: str) -> list[str]:
    return ["", title, "-" * len(title)]


def render_report(report: Mapping[str, Any]) -> str:
    """Render the reconciliation as a human-readable table."""
    params = report["parameters"]
    bound = report["sliding_window_bound"]
    lines: list[str] = []
    lines.append("COUNT RECONCILIATION")
    lines.append("=" * 78)
    source = report.get("source", {})
    lines.append(_row("source", source.get("description", source.get("kind", "unknown"))))
    lines.append(
        _row(
            "parameters",
            f"L={params['window_days']}d horizon={params['horizon_days']}d "
            f"min_history={params['min_history_days']}d",
        )
    )

    lines += _section("PARTICIPANTS AND OBSERVATIONS")
    lines.append(_row("observation records", report["n_observations"]))
    lines.append(_row("unique participants", report["n_participants"]))
    lines.append(_row("unique observed participant-days", report["n_unique_participant_days"]))
    lines.append(_row("assessment (outcome) records", report["n_outcome_records"]))
    lines.append(
        _row(
            "distinct outcome measurements in dataset",
            report["n_distinct_outcome_measurements_in_dataset"],
        )
    )

    lines += _section("WINDOWS")
    lines.append(_row("candidate windows (before exclusions)", report["n_windows_candidate"]))
    lines.append(_row("excluded windows", report["n_windows_excluded"]))
    for reason, count in report["exclusions"].items():
        lines.append(_row(f"  excluded: {reason}", count))
    for reason, remaining in report["exclusions_cumulative"].items():
        lines.append(_row(f"  remaining after '{reason}'", remaining))
    lines.append(_row("usable windows", report["n_windows_usable"]))
    per_participant = report["windows_per_participant"]
    lines.append(
        _row(
            "windows per participant (min/med/max)",
            f"{per_participant['min']} / {per_participant['median']} / "
            f"{per_participant['max']}",
        )
    )
    usable_per_participant = report.get("usable_windows_per_participant")
    if usable_per_participant is not None:
        lines.append(
            _row(
                "usable windows per participant (min/med/max)",
                f"{usable_per_participant['min']} / {usable_per_participant['median']} / "
                f"{usable_per_participant['max']}",
            )
        )

    lines += _section("WINDOW-DAY INSTANCES (OVERLAPPING)")
    lines.append(
        _row("window-day instances (may overlap)", report["n_window_day_instances"])
    )
    lines.append(
        _row(
            "  ... backed by an observed record",
            report["n_window_day_instances_backed_by_observation"],
        )
    )
    lines.append(
        _row(
            "unique participant-days inside windows",
            report["n_unique_participant_days_in_windows"],
        )
    )
    ratio = report.get("overlap_ratio")
    lines.append(
        _row("instances per unique participant-day", f"{ratio:.3f}" if ratio else "n/a")
    )

    lines += _section("PARTITIONS")
    lines.append(
        f"  {'partition':<14}{'participants':>14}{'windows':>12}{'usable':>12}{'days':>12}"
    )
    for name in PARTITION_NAMES:
        entry = report["splits"][name]
        lines.append(
            f"  {name:<14}{entry['n_participants']:>14}{entry['n_windows']:>12}"
            f"{entry['n_usable_windows']:>12}{entry['n_unique_participant_days']:>12}"
        )

    lines += _section("OUTCOMES")
    lines.append(
        _row("distinct outcome measurements (used by windows)", report["n_distinct_outcome_measurements"])
    )
    reuse = report["window_reuse_factor"]
    lines.append(
        _row("window reuse factor", f"{reuse:.4f}" if reuse is not None else "n/a")
    )

    lines += _section("SLIDING-WINDOW BOUND")
    lines.append(_row("formula", bound["formula"]))
    lines.append(_row("population checked", bound["population"]))
    lines.append(_row("n_windows", bound["n_windows"]))
    lines.append(_row("n_unique_days", bound["n_unique_days"]))
    lines.append(_row("P (participants with windows)", bound["n_participants"]))
    lines.append(_row("L (window days)", bound["window_days"]))
    lines.append(_row("bound: D - P*(L-1)", bound["bound_rhs"]))
    verdict = "HOLDS" if bound["holds"] else "DOES NOT HOLD"
    lines.append(
        _row(
            "verdict",
            f"{verdict} (slack {bound['slack']}; "
            f"{bound['n_boundary_or_gap_spanning_windows']} window(s) outside the population)",
        )
    )
    for name, check in bound["checks"].items():
        state = "holds" if check["holds"] else "violated"
        lines.append(
            _row(
                f"  check: {name}",
                f"n={check['n_windows']} vs bound {check['bound_rhs']} -> {state}",
            )
        )
    contiguity = bound["participant_contiguity"]
    lines.append(
        _row(
            "participants with contiguous observed days",
            f"{contiguity['n_contiguous']} contiguous / "
            f"{contiguity['n_non_contiguous']} gapped / "
            f"{contiguity['n_with_fewer_than_window_days']} shorter than L",
        )
    )
    lines.append("")
    lines.append("  assumption:")
    for chunk in _wrap(bound["assumption"], 72):
        lines.append(f"    {chunk}")
    lines.append("")

    lines += _section("INVARIANTS")
    for key, value in report["invariants"].items():
        lines.append(_row(key, "ok" if value else "FAILED"))
    return "\n".join(lines)


def _wrap(text: str, width: int) -> list[str]:
    """Wrap a paragraph into lines of at most ``width`` characters."""
    words = text.split()
    lines: list[str] = []
    current: list[str] = []
    for word in words:
        if current and sum(len(w) + 1 for w in current) + len(word) > width:
            lines.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        lines.append(" ".join(current))
    return lines


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_fractions(raw: str) -> dict[str, float]:
    """Parse ``"train,validation,test"`` fractions such as ``0.70,0.10,0.20``."""
    parts = [part.strip() for part in raw.split(",")]
    if len(parts) != len(PARTITION_NAMES):
        raise ReconciliationError(
            f"--fractions must hold {len(PARTITION_NAMES)} comma-separated numbers "
            f"(train,validation,test); got {raw!r}"
        )
    try:
        values = [float(part) for part in parts]
    except ValueError as exc:
        raise ReconciliationError(f"--fractions must be numeric; got {raw!r}") from exc
    fractions = dict(zip(PARTITION_NAMES, values, strict=True))
    if any(value <= 0.0 for value in fractions.values()):
        raise ReconciliationError(
            f"--fractions must all be > 0 (a zero fraction empties a partition); got {raw!r}"
        )
    if abs(sum(fractions.values()) - 1.0) > 1e-6:
        raise ReconciliationError(f"--fractions must sum to 1.0; got {raw!r}")
    return fractions


def main(argv: list[str] | None = None) -> int:
    """Entry point. Returns the process exit code."""
    parser = argparse.ArgumentParser(
        description=(
            "Reconcile window, participant-day and outcome counts for a dataset, "
            "and check the sliding-window bound "
            "n_windows <= n_unique_days - P * (L - 1)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--observations",
        type=Path,
        default=None,
        help="JSON Lines file of observations (fields per docs/DATA_DICTIONARY.md)",
    )
    parser.add_argument(
        "--synthetic",
        type=int,
        default=None,
        help="generate the synthetic fixture with this many participants",
    )
    parser.add_argument(
        "--days", type=int, default=120, help="days per participant in the synthetic fixture"
    )
    parser.add_argument("--window-days", type=int, default=14, help="window length L")
    parser.add_argument("--horizon-days", type=int, default=14, help="outcome horizon")
    parser.add_argument(
        "--min-history-days", type=int, default=7, help="minimum observed days per window"
    )
    parser.add_argument("--salt", default=DEFAULT_SALT, help="split salt")
    parser.add_argument(
        "--fractions",
        default="0.70,0.10,0.20",
        help="train,validation,test fractions",
    )
    parser.add_argument(
        "--json", dest="json_path", type=Path, default=None, help="write the report as JSON"
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit non-zero when the sliding-window bound is violated",
    )
    parser.add_argument("--quiet", action="store_true", help="suppress the table")
    args = parser.parse_args(argv)

    if args.observations is None and args.synthetic is None:
        parser.error("provide --observations PATH and/or --synthetic N")
    if args.observations is not None and args.synthetic is not None:
        parser.error("provide either --observations or --synthetic, not both")
    if args.synthetic is not None and args.synthetic < 1:
        parser.error("--synthetic must be >= 1")
    if args.days < 1:
        parser.error("--days must be >= 1")
    if args.window_days < 1:
        parser.error("--window-days must be >= 1")
    if args.horizon_days < 1:
        parser.error("--horizon-days must be >= 1")

    schema = default_behavioural_schema()
    try:
        fractions = _parse_fractions(args.fractions)
    except ReconciliationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        if args.synthetic is not None:
            observations = synthetic_observations(
                args.synthetic, args.days, args.horizon_days
            )
            source = {
                "kind": "synthetic",
                "description": (
                    f"synthetic fixture: {args.synthetic} participants x {args.days} days"
                ),
                "is_real_data": False,
                "n_participants": args.synthetic,
                "n_days": args.days,
                "note": "A fixture for verification. Never evidence about people.",
            }
        else:
            observations = load_observations(args.observations, schema)
            source = {
                "kind": "observations_file",
                "description": f"observations file: {args.observations}",
                "path": str(args.observations),
                "is_real_data": None,
                "note": "Provenance is not asserted by this tool.",
            }
        report = reconcile(
            observations,
            schema,
            window_days=args.window_days,
            horizon_days=args.horizon_days,
            min_history_days=args.min_history_days,
            fractions=fractions,
            salt=args.salt,
            source=source,
        )
    except ReconciliationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    if args.json_path is not None:
        write_json_atomic(args.json_path, _sanitize(report))
        if not args.quiet:
            print(f"\njson report written to {args.json_path}")

    if not args.quiet:
        print(render_report(report))

    bound_holds = bool(report["sliding_window_bound"]["holds"])
    invariants_hold = bool(report["invariants"]["all_invariants_hold"])
    if not invariants_hold:
        print("error: structural invariants failed", file=sys.stderr)
        return 2
    if args.strict and not bound_holds:
        print(
            "error: the sliding-window bound is violated: "
            f"{report['sliding_window_bound']['n_windows']} windows > "
            f"bound {report['sliding_window_bound']['bound_rhs']}",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

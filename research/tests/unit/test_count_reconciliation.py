"""Unit tests for the count-reconciliation tool.

The tool exists because the manuscript arithmetic audited in
``docs/ADVERSARIAL_SCIENTIFIC_AUDIT.md`` §2.3 (N-01) treated a window count
as if it implied a distinct person-day count. These tests pin the tool's
behaviour to the *production* windowing path (no re-implementation), check the
sliding-window bound in both directions, and prove that the checker is not
vacuous.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "reconcile_counts.py"

FEATURE_NAMES = (
    "hydration",
    "screen_time",
    "focus",
    "mood",
    "sleep",
    "relaxation",
    "physical_activity",
)


def _load_script_module() -> Any:
    """Import ``scripts/reconcile_counts.py`` as a module."""
    spec = importlib.util.spec_from_file_location("reconcile_counts_under_test", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reconcile_counts = _load_script_module()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def schema() -> Any:
    from neura_twin.data.schema import default_behavioural_schema

    return default_behavioural_schema()


@pytest.fixture(scope="module")
def fixture_observations() -> list[Any]:
    """A small synthetic fixture with known counts."""
    from neura_twin.data.synthetic import SyntheticConfig, generate_synthetic_observations

    return generate_synthetic_observations(
        SyntheticConfig(n_participants=6, n_days=40)
    )


@pytest.fixture(scope="module")
def report(fixture_observations: list[Any], schema: Any) -> dict[str, Any]:
    return reconcile_counts.reconcile(
        fixture_observations,
        schema,
        source={"kind": "synthetic", "description": "unit-test fixture"},
    )


def _run_cli(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    """Run the reconciliation script as a subprocess."""
    return subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *args],
        cwd=str(cwd or REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def _observation_row(observation: Any) -> dict[str, Any]:
    """Serialise an observation to a ``docs/DATA_DICTIONARY.md`` shaped row."""
    return {
        "participant_id": observation.participant_id,
        "timestamp": observation.timestamp.isoformat(),
        **{name: observation.features.get(name) for name in FEATURE_NAMES},
        "outcome_value": observation.outcome_value,
        "outcome_timestamp": (
            observation.outcome_timestamp.isoformat()
            if observation.outcome_timestamp
            else None
        ),
        "cohort": observation.cohort,
        "source": observation.source,
    }


# ---------------------------------------------------------------------------
# The counts reconcile with the production path
# ---------------------------------------------------------------------------


def test_counts_match_the_production_windowing_path(
    report: dict[str, Any], fixture_observations: list[Any], schema: Any
) -> None:
    """Every reported count is the count the production code produces."""
    from neura_twin.data.windows import (
        build_windows,
        exclusion_summary,
        usable_windows,
    )

    windows = build_windows(
        fixture_observations,
        schema,
        window_days=14,
        horizon_days=14,
        min_history_days=7,
    )
    usable = usable_windows(windows)

    assert report["n_windows_candidate"] == len(windows)
    assert report["n_windows_usable"] == len(usable)
    assert report["exclusions"] == exclusion_summary(windows)
    assert report["n_windows_excluded"] == len(windows) - len(usable)
    assert report["n_participants"] == len(
        {obs.participant_id for obs in fixture_observations}
    )
    assert report["n_unique_participant_days"] == len(
        {(obs.participant_id, obs.timestamp) for obs in fixture_observations}
    )
    assert report["n_outcome_records"] == sum(
        1 for obs in fixture_observations if obs.outcome_value is not None
    )
    assert report["n_observations"] == len(fixture_observations)
    assert report["invariants"]["all_invariants_hold"] is True


def test_every_window_has_the_declared_length(
    report: dict[str, Any], fixture_observations: list[Any], schema: Any
) -> None:
    """Each window's values length equals the window length."""
    from neura_twin.data.windows import build_windows

    windows = build_windows(
        fixture_observations,
        schema,
        window_days=14,
        horizon_days=14,
        min_history_days=7,
    )
    assert windows, "the fixture must produce windows"
    for window in windows:
        assert len(window.values) == 14
        assert len(window.missing) == len(window.values)
        assert (window.window_end - window.window_start).days + 1 == 14
    assert report["invariants"]["window_values_length_equals_window_days"] is True


def test_participants_never_span_partitions(
    report: dict[str, Any], fixture_observations: list[Any], schema: Any
) -> None:
    """No participant appears in two partitions."""
    from collections import Counter

    from neura_twin.data.splits import PARTITION_NAMES, assign_participants
    from neura_twin.data.windows import build_windows

    splits = report["splits"]
    assert set(splits) == set(PARTITION_NAMES)
    assert sum(entry["n_participants"] for entry in splits.values()) == report["n_participants"]
    assert sum(entry["n_windows"] for entry in splits.values()) == report["n_windows_candidate"]
    assert (
        sum(entry["n_usable_windows"] for entry in splits.values())
        == report["n_windows_usable"]
    )
    assert (
        sum(entry["n_unique_participant_days"] for entry in splits.values())
        == report["n_unique_participant_days"]
    )

    participants = sorted({obs.participant_id for obs in fixture_observations})
    manifest = assign_participants(
        participants,
        report["parameters"]["split_fractions"],
        salt=report["parameters"]["salt"],
    )
    assignments = list(manifest.assignment.values())
    assert len(assignments) == len(participants)
    assert len(set(assignments)) <= len(PARTITION_NAMES)

    # Every participant's windows must land in exactly one partition, and the
    # per-participant attribution must reproduce the reported totals.
    windows_per_participant = Counter(
        window.participant_id
        for window in build_windows(
            fixture_observations,
            schema,
            window_days=14,
            horizon_days=14,
            min_history_days=7,
        )
    )
    attributed: Counter[str] = Counter()
    for participant in participants:
        partition = manifest.partition_of(participant)
        assert partition in PARTITION_NAMES
        attributed[partition] += windows_per_participant[participant]
    for name in PARTITION_NAMES:
        assert attributed[name] == splits[name]["n_windows"]
    assert report["invariants"]["participants_never_span_partitions"] is True


# ---------------------------------------------------------------------------
# The sliding-window bound
# ---------------------------------------------------------------------------


def test_sliding_window_bound_holds_on_the_fixture(report: dict[str, Any]) -> None:
    """The bound is checked with the exact formula and holds on real records."""
    bound = report["sliding_window_bound"]
    assert bound["formula"] == "n_windows <= n_unique_days - P * (L - 1)"
    assert bound["holds"] is True
    assert bound["n_unique_days"] == report["n_unique_participant_days"]
    assert bound["n_participants"] == report["n_participants"]
    assert bound["window_days"] == report["parameters"]["window_days"]
    assert bound["n_windows"] == (
        bound["n_unique_days"] - bound["n_participants"] * (bound["window_days"] - 1)
    )
    assert bound["slack"] >= 0
    assert bound["assumption"], "the bound must state its assumption"
    assert "n_unique_days" in bound["assumption"]


def test_bound_checker_detects_a_deliberately_inconsistent_count() -> None:
    """The checker is not vacuous: an inconsistent count is rejected.

    The numbers are the ones audited in ``docs/ADVERSARIAL_SCIENTIFIC_AUDIT.md``
    §2.3 (N-01): 15,842 windows, 17,720 person-days, 494 participants.
    """
    check = reconcile_counts.check_sliding_window_bound(
        n_windows=15_842,
        n_unique_days=17_720,
        n_participants=494,
        window_days=14,
    )
    assert check["bound_rhs"] == 17_720 - 494 * 13
    assert check["holds"] is False
    assert check["slack"] < 0

    # A consistent count is accepted, so the check is not simply "always false".
    consistent = reconcile_counts.check_sliding_window_bound(
        n_windows=11_298,
        n_unique_days=17_720,
        n_participants=494,
        window_days=14,
    )
    assert consistent["holds"] is True
    assert consistent["slack"] == 0


def test_bound_violation_is_detected_end_to_end(tmp_path: Path) -> None:
    """A dataset that cannot satisfy the bound is reported as violating it."""
    from neura_twin.data.schema import Observation

    start = date(2026, 1, 1)
    rows = []
    for offset in range(5):  # fewer observed days than the window length
        timestamp = start + timedelta(days=offset)
        rows.append(
            _observation_row(
                Observation(
                    participant_id="pshort",
                    timestamp=timestamp,
                    features={
                        "hydration": 5.0,
                        "screen_time": 5.0,
                        "focus": 5.0,
                        "mood": 5.0,
                        "sleep": 5.0,
                        "relaxation": 5.0,
                        "physical_activity": True,
                    },
                    outcome_value=0.5,
                    outcome_timestamp=timestamp,
                    cohort="test",
                    source="fixture",
                )
            )
        )
    observations_path = tmp_path / "short.jsonl"
    observations_path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )

    json_path = tmp_path / "short.json"
    completed = _run_cli(
        "--observations", str(observations_path), "--json", str(json_path)
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    bound = payload["sliding_window_bound"]
    assert bound["holds"] is False
    assert bound["n_windows"] > bound["bound_rhs"]

    # --strict turns the violation into a non-zero exit.
    strict = _run_cli("--observations", str(observations_path), "--strict", "--quiet")
    assert strict.returncode != 0
    assert "bound" in strict.stderr.lower()


# ---------------------------------------------------------------------------
# Overlap and outcome reuse
# ---------------------------------------------------------------------------


def test_window_day_instances_exceed_unique_participant_days(
    report: dict[str, Any],
) -> None:
    """The overlap the earlier audit ignored is reported explicitly."""
    instances = report["n_window_day_instances"]
    unique_days = report["n_unique_participant_days_in_windows"]
    assert instances > unique_days
    assert instances == report["n_windows_candidate"] * report["parameters"]["window_days"]
    assert unique_days == report["n_unique_participant_days"]
    assert report["overlap_ratio"] == pytest.approx(instances / unique_days)
    assert report["invariants"]["overlap_present"] is True


def test_reuse_factor_equals_windows_over_distinct_measurements(
    report: dict[str, Any], fixture_observations: list[Any], schema: Any
) -> None:
    """The reuse factor is the window count over the distinct measurements."""
    from neura_twin.data.windows import (
        build_windows,
        count_distinct_outcomes,
        usable_windows,
        window_reuse_factor,
    )

    usable = usable_windows(
        build_windows(
            fixture_observations,
            schema,
            window_days=14,
            horizon_days=14,
            min_history_days=7,
        )
    )
    distinct = count_distinct_outcomes(usable)
    assert report["n_distinct_outcome_measurements"] == distinct
    assert report["window_reuse_factor"] == pytest.approx(
        len(usable) / distinct
    )
    assert report["window_reuse_factor"] == pytest.approx(window_reuse_factor(usable))


# ---------------------------------------------------------------------------
# The CLI contract
# ---------------------------------------------------------------------------


def test_json_output_parses_and_contains_every_required_key(tmp_path: Path) -> None:
    """The machine-readable output is complete and strict JSON."""
    json_path = tmp_path / "counts.json"
    completed = _run_cli("--synthetic", "4", "--days", "40", "--json", str(json_path))
    assert completed.returncode == 0, completed.stderr
    assert json_path.exists()

    def _reject_constant(name: str) -> float:
        raise AssertionError(f"the JSON report contains the non-standard literal {name}")

    payload = json.loads(
        json_path.read_text(encoding="utf-8"), parse_constant=_reject_constant
    )
    missing = set(reconcile_counts.REQUIRED_JSON_KEYS) - set(payload)
    assert not missing, f"the JSON report is missing keys: {sorted(missing)}"

    assert set(payload["splits"]) == {"train", "validation", "test"}
    for entry in payload["splits"].values():
        assert "n_windows" in entry
        assert "n_participants" in entry

    bound = payload["sliding_window_bound"]
    for key in ("formula", "holds", "assumption", "bound_rhs", "checks"):
        assert key in bound
    assert isinstance(payload["exclusions"], dict)
    assert sum(payload["exclusions"].values()) == payload["n_windows_excluded"]
    assert payload["windows_per_participant"]["min"] >= 0
    assert payload["windows_per_participant"]["max"] >= payload["windows_per_participant"]["min"]


def test_jsonl_input_reproduces_the_in_process_counts(
    report: dict[str, Any], fixture_observations: list[Any], tmp_path: Path
) -> None:
    """The JSON Lines reader reconstructs the same counts as the in-memory path."""
    observations_path = tmp_path / "observations.jsonl"
    observations_path.write_text(
        "\n".join(
            json.dumps(_observation_row(obs)) for obs in fixture_observations
        )
        + "\n",
        encoding="utf-8",
    )
    json_path = tmp_path / "counts.json"
    completed = _run_cli(
        "--observations", str(observations_path), "--json", str(json_path)
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    for key in (
        "n_observations",
        "n_participants",
        "n_unique_participant_days",
        "n_outcome_records",
        "n_windows_candidate",
        "n_windows_usable",
        "n_windows_excluded",
        "n_window_day_instances",
        "n_unique_participant_days_in_windows",
    ):
        assert payload[key] == report[key], key
    assert payload["exclusions"] == report["exclusions"]
    assert payload["sliding_window_bound"]["holds"] is True


def test_help_is_available() -> None:
    """The script documents its interface."""
    completed = _run_cli("--help")
    assert completed.returncode == 0
    for flag in ("--observations", "--synthetic", "--days", "--json"):
        assert flag in completed.stdout


def test_missing_observations_file_exits_non_zero(tmp_path: Path) -> None:
    """A missing file is reported plainly and never faked."""
    missing_path = tmp_path / "absent.jsonl"
    completed = _run_cli("--observations", str(missing_path))
    assert completed.returncode != 0
    assert "not found" in completed.stderr
    assert str(missing_path) in completed.stderr
    assert completed.stdout.strip() == ""


def test_malformed_rows_are_refused(tmp_path: Path) -> None:
    """A malformed row fails loudly instead of being skipped."""
    observations_path = tmp_path / "malformed.jsonl"
    observations_path.write_text(
        json.dumps({"timestamp": "2026-01-01"}) + "\n", encoding="utf-8"
    )
    completed = _run_cli("--observations", str(observations_path))
    assert completed.returncode != 0
    assert "malformed" in completed.stderr.lower()


def test_duplicate_participant_days_are_refused(tmp_path: Path) -> None:
    """A duplicated participant-day is an error, not a silently merged row."""
    row = {
        "participant_id": "pdup",
        "timestamp": "2026-01-01",
        "hydration": 5.0,
        "screen_time": 5.0,
        "focus": 5.0,
        "mood": 5.0,
        "sleep": 5.0,
        "relaxation": 5.0,
        "physical_activity": True,
        "outcome_value": 0.5,
        "outcome_timestamp": "2026-01-01",
    }
    observations_path = tmp_path / "duplicate.jsonl"
    observations_path.write_text(
        json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8"
    )
    completed = _run_cli("--observations", str(observations_path))
    assert completed.returncode != 0
    assert "duplicate" in completed.stderr.lower()

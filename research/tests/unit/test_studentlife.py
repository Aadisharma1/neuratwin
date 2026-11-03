"""Tests for the StudentLife ingestion, against a minimal hand-written fixture.

The fixture reproduces the mirror's parsing rules (two header rows, a `time`
separator, daily rows) with far fewer columns than the real 106-column CSV,
so the alignment is verifiable by eye.
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from neura_twin.data.provenance import DatasetKind, DatasetProvenance, FeatureProvenance
from neura_twin.data.studentlife import (
    CHANNEL_SOURCES,
    OUTCOME_CHANNEL,
    StudentLifeError,
    build_studentlife_schema,
    download_studentlife,
    load_studentlife_observations,
    parse_daily_aggregate,
    summarise_source,
)


def _build_header() -> tuple[list[str], list[str], list[str]]:
    """Build aligned header rows: (statistics, channels, the time separator).

    Each body channel gets exactly four statistics (sum, mean, std, max).
    The tail is the outcome block: three stress_level columns with
    statistics min, max and mean.
    """
    statistics: list[str] = [""]
    channels: list[str] = [""]
    for channel, source_channel, statistic in CHANNEL_SOURCES:
        for stat in ("sum", "mean", "std", "max"):
            statistics.append(stat)
            channels.append(source_channel)
    for stat in ("min", "max", "mean"):
        statistics.append(stat)
        channels.append(OUTCOME_CHANNEL)
    separator = ["time"] + [""] * (len(statistics) - 1)
    return statistics, channels, separator


def _write_fixture_csv(tmp_path, student: str, rows: list[tuple[str, list[float]]]):
    """Write one student's daily-aggregate CSV with an aligned header."""
    statistics, channels, separator = _build_header()
    source = tmp_path / "studentlife" / student.replace(" ", "_")
    source.mkdir(parents=True, exist_ok=True)
    lines = [",".join(statistics), ",".join(channels), ",".join(separator)]
    for day, values in rows:
        lines.append(",".join([day] + [f"{v:.4f}" for v in values]))
    (source / "one_day_aggregate.csv").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return source / "one_day_aggregate.csv"


def _fixture_rows(base_day: int, base_hours: float) -> list[tuple[str, list[float]]]:
    """Three days of data, one value per column, in header order."""
    rows = []
    for day_index in range(3):
        day = date(2026, 1, 1) + timedelta(days=base_day + day_index)
        values: list[float] = []
        for channel, _, statistic in CHANNEL_SOURCES:
            for stat in ("sum", "mean", "std", "max"):
                if stat == "mean":
                    values.append(base_hours + day_index * 0.5)
                elif stat == "sum":
                    values.append((base_hours + day_index * 0.5) * 24)
                elif stat == "std":
                    values.append(0.5)
                else:
                    values.append(10.0)
        stress = 2.0 + day_index * 0.5
        values.extend([stress - 0.5, stress + 0.5, stress])
        rows.append((day.isoformat(), values))
    return rows


class TestParsing:
    def test_the_two_row_header_is_parsed_correctly(self, tmp_path):
        csv_path = _write_fixture_csv(tmp_path, "student 1", _fixture_rows(0, 7.0))
        parsed = parse_daily_aggregate(csv_path)
        assert len(parsed) == 3, f"expected 3 days, got {sorted(parsed)}"
        first_day = sorted(parsed)[0]
        assert parsed[first_day]["sleep"]["value"] == pytest.approx(7.0)
        assert parsed[first_day]["physical_activity"]["value"] == pytest.approx(7.0)
        assert parsed[first_day][OUTCOME_CHANNEL]["value"] == pytest.approx(2.0)

    def test_the_real_mirrors_tail_swapped_header_parses(self, tmp_path):
        """Regression: on the real mirror the outcome block swaps the two
        header rows — row 1 carries the CHANNEL name (stress_level) and
        row 2 the STATISTIC (min/max/mean) — while the body columns carry
        (row-1 statistic, row-2 channel). Found on the dgxa100 server run
        2026-11-03: every file was rejected with "no column for the
        outcome channel 'stress_level'". The parser must match the
        (channel, statistic) pair in either row order.
        """
        stats_row, channels_row, separator = _build_header()
        # Real-mirror tail shape: the outcome block's cells swap rows.
        real_row0 = list(stats_row)
        real_row1 = list(channels_row)
        n = len(real_row0)
        for i in range(n - 3, n):  # the three outcome columns
            real_row0[i], real_row1[i] = real_row1[i], real_row0[i]
        lines = [",".join(real_row0), ",".join(real_row1), ",".join(separator)]
        for day, values in _fixture_rows(0, 7.0):
            lines.append(",".join([day] + [f"{v:.4f}" for v in values]))
        csv_path = tmp_path / "studentlife" / "student 1" / "one_day_aggregate.csv"
        csv_path.parent.mkdir(parents=True)
        csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        parsed = parse_daily_aggregate(csv_path)
        assert len(parsed) == 3
        first_day = sorted(parsed)[0]
        assert parsed[first_day]["sleep"]["value"] == pytest.approx(7.0)
        assert parsed[first_day][OUTCOME_CHANNEL]["value"] == pytest.approx(2.0)


class TestSchema:
    def test_the_channels_are_the_ones_the_source_verifies(self):
        schema = build_studentlife_schema()
        assert tuple(f.name for f in schema.features) == tuple(
            c for c, _, _ in CHANNEL_SOURCES
        )

    def test_no_channel_is_fabricated(self):
        schema = build_studentlife_schema()
        names = set(schema.feature_names)
        for absent in ("hydration", "mood", "focus", "relaxation"):
            assert absent not in names

    def test_the_outcome_is_a_forecast_target(self):
        schema = build_studentlife_schema()
        assert schema.outcome.min_horizon_days >= 1
        assert schema.outcome.independently_measured is True

    def test_the_outcome_is_not_an_input(self):
        schema = build_studentlife_schema()
        assert OUTCOME_CHANNEL not in schema.feature_names
        assert OUTCOME_CHANNEL in schema.forbidden_columns


class TestIngestion:
    def test_observations_are_validated_and_complete(self, tmp_path):
        source = tmp_path / "studentlife"
        for student, base, hours in (
            ("student 1", 0, 7.0),
            ("student 2", 1, 6.0),
        ):
            _write_fixture_csv(tmp_path, student, _fixture_rows(base, hours))
        observations = load_studentlife_observations(source)
        assert len(observations) == 6
        participants = {o.participant_id for o in observations}
        assert participants == {"student_1", "student_2"}
        for obs in observations:
            assert obs.outcome_value is not None
            assert obs.features["sleep"] is not None

    def test_summary_reports_the_counts(self, tmp_path):
        source = tmp_path / "studentlife"
        for student, base in (("student 1", 0), ("student 2", 1)):
            _write_fixture_csv(tmp_path, student, _fixture_rows(base, 7.0))
        observations = load_studentlife_observations(source)
        summary = summarise_source(observations)
        assert summary["n_participants"] == 2
        assert summary["n_observations"] == 6


class TestProvenance:
    def test_the_manifest_is_a_licensed_real_dataset(self, tmp_path):
        from neura_twin.experiments.provenance_gate import (
            ExecutionMode,
            ProvenanceGate,
        )

        source = tmp_path / "studentlife"
        _write_fixture_csv(tmp_path, "student 1", _fixture_rows(0, 7.0))
        observations = load_studentlife_observations(source)
        schema = build_studentlife_schema()
        manifest = DatasetProvenance(
            dataset_id="studentlife",
            dataset_version="2014-public-mirror",
            kind=DatasetKind.REAL,
            fingerprint="studentlife-fixture",
            schema_version=schema.version,
            features={
                f.name: FeatureProvenance(
                    name=f.name,
                    source_file=f.source_id,
                    units=f.unit,
                    documented=f.provenance_verified,
                    verified=f.provenance_verified,
                    notes=f"StudentLife {f.description}",
                )
                for f in schema.features
            },
            outcome_name=schema.outcome.name,
            outcome_instrument=schema.outcome.instrument,
            licence="public research data",
            n_participants=1,
            n_observations=len(observations),
            notes="StudentLife corpus (Wang et al., UbiComp 2014)",
        )
        report = ProvenanceGate(
            ExecutionMode.PRIMARY_REAL_DATA,
            schema=schema,
            manifest=manifest,
        ).evaluate()
        provenance_errors = [
            i for i in report.errors if i.code.startswith("feature_")
        ]
        assert not provenance_errors, provenance_errors
        assert report.target_validity_status == "valid_future_outcome"


class TestDownload:
    def test_a_missing_student_is_skipped_and_recorded(self, tmp_path, monkeypatch):
        import urllib.error

        from neura_twin.data.studentlife import download_studentlife

        class FakeResponse:
            def __init__(self, body: bytes):
                self.body = body

            def read(self):
                return self.body

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        def fake_urlopen(url, timeout=None):
            if "absent" in url:
                raise urllib.error.HTTPError(url, 404, "not found", None, None)
            return FakeResponse(b"a,b\n1,2\n")

        monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
        written = download_studentlife(
            tmp_path, students=["student present", "student absent"]
        )
        assert len(written) == 1
        assert written[0].read_bytes() == b"a,b\n1,2\n"

    def test_an_empty_download_is_an_error(self, tmp_path, monkeypatch):
        import urllib.error

        from neura_twin.data.studentlife import download_studentlife

        def fake_urlopen(url, timeout=None):
            raise urllib.error.HTTPError(url, 404, "not found", None, None)

        monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
        with pytest.raises(StudentLifeError):
            download_studentlife(tmp_path, students=["student absent"])

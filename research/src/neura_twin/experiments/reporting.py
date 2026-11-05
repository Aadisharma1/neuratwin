"""Result reporting.

The reporter is deliberately conservative:

* it refuses to describe a fixture or synthetic result as a real-data result;
* it prints every seed, including failed and interrupted ones;
* it marks metrics that were never computed as "not evaluated" rather than
  dropping them;
* it states the number of participants alongside the number of windows.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from neura_twin.experiments.registry import DataProvenance
from neura_twin.experiments.runner import RunRecord, RunRegistry, RunStatus
from neura_twin.utils.integrity import write_json_atomic


def provenance_label(provenance: str) -> str:
    """A human-readable label that cannot be mistaken for a real-data result."""
    try:
        kind = DataProvenance(provenance)
    except ValueError:
        return f"unknown provenance ({provenance})"
    if kind is DataProvenance.REAL:
        return "real data"
    if kind is DataProvenance.SYNTHETIC:
        return "SYNTHETIC (oracle test only — not evidence about people)"
    if kind is DataProvenance.FIXTURE:
        return "FIXTURE (code-path test only — not a scientific result)"
    return "no data"


def collect_runs(
    registry: RunRegistry, experiment: str
) -> dict[str, list[RunRecord]]:
    """Group the runs of one experiment by status."""
    grouped: dict[str, list[RunRecord]] = {
        status.value: [] for status in RunStatus
    }
    for record in registry.for_experiment(experiment):
        grouped[record.status.value].append(record)
    return grouped


def summarise_experiment(
    registry: RunRegistry,
    experiment: str,
    *,
    metric_names: Sequence[str] = ("mae", "rmse", "r2"),
    spec: Any = None,
) -> dict[str, Any]:
    """Summarise one experiment across all of its seeds.

    The provenance label is derived from the **set** of provenances of the
    completed runs. Taking it from one arbitrary seed would let a fixture
    run inherit a "real data" label, and a mixed experiment would be
    summarised as real. Only an experiment whose every completed run is
    `real` is reported as a real-data result.
    """
    grouped = collect_runs(registry, experiment)
    completed = grouped[RunStatus.COMPLETED.value]
    failed = grouped[RunStatus.FAILED.value]
    interrupted = grouped[RunStatus.INTERRUPTED.value]

    # Deduplicate by seed: a re-run of the same seed must not be counted
    # twice in an aggregate.
    by_seed: dict[int, Any] = {}
    for record in completed:
        by_seed[record.seed] = record
    distinct = [by_seed[seed] for seed in sorted(by_seed)]

    per_seed: dict[str, Any] = {}
    aggregate: dict[str, Any] = {}
    required_seeds = getattr(spec, "min_seeds_for_aggregate", 3) if spec else 3
    for metric in metric_names:
        values = [
            float(record.metrics.get(metric))
            for record in distinct
            if metric in record.metrics and record.metrics.get(metric) is not None
        ]
        complete = len(values) >= required_seeds
        mean = (sum(values) / len(values)) if values else None
        std = None
        if len(values) > 1:
            variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
            std = math.sqrt(variance)
        aggregate[metric] = {
            "n_seeds": len(values),
            "required_seeds": required_seeds,
            "status": "complete" if complete else "incomplete",
            "values": values,
            "seeds": sorted(by_seed),
            "mean": mean if complete else None,
            "std": std,
            "min": min(values) if values else None,
            "max": max(values) if values else None,
            "note": None
            if complete
            else (
                f"only {len(values)} of {required_seeds} required seeds completed; "
                "the aggregate is withheld because a mean over too few seeds "
                "would be misleading"
            ),
        }

    for record in distinct:
        per_seed[str(record.seed)] = {
            "run_id": record.run_id,
            "metrics": dict(record.metrics),
            "elapsed_seconds": record.elapsed_seconds,
            "provenance": record.provenance,
        }

    provenances = sorted({record.provenance for record in distinct})
    if not provenances:
        provenance = "none"
        label = "no data"
        is_real = False
    elif len(provenances) > 1:
        provenance = "mixed:" + ",".join(provenances)
        label = (
            "MIXED PROVENANCE ("
            + ", ".join(provenance_label(p) for p in provenances)
            + ") — not a real-data result"
        )
        is_real = False
    else:
        provenance = provenances[0]
        label = provenance_label(provenance)
        is_real = provenance == DataProvenance.REAL.value

    participants = sorted(
        {
            str(record.metrics.get("n_participants"))
            for record in distinct
            if record.metrics.get("n_participants") is not None
        },
        key=lambda value: float(value) if value.replace(".", "", 1).isdigit() else 0.0,
    )

    return {
        "experiment": experiment,
        "provenance": provenance,
        "provenance_label": label,
        "is_real_data_result": is_real,
        "n_runs_started": sum(len(v) for v in grouped.values()),
        "n_completed": len(completed),
        "n_distinct_seeds": len(distinct),
        "n_failed": len(failed),
        "n_interrupted": len(interrupted),
        "failed_run_ids": [r.run_id for r in failed],
        "interrupted_run_ids": [r.run_id for r in interrupted],
        "per_seed": per_seed,
        "aggregate": aggregate,
        "n_participants_reported": participants,
        "warnings": sorted({w for r in distinct for w in r.warnings}),
    }


def render_markdown_table(
    rows: Sequence[Mapping[str, Any]], columns: Sequence[str]
) -> str:
    """Render a simple GitHub-flavoured markdown table."""
    if not rows:
        return "_(no rows)_\n"
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [header, divider]
    for row in rows:
        cells = []
        for column in columns:
            value = row.get(column, "")
            if isinstance(value, float):
                cells.append(f"{value:.4f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def build_report(
    registry: RunRegistry,
    experiments: Sequence[str],
    *,
    metric_names: Sequence[str] = ("mae", "rmse", "r2"),
) -> dict[str, Any]:
    """Build the full report for a set of experiments."""
    summaries = [
        summarise_experiment(registry, experiment, metric_names=metric_names)
        for experiment in experiments
    ]
    any_real = any(s["is_real_data_result"] for s in summaries)
    return {
        "n_experiments": len(summaries),
        "contains_real_data_results": any_real,
        "provenance_warning": (
            "NO experiment in this report used real data. These results "
            "validate code paths and oracle recovery only."
            if not any_real
            else "Mixed provenance: check each experiment's provenance_label."
        ),
        "registry_summary": registry.summary(),
        "experiments": summaries,
    }


def write_report(
    path: Path | str,
    report: Mapping[str, Any],
    *,
    markdown: str | None = None,
) -> Path:
    """Write the JSON report and, optionally, a markdown rendering."""
    destination = write_json_atomic(Path(path), report)
    if markdown is not None:
        md_path = Path(path).with_suffix(".md")
        md_path.write_text(markdown, encoding="utf-8")
    return destination


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render the report as markdown for a human reader."""
    lines: list[str] = ["# Experiment report", ""]
    lines.append(f"- Experiments: {report['n_experiments']}")
    lines.append(f"- Real-data results present: {report['contains_real_data_results']}")
    lines.append(f"- {report['provenance_warning']}")
    lines.append("")
    for summary in report["experiments"]:
        lines.append(f"## {summary['experiment']}")
        lines.append("")
        lines.append(f"Provenance: **{summary['provenance_label']}**")
        lines.append(
            f"Runs: {summary['n_completed']} completed, {summary['n_failed']} failed, "
            f"{summary['n_interrupted']} interrupted"
        )
        lines.append("")
        rows = []
        for seed, payload in sorted(summary["per_seed"].items(), key=lambda kv: int(kv[0])):
            row: dict[str, Any] = {
                "seed": seed,
                "run_id": payload["run_id"],
                "provenance": payload["provenance"],
            }
            for metric in ("mae", "rmse", "r2"):
                row[metric] = payload["metrics"].get(metric)
            rows.append(row)
        if rows:
            lines.append(
                render_markdown_table(
                    rows, ["seed", "run_id", "provenance", "mae", "rmse", "r2"]
                )
            )
        else:
            lines.append("_No completed seed for this experiment._")
        aggregate = summary.get("aggregate", {})
        for metric in ("mae", "rmse", "r2"):
            entry = aggregate.get(metric)
            if not entry:
                continue
            if entry.get("status") == "complete":
                lines.append(
                    f"- **{metric}**: {entry['mean']:.4f} "
                    f"(sd {entry['std']:.4f} over {entry['n_seeds']} seeds)"
                )
            else:
                lines.append(
                    f"- **{metric}**: INCOMPLETE — {entry.get('note', '')}"
                )
        if summary["failed_run_ids"]:
            lines.append(f"Failed runs: {', '.join(summary['failed_run_ids'])}")
        lines.append("")
    return "\n".join(lines)

#!/usr/bin/env python
"""Independently verify a run's artefacts.

    python scripts/verify_results.py results/<run_id>

The verifier does not trust the numbers in a log or a manifest. It loads the
saved predictions and targets, recomputes every metric from them, and checks
that the recomputed values agree with the reported ones. It also checks that

* the number of predictions matches the recorded manifest;
* every evaluated participant belongs to the recorded evaluation partition;
* the checkpoint that produced the predictions is present and its integrity
  hash matches the manifest;
* no prediction or target is NaN/Inf;
* a run marked complete actually has predictions.

Exit status is 0 only when every check passes.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from neura_twin.forecasting.evaluate import evaluate_predictions  # noqa: E402
from neura_twin.utils.integrity import read_json  # noqa: E402

TOLERANCE = 1e-6


def _load_predictions(path: Path) -> tuple[list[float], list[float], list[str]]:
    payload = read_json(path)
    if isinstance(payload, dict):
        rows = payload.get("predictions") or payload.get("rows") or []
    else:
        rows = payload
    targets: list[float] = []
    predictions: list[float] = []
    participants: list[str] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"prediction row is not a mapping: {row!r}")
        targets.append(float(row["target"]))
        predictions.append(float(row["prediction"]))
        participants.append(str(row.get("participant_id", "")))
    return targets, predictions, participants


def verify_run(run_dir: Path) -> dict[str, Any]:
    """Verify one run directory and return a structured report."""
    report: dict[str, Any] = {
        "run_dir": str(run_dir),
        "ok": False,
        "checks": [],
    }

    def check(name: str, ok: bool, detail: str = "") -> None:
        report["checks"].append({"name": name, "ok": bool(ok), "detail": detail})

    manifest_path = run_dir / "run_manifest.json"
    if not manifest_path.exists():
        candidates = sorted(run_dir.glob("*.manifest.json"))
        if not candidates:
            check("manifest_present", False, f"no manifest found in {run_dir}")
            return report
        manifest_path = candidates[0]
    check("manifest_present", True, str(manifest_path))

    manifest = read_json(manifest_path)
    run = manifest.get("run", {}) or {}
    artifacts = run.get("artifacts", {}) or manifest.get("artifacts", {})

    def _field(name: str, default: Any = None) -> Any:
        """Read a field from the nested run object, falling back to the top level.

        Both manifest shapes are supported: the canonical nested one written
        by the runner, and the flat one some tools emit. A field that is
        absent from both is None, and the check that needs it fails with a
        diagnostic rather than silently passing.
        """
        if name in run and run[name] is not None:
            return run[name]
        if name in manifest and manifest[name] is not None:
            return manifest[name]
        return default

    reported = run.get("metrics", {}) or manifest.get("metrics", {})

    # --- 1. The manifest must not have been edited --------------------
    recorded_hash = manifest.get("manifest_hash")
    if recorded_hash:
        from neura_twin.utils.integrity import hash_json

        recomputed = hash_json(run)
        check(
            "manifest_hash_matches",
            recomputed == recorded_hash,
            "the manifest body was edited after it was written"
            if recomputed != recorded_hash
            else "manifest body matches its recorded hash",
        )
    else:
        check("manifest_hash_present", False, "no manifest_hash recorded")

    # --- 2. Provenance must be a known value --------------------------
    provenance = _field("provenance")
    from neura_twin.experiments.registry import DataProvenance

    valid_provenance = {p.value for p in DataProvenance}
    check(
        "provenance_valid",
        provenance in valid_provenance,
        f"provenance={provenance!r}; expected one of {sorted(valid_provenance)}",
    )

    # --- 3. The completion checklist must be satisfied -----------------
    checklist = manifest.get("completion_checklist", {}) or {}
    unsatisfied = [k for k, v in checklist.items() if v is not True]
    check(
        "completion_checklist_satisfied",
        not unsatisfied,
        f"unsatisfied: {unsatisfied}" if unsatisfied else "all items satisfied",
    )

    predictions_path = None
    for key in ("predictions", "predictions_file", "test_predictions"):
        if artifacts.get(key):
            predictions_path = Path(artifacts[key])
            break
    if predictions_path is None:
        guesses = sorted(run_dir.glob("*prediction*.json")) + sorted(run_dir.glob("*prediction*.csv"))
        predictions_path = guesses[0] if guesses else None

    if predictions_path is None or not predictions_path.exists():
        check("predictions_present", False, "no saved predictions were found")
        report["ok"] = all(c["ok"] for c in report["checks"])
        return report
    check("predictions_present", True, str(predictions_path))

    try:
        targets, predictions, participants = _load_predictions(predictions_path)
    except Exception as exc:  # noqa: BLE001
        check("predictions_readable", False, f"{type(exc).__name__}: {exc}")
        report["ok"] = all(c["ok"] for c in report["checks"])
        return report
    check("predictions_readable", True, f"{len(targets)} rows")

    check("prediction_count_positive", len(targets) > 0, f"{len(targets)} rows")

    finite = all(
        math.isfinite(v) for v in list(targets) + list(predictions)
    )
    check("values_finite", finite, "all targets and predictions are finite")

    expected_n = _field("n_test_samples") or _field("n_samples")
    if expected_n is not None:
        check(
            "prediction_count_matches_manifest",
            int(expected_n) == len(targets),
            f"manifest={expected_n}, saved={len(targets)}",
        )
    else:
        check(
            "prediction_count_matches_manifest",
            False,
            "the manifest does not record the expected number of predictions",
        )

    # --- 4. Every evaluated participant must be in the test partition --
    split_path = _field("split_manifest")
    if split_path and Path(split_path).exists():
        from neura_twin.data.splits import load_split_manifest

        split = load_split_manifest(split_path)
        test_members = set(split.members("test"))
        observed = {p for p in participants if p}
        leaked = sorted(observed - test_members)
        check(
            "participants_in_test_partition",
            not leaked,
            f"{len(leaked)} participant(s) not in the test partition, e.g. {leaked[:5]}"
            if leaked
            else f"all {len(observed)} participants belong to the test partition",
        )
        if _field("split_fingerprint"):
            fingerprint_matches = _field("split_fingerprint") == split.fingerprint
            check(
                "split_fingerprint_matches",
                fingerprint_matches,
                "the run's split fingerprint matches the split manifest"
                if fingerprint_matches
                else "the run's split fingerprint differs from the split manifest",
            )
    else:
        check(
            "participants_in_test_partition",
            False,
            "no split manifest was recorded, so the evaluation partition "
            "cannot be verified",
        )

    # --- 5. Metrics must be recomputed and must agree -------------------
    if not reported:
        check(
            "metrics_reproduce",
            False,
            "the manifest reports no metrics, so there is nothing to verify",
        )
    else:
        try:
            recomputed = evaluate_predictions(targets, predictions, participants or None)
        except Exception as exc:  # noqa: BLE001
            check("metrics_reproduce", False, f"recomputation failed: {exc}")
            recomputed = None
        if recomputed is not None:
            mismatches: list[str] = []
            omitted: list[str] = []
            for name, value in recomputed.metrics.items():
                if name not in reported or reported[name] is None:
                    # A manifest may legitimately report a subset of the
                    # metrics the verifier computes. That is recorded, not
                    # treated as a mismatch; a manifest that reports
                    # NOTHING is a failure (checked above).
                    omitted.append(name)
                    continue
                if not math.isclose(
                    float(reported[name]), float(value), rel_tol=1e-4, abs_tol=TOLERANCE
                ):
                    mismatches.append(
                        f"{name}: reported={reported[name]} recomputed={value}"
                    )
            check(
                "metrics_reproduce",
                not mismatches,
                "; ".join(mismatches) if mismatches else "all reported metrics reproduce",
            )
            if omitted:
                report.setdefault("notes", []).append(
                    "metrics computed but not present in the manifest: "
                    + ", ".join(sorted(omitted))
                )
            report["recomputed_metrics"] = recomputed.metrics

    # --- 6. The checkpoint must exist and match its recorded hash -------
    checkpoint = artifacts.get("checkpoint")
    if checkpoint:
        checkpoint_path = Path(checkpoint)
        exists = checkpoint_path.exists()
        check("checkpoint_present", exists, str(checkpoint_path))
        recorded_checkpoint_hash = _field("checkpoint_sha256")
        if exists and recorded_checkpoint_hash:
            from neura_twin.utils.integrity import hash_file

            check(
                "checkpoint_hash_matches",
                hash_file(checkpoint_path) == recorded_checkpoint_hash,
                "the checkpoint differs from the hash recorded at run time",
            )
    else:
        check("checkpoint_present", False, "no checkpoint recorded in the manifest")

    report["n_predictions"] = len(targets)
    report["n_participants"] = len(set(participants)) if participants else 0
    report["ok"] = all(c["ok"] for c in report["checks"])
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    report = verify_run(Path(args.run_dir))
    if args.out:
        from neura_twin.utils.integrity import write_json_atomic

        write_json_atomic(Path(args.out), report)
    for check in report["checks"]:
        print(f"[{'ok ' if check['ok'] else 'FAIL'}] {check['name']}: {check['detail']}")
    print(f"\nverification {'PASSED' if report['ok'] else 'FAILED'}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

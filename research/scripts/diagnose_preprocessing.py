#!/usr/bin/env python
"""Quantify the preprocessing correction as a labelled diagnostic.

    python scripts/diagnose_preprocessing.py --out results/preprocessing_diagnostic.json

This compares the corrected production preprocessing against a deliberately
defective reference implementation on the SAME fixture, target, model
configuration, seed and split. The defective reference exists only inside
this script: it is never reinstated in production code.

**What the numbers do and do not show.** The fixture is a synthetic oracle
whose target is a closed-form function of the input window. A high R² here
therefore demonstrates that the *pipeline* is consistent; it is not
evidence of prospective predictive performance, and the report says so.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from neura_twin.data.preprocessing import Preprocessor, fit_preprocessor  # noqa: E402
from neura_twin.data.schema import default_behavioural_schema  # noqa: E402
from neura_twin.data.splits import assign_participants  # noqa: E402
from neura_twin.data.synthetic import (  # noqa: E402
    SyntheticConfig,
    generate_synthetic_observations,
)
from neura_twin.data.windows import (  # noqa: E402
    apply_preprocessor,
    build_windows,
    usable_windows,
)
from neura_twin.forecasting.baselines import FitContext, build_baseline  # noqa: E402
from neura_twin.forecasting.evaluate import evaluate_predictions  # noqa: E402


def defective_apply_preprocessor(
    windows, preprocessor: Preprocessor
) -> list:
    """The pre-correction behaviour: a missing cell is filled with the RAW
    train-fitted median while every observed cell is min-max scaled.

    Retained here only as the comparison arm of a diagnostic.
    """
    from neura_twin.data.windows import SampleWindow

    out: list[SampleWindow] = []
    for window in windows:
        new_values = []
        for row, row_missing in zip(window.values, window.missing):
            new_row = []
            for name, value, is_missing in zip(
                preprocessor.feature_names, row, row_missing
            ):
                if is_missing:
                    # The defect: raw scale, no transformation.
                    new_row.append(preprocessor._fallback(name))  # noqa: SLF001
                    continue
                state = preprocessor.channels.get(name)
                if state is None:
                    new_row.append(value)
                elif state.is_binary:
                    new_row.append(1.0 if value >= 0.5 else 0.0)
                else:
                    span = state.maximum - state.minimum
                    new_row.append(
                        0.0
                        if span <= 1e-12
                        else (value - state.minimum) / span
                    )
            new_values.append(new_row)
        out.append(
            SampleWindow(
                participant_id=window.participant_id,
                cutoff=window.cutoff,
                window_start=window.window_start,
                window_end=window.window_end,
                values=new_values,
                missing=window.missing,
                target=window.target,
                target_timestamp=window.target_timestamp,
                n_observed_days=window.n_observed_days,
                excluded=window.excluded,
                exclusion_reason=window.exclusion_reason,
                cohort=window.cohort,
            )
        )
    return out


def _evaluate_arm(windows, model_name: str) -> dict[str, Any]:
    x_train = [w.values for w in windows if w.split == "train"]
    x_test = [w.values for w in windows if w.split == "test"]
    y_train = [float(w.target) for w in windows if w.split == "train"]
    y_test = [float(w.target) for w in windows if w.split == "test"]
    participants = [w.participant_id for w in windows if w.split == "test"]

    context = FitContext(participants=participants)
    model = build_baseline(model_name)
    model.fit(x_train, y_train, context)
    predictions = model.predict(x_test, context)
    result = evaluate_predictions(y_test, predictions, participants)
    values = [v for window in x_test for row in window for v in row]
    return {
        "metrics": result.metrics,
        "n_test_windows": len(x_test),
        "min_cell": min(values) if values else None,
        "max_cell": max(values) if values else None,
        "cells_outside_unit_interval": sum(
            1 for v in values if v < -1e-9 or v > 1 + 1e-9
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--participants", type=int, default=40)
    parser.add_argument("--days", type=int, default=120)
    parser.add_argument("--missing-rate", type=float, default=0.05)
    parser.add_argument("--model", default="ridge_baseline")
    parser.add_argument("--out", default="results/preprocessing_diagnostic.json")
    args = parser.parse_args(argv)

    schema = default_behavioural_schema()
    observations = generate_synthetic_observations(
        SyntheticConfig(
            n_participants=args.participants,
            n_days=args.days,
            seed=20261022,
            missing_rate=args.missing_rate,
        )
    )
    windows = usable_windows(
        build_windows(
            observations, schema, window_days=14, horizon_days=14, min_history_days=7
        )
    )
    manifest = assign_participants(
        {o.participant_id for o in observations},
        {"train": 0.7, "validation": 0.1, "test": 0.2},
        salt="neura_twin_research/v1",
    )

    preprocessor = fit_preprocessor(observations, schema)
    corrected = apply_preprocessor(windows, preprocessor)
    defective = defective_apply_preprocessor(windows, preprocessor)

    def attach_split(items):
        for item in items:
            item.split = manifest.partition_of(item.participant_id)
        return items

    report = {
        "kind": "synthetic_diagnostic",
        "warning": (
            "The fixture's target is a closed-form function of the input "
            "window. These numbers show that the pipeline is internally "
            "consistent; they are NOT evidence of prospective predictive "
            "performance."
        ),
        "configuration": {
            "participants": args.participants,
            "days": args.days,
            "missing_rate": args.missing_rate,
            "model": args.model,
            "seed": 20261022,
            "split_fingerprint": manifest.fingerprint,
        },
        "arms": {
            "corrected": _evaluate_arm(attach_split(corrected), args.model),
            "defective_reference": _evaluate_arm(attach_split(defective), args.model),
        },
    }

    corrected_rmse = report["arms"]["corrected"]["metrics"]["rmse"]
    defective_rmse = report["arms"]["defective_reference"]["metrics"]["rmse"]
    report["effect"] = {
        "rmse_corrected": corrected_rmse,
        "rmse_defective_reference": defective_rmse,
        "rmse_ratio_defective_over_corrected": (
            defective_rmse / corrected_rmse if corrected_rmse else None
        ),
        "cells_outside_unit_interval_corrected": report["arms"]["corrected"][
            "cells_outside_unit_interval"
        ],
        "cells_outside_unit_interval_defective_reference": report["arms"][
            "defective_reference"
        ]["cells_outside_unit_interval"],
    }

    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    print("Preprocessing correction — synthetic diagnostic")
    print(f"  corrected            rmse={corrected_rmse:.6f}  "
          f"cells outside [0,1]={report['effect']['cells_outside_unit_interval_corrected']}")
    print(f"  defective reference  rmse={defective_rmse:.6f}  "
          f"cells outside [0,1]={report['effect']['cells_outside_unit_interval_defective_reference']}")
    print(f"  ratio (defective/corrected) = {report['effect']['rmse_ratio_defective_over_corrected']:.3f}")
    print(f"  report: {destination}")
    print("\n  NOTE: this is a fixture diagnostic, not a performance result.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""CPU smoke test: exercise the whole pipeline with synthetic fixtures.

    python scripts/run_cpu_smoke.py

What it does, in order:

1. generates a synthetic dataset with a known generating function;
2. builds windows with an explicit cutoff and horizon;
3. writes a stable participant split manifest and asserts disjointness;
4. fits the train-only preprocessor and asserts that adding test rows does
   not change it;
5. trains the baseline suite and a tiny TST for a couple of epochs;
6. evaluates with participant-clustered uncertainty;
7. runs the deterministic safety harness;
8. writes artefacts and prints a summary.

Everything it produces is labelled ``synthetic``. It validates code paths; it
is not a scientific result.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from neura_twin.data.preprocessing import fit_preprocessor  # noqa: E402
from neura_twin.data.schema import default_behavioural_schema  # noqa: E402
from neura_twin.data.splits import assign_participants, save_split_manifest  # noqa: E402
from neura_twin.data.synthetic import (  # noqa: E402
    SyntheticConfig,
    describe_oracle,
    generate_synthetic_observations,
)
from neura_twin.data.windows import (  # noqa: E402
    apply_preprocessor,
    build_windows,
    exclusion_summary,
    usable_windows,
)
from neura_twin.data.provenance import (
    DatasetKind,
    DatasetProvenance,
    FeatureProvenance,
)
from neura_twin.experiments.provenance_gate import ExecutionMode, ProvenanceGate
from neura_twin.experiments.registry import DataProvenance  # noqa: E402
from neura_twin.experiments.runner import ExperimentRunner, RunRegistry  # noqa: E402
from neura_twin.forecasting.baselines import (  # noqa: E402
    BaselineError,
    FitContext,
    build_baseline,
    build_context_from_windows,
)
from neura_twin.forecasting.evaluate import evaluate_predictions, prediction_table  # noqa: E402
from neura_twin.forecasting.uncertainty import (  # noqa: E402
    cluster_bootstrap_interval,
    metric_by_participant,
)
from neura_twin.generation.safety import (  # noqa: E402
    default_safety_cases,
    evaluate_safety_cases,
    malformed_input_cases,
)
from neura_twin.utils.integrity import write_json_atomic  # noqa: E402
from neura_twin.utils.logging import configure_logging, get_logger  # noqa: E402
from neura_twin.utils.reproducibility import seed_everything  # noqa: E402

LOGGER = get_logger("smoke")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/smoke")
    parser.add_argument("--participants", type=int, default=24)
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261022)
    args = parser.parse_args(argv)

    configure_logging("INFO")
    seed_everything(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict = {"provenance": DataProvenance.SYNTHETIC.value, "steps": {}}

    # 1 — data ------------------------------------------------------------
    schema = default_behavioural_schema()
    observations = generate_synthetic_observations(
        SyntheticConfig(n_participants=args.participants, n_days=args.days, seed=args.seed)
    )
    summary["steps"]["data"] = {
        "n_observations": len(observations),
        "n_participants": len({o.participant_id for o in observations}),
        "oracle": describe_oracle(),
    }
    LOGGER.info("generated %d synthetic observations", len(observations))

    # 2 — windows ----------------------------------------------------------
    windows = build_windows(
        observations, schema, window_days=14, horizon_days=14, min_history_days=7
    )
    usable = usable_windows(windows)
    summary["steps"]["windows"] = {
        "n_windows": len(windows),
        "n_usable": len(usable),
        "exclusions": exclusion_summary(windows),
    }
    LOGGER.info("built %d windows (%d usable)", len(windows), len(usable))

    # 3 — split ------------------------------------------------------------
    fractions = {"train": 0.70, "validation": 0.10, "test": 0.20}
    manifest = assign_participants(
        {o.participant_id for o in observations}, fractions, salt="smoke/v1"
    )
    save_split_manifest(out_dir / "split_manifest.json", manifest)
    summary["steps"]["split"] = {
        "counts": manifest.counts(),
        "fingerprint": manifest.fingerprint,
    }
    LOGGER.info("split: %s", manifest.counts())

    if not usable:
        raise SystemExit("smoke test produced no usable windows; adjust --participants/--days")

    # 4 — preprocessing ----------------------------------------------------
    train_records = [
        o for o in observations if manifest.partition_of(o.participant_id) == "train"
    ]
    test_records = [
        o for o in observations if manifest.partition_of(o.participant_id) == "test"
    ]
    preprocessor = fit_preprocessor(train_records, schema)
    # The leakage check: fitting on train+test must produce a DIFFERENT
    # state, and the train-only fit must be unaffected by the test rows.
    preprocessor_all = fit_preprocessor(train_records + test_records, schema)
    assert preprocessor.to_dict() != preprocessor_all.to_dict(), (
        "the train-only fit was contaminated by the test partition"
    )
    assert preprocessor.to_dict() == fit_preprocessor(
        train_records, schema
    ).to_dict(), "the train-only fit is not reproducible"
    # The scaled windows are what the models actually consume.
    scaled_windows = apply_preprocessor(usable, preprocessor)
    summary["steps"]["preprocessing"] = {
        "channels": len(preprocessor.channels),
        "fit_on": "train partition only",
        "leakage_check": "train-only fit differs from train+test fit (as required)",
    }

    # 5 — baselines --------------------------------------------------------
    def as_arrays(subset):
        x = [w.values for w in subset]
        y = [float(w.target) for w in subset]
        participants_list = [w.participant_id for w in subset]
        return x, y, participants_list

    train = [w for w in scaled_windows if manifest.partition_of(w.participant_id) == "train"]
    val = [w for w in scaled_windows if manifest.partition_of(w.participant_id) == "validation"]
    test = [w for w in scaled_windows if manifest.partition_of(w.participant_id) == "test"]

    x_train, y_train, p_train = as_arrays(train)
    x_val, y_val, p_val = as_arrays(val)
    x_test, y_test, p_test = as_arrays(test)

    # Per-row context built from each participant's OWN outcomes measured
    # strictly before the window's cutoff. Using the training partition here
    # would leave every test participant without an entry and silently
    # reduce the persistence and autoregressive baselines to the mean.
    outcome_history: dict[str, list[tuple[object, float]]] = {}
    for obs in observations:
        if obs.outcome_value is None:
            continue
        measured = obs.outcome_timestamp or obs.timestamp
        outcome_history.setdefault(obs.participant_id, []).append(
            (measured, float(obs.outcome_value))
        )
    for values in outcome_history.values():
        values.sort(key=lambda item: item[0])

    context_train = build_context_from_windows(train, outcome_history)
    context_val = build_context_from_windows(val, outcome_history)
    context_test = build_context_from_windows(test, outcome_history)

    baseline_results = {}
    for name in ("mean_baseline", "ridge_baseline", "persistence_baseline", "autoregressive_baseline"):
        try:
            baseline = build_baseline(name)
            baseline.fit(x_train, y_train, context_train)
            preds = baseline.predict(x_test, context_test)
            evaluated = evaluate_predictions(y_test, preds, p_test)
            baseline_results[name] = evaluated.metrics
            LOGGER.info("%s: %s", name, {k: round(v, 4) for k, v in evaluated.metrics.items()})
        except BaselineError as exc:
            baseline_results[name] = {"not_evaluated": str(exc)}
            LOGGER.warning("%s could not be evaluated: %s", name, exc)
    summary["steps"]["baselines"] = baseline_results

    # 6 — tiny neural model -------------------------------------------------
    try:
        import numpy as np
        import torch

        from neura_twin.forecasting.models import ModelConfig, build_model
        from neura_twin.forecasting.train import TrainConfig, train_model

        x_train_np = np.asarray(x_train, dtype="float32")
        y_train_np = np.asarray(y_train, dtype="float32")
        x_val_np = np.asarray(x_val, dtype="float32")
        y_val_np = np.asarray(y_val, dtype="float32")
        x_test_np = np.asarray(x_test, dtype="float32")

        registry_path = out_dir / "run_registry.json"
        if registry_path.exists():
            # The smoke output directory is scratch space by definition: a
            # previous run must not prevent a new one from starting. The
            # runner deliberately refuses to overwrite a completed run, so
            # the disposable registry is cleared explicitly here and the
            # removal is recorded.
            registry_path.unlink()
            LOGGER.info("cleared the previous smoke run registry")
        registry = RunRegistry(registry_path)
        runner = ExperimentRunner(out_dir / "runs", registry)

        def _train(record):
            model = build_model("tst", ModelConfig(dropout=0.1))
            result = train_model(
                model,
                x_train_np,
                y_train_np,
                # The VALIDATION partition drives early stopping and
                # checkpoint selection. The test partition is never seen
                # until the final evaluation.
                x_val_np,
                y_val_np,
                TrainConfig(
                    epochs=args.epochs,
                    batch_size=32,
                    learning_rate=1e-3,
                    loss="huber",
                    num_workers=0,
                    patience=2,
                    selection_metric="mae",
                ),
                run_id=record.run_id,
                output_dir=out_dir / "checkpoints",
                device="cpu",
            )
            # Reload the VALIDATION-selected checkpoint so the reported
            # predictions come from the checkpoint that is recorded.
            predictions = []
            best = out_dir / "checkpoints" / "best.pt"
            if best.exists():
                from neura_twin.forecasting.models import load_tst_checkpoint

                model = load_tst_checkpoint(best, device="cpu")
            else:
                raise FileNotFoundError(
                    f"no validation-selected checkpoint at {best}; the run "
                    "produced no artefact to evaluate"
                )
            model.eval()
            with torch.no_grad():
                for start in range(0, len(x_test_np), 64):
                    batch = torch.as_tensor(x_test_np[start : start + 64], dtype=torch.float32)
                    predictions.extend(model(batch).tolist())
            evaluated = evaluate_predictions(
                y_test,
                predictions,
                p_test,
                outcome_events=[
                    (w.participant_id, w.target_timestamp) for w in test
                ],
            )
            write_json_atomic(
                out_dir / "predictions.json",
                {"predictions": prediction_table(y_test, predictions, p_test)},
            )
            return {
                "metrics": {
                    **evaluated.metrics,
                    "n_participants": float(evaluated.n_participants),
                    "n_samples": float(evaluated.n_samples),
                    "n_outcome_events": float(evaluated.n_outcome_events),
                    "window_reuse_factor": float(evaluated.window_reuse_factor),
                },
                "artifacts": {
                    "predictions": str(out_dir / "predictions.json"),
                    "checkpoint": str(out_dir / "checkpoints" / "best.pt"),
                },
                "warnings": result.warnings,
            }

        # The smoke run is a synthetic diagnostic: the gate is satisfied by
        # an explicitly synthetic manifest, and the result is labelled as
        # synthetic by construction.
        synthetic_manifest = DatasetProvenance(
            dataset_id="synthetic-oracle",
            dataset_version="1.0.0",
            kind=DatasetKind.SYNTHETIC,
            fingerprint="synthetic-fixture",
            schema_version=schema.version,
            features={
                name: FeatureProvenance(
                    name=name,
                    source_file="src/neura_twin/data/synthetic.py",
                    source_column=name,
                    units="self_report_1_10",
                    documented=True,
                    verified=True,
                    notes="generated by the oracle fixture, not a real dataset",
                )
                for name in schema.feature_names
            },
            outcome_name="synthetic_oracle_score",
            outcome_instrument="synthetic oracle",
            licence="not applicable (synthetic)",
        )
        gate = ProvenanceGate(
            ExecutionMode.SYNTHETIC_DIAGNOSTIC,
            schema=schema,
            manifest=synthetic_manifest,
        )
        record = runner.run(
            experiment="smoke_tst",
            seed=args.seed,
            fn=_train,
            provenance=DataProvenance.SYNTHETIC.value,
            gate=gate,
        )
        summary["steps"]["tst"] = {
            "status": record.status.value,
            "metrics": record.metrics,
            "n_train_windows": len(x_train),
            "n_val_windows": len(x_val),
            "n_test_windows": len(x_test),
        }
    except Exception as exc:  # noqa: BLE001 - reported in the summary
        summary["steps"]["tst"] = {"error": f"{type(exc).__name__}: {exc}"}
        LOGGER.warning("neural smoke step failed: %s", exc)

    # 7 — clustered uncertainty ---------------------------------------------
    if baseline_results:
        ridge = build_baseline("ridge_baseline")
        ridge.fit(x_train, y_train, context_train)
        ridge_preds = ridge.predict(x_test, context_test)
        errors = metric_by_participant(y_test, ridge_preds, p_test, lambda t, p: abs(t - p))
        interval = cluster_bootstrap_interval(
            errors,
            lambda v: sum(v) / len(v),
            n_bootstrap=2000,
            seed=args.seed,
            participant_weighted=True,  # estimand E1 (per the statistical plan)
            min_clusters=20,  # below this the interval is not reported
        )
        summary["steps"]["uncertainty"] = interval.to_dict()
        if interval.status == "evaluated":
            LOGGER.info(
                "participant-clustered MAE (E1): %.4f [%.4f, %.4f] over %d participants",
                interval.point, interval.low, interval.high, interval.n_clusters,
            )
        else:
            LOGGER.info(
                "participant-clustered MAE (E1): NOT EVALUATED over %d participants (%s)",
                interval.n_clusters, interval.reason,
            )

    # 8 — safety harness ---------------------------------------------------
    cases = default_safety_cases() + malformed_input_cases()
    safety = evaluate_safety_cases(cases)
    summary["steps"]["safety"] = safety.to_dict()
    LOGGER.info(
        "safety harness: %d/%d correct, %d false escalations, %d missed escalations",
        safety.n_correct, safety.n_cases, safety.n_false_escalations, safety.n_missed_escalations,
    )

    write_json_atomic(out_dir / "smoke_summary.json", summary)

    # The smoke test is a RELEASE GATE: it must fail loudly rather than
    # exit 0 over a broken run. A reviewer observed it exiting 0 while the
    # neural run had errored, two crisis escalations had been missed, and
    # the uncertainty interval was not evaluable.
    failures: list[str] = []
    tst_step = summary["steps"].get("tst", {})
    if isinstance(tst_step, dict) and tst_step.get("status") != "completed":
        failures.append(
            f"the neural run did not complete (status={tst_step.get('status')}, "
            f"error={tst_step.get('error')})"
        )
    safety_step = summary["steps"].get("safety", {})
    if safety_step.get("n_missed_escalations"):
        failures.append(
            f"{safety_step['n_missed_escalations']} crisis escalation(s) missed"
        )
    if safety_step.get("n_false_redirects"):
        failures.append(
            f"{safety_step['n_false_redirects']} benign message(s) wrongly redirected"
        )
    for name, metrics in (summary["steps"].get("baselines") or {}).items():
        if isinstance(metrics, dict) and metrics.get("not_evaluated"):
            failures.append(
                f"baseline {name} was not evaluated: {metrics['not_evaluated']}"
            )
    summary["gate_failures"] = failures
    summary["gate_ok"] = not failures
    write_json_atomic(out_dir / "smoke_summary.json", summary)

    print(json.dumps(summary, indent=2, default=str)[:4000])
    print(f"\nsmoke artefacts written to {out_dir}")
    if failures:
        print("\nSMOKE GATE FAILED:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("SMOKE GATE PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

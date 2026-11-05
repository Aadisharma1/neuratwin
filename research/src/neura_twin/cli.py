"""Command-line interface.

Subcommands:

``audit``      inventory a data directory and emit a provenance manifest;
``preflight``  run the CPU (and, with --gpu, the CUDA) environment checks;
``experiments`` list the declared experiment matrix and its blocking state;
``smoke``      run the CPU smoke test end to end;
``verify``     recompute metrics from saved predictions and check artefacts;
``split``      write a stable participant or conversation split manifest.

Every command is offline: none of them contacts a network service.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from neura_twin import __version__
from neura_twin.utils.integrity import write_json_atomic


def _cmd_audit(args: argparse.Namespace) -> int:
    from neura_twin.data.audit import audit_directory, write_audit_report

    report = audit_directory(args.path)
    destination = Path(args.out)
    write_audit_report(destination, report)
    print(f"audited {report['n_files']} file(s) under {report['root']}")
    print(f"report written to {destination}")
    return 0


def _cmd_preflight(args: argparse.Namespace) -> int:
    from neura_twin.utils.reproducibility import capture_environment

    report = capture_environment().to_dict()
    report["gpu_checks_requested"] = bool(args.gpu)
    if args.gpu:
        try:
            from neura_twin.utils.resources import plan_devices

            plan = plan_devices(args.gpus)
            report["device_plan"] = plan.to_dict()
        except Exception as exc:
            report["device_plan_error"] = f"{type(exc).__name__}: {exc}"
    destination = Path(args.out) if args.out else None
    if destination:
        write_json_atomic(destination, report)
    print(json.dumps(report, indent=2, default=str))
    return 0


def _cmd_experiments(args: argparse.Namespace) -> int:
    from neura_twin.experiments.registry import default_registry

    registry = default_registry()
    payload = registry.to_dict()
    if args.out:
        write_json_atomic(Path(args.out), payload)
    blocked = registry.blocked()
    print(f"{payload['n_experiments']} declared experiments")
    print(f"{len(blocked)} blocked pending data/weights:")
    for spec in blocked:
        print(f"  - {spec.name}: {spec.blocked_reason}")
    return 0


def _cmd_split(args: argparse.Namespace) -> int:
    from neura_twin.data.splits import (
        assign_conversations,
        assign_participants,
        save_split_manifest,
        split_report,
    )

    identifiers: list[str] = []
    for line in Path(args.ids).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            identifiers.append(line)
    fractions = {
        "train": args.train,
        "validation": args.validation,
        "test": args.test,
    }
    if args.kind == "participant":
        manifest = assign_participants(identifiers, fractions, salt=args.salt)
    else:
        manifest = assign_conversations(identifiers, fractions, salt=args.salt)
    save_split_manifest(args.out, manifest)
    print(json.dumps(split_report(manifest), indent=2))
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))
    from verify_results import verify_run  # noqa: PLC0415 - script import

    report = verify_run(Path(args.run_dir))
    print(json.dumps(report, indent=2, default=str))
    return 0 if report.get("ok") else 1


def _cmd_smoke(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))
    from run_cpu_smoke import main as smoke_main  # noqa: PLC0415 - script import

    # The smoke script has its own argparse; forward only its own arguments.
    return smoke_main(sys.argv[2:])


def _resolve_schema(name: str):
    """The feature schema a run reads its observations through.

    The schema is a provenance decision, not a default: the observations'
    channels must be the ones the dataset actually carries, and the manifest
    describes exactly those. ``studentlife`` selects the eight verified
    StudentLife channels and its daily stress EMA outcome.
    """
    if name == "studentlife":
        from neura_twin.data.studentlife import build_studentlife_schema

        return build_studentlife_schema()
    from neura_twin.data.schema import default_behavioural_schema

    return default_behavioural_schema()


def _cmd_run_forecasting(args: argparse.Namespace) -> int:
    from neura_twin.experiments.forecast_suite import (
        SuiteError,
        SuitePaths,
        run_forecasting_suite,
    )
    from neura_twin.utils.integrity import write_json_atomic

    root = Path(args.root).resolve()
    paths = SuitePaths.default(root)
    if args.observations:
        paths = SuitePaths(
            observations=Path(args.observations),
            results_dir=paths.results_dir,
            split_manifest=paths.split_manifest,
            checkpoints=paths.checkpoints,
        )
    schema = _resolve_schema(args.schema)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    from neura_twin.data.provenance import load_provenance_manifest
    from neura_twin.data.splits import load_split_manifest
    from neura_twin.experiments.provenance_gate import ExecutionMode

    manifest = None
    if args.manifest:
        manifest = load_provenance_manifest(args.manifest)
    split_manifest = None
    if args.split_manifest:
        split_manifest = load_split_manifest(args.split_manifest)

    try:
        summary = run_forecasting_suite(
            experiment=args.experiment,
            seeds=seeds,
            paths=paths,
            model_name=args.model,
            epochs=args.epochs,
            batch_size=args.batch_size,
            device=args.device,
            schema=schema,
            mode=ExecutionMode(args.mode),
            manifest=manifest,
            split_manifest=split_manifest,
            expected_dataset_fingerprint=args.expected_fingerprint,
        )
    except SuiteError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    destination = Path(args.out) if args.out else paths.results_dir / "forecast_summary.json"
    write_json_atomic(destination, summary)
    print(json.dumps(summary, indent=2, default=str))
    return 0


def _cmd_run_twin(args: argparse.Namespace) -> int:
    """The amendment-v2 Digital-Twin suite on real StudentLife data."""
    from neura_twin.experiments.twin_suite import run_twin_suite

    root = Path(args.root).resolve()
    observations = Path(args.observations)
    if not observations.exists():
        print(f"ERROR: no observations at {observations}", file=sys.stderr)
        return 2
    fingerprint = None
    fingerprint_file = root / "data" / "manifests" / "dataset_fingerprint.txt"
    if fingerprint_file.exists():
        fingerprint = fingerprint_file.read_text(encoding="utf-8").strip()
    horizons = [int(h) for h in args.horizons.split(",") if h.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    ablations = [a for a in args.ablations.split(",") if a.strip()]
    results = run_twin_suite(
        observations,
        Path(args.out),
        horizons=horizons,
        seeds=seeds,
        epochs=args.epochs,
        ablations=ablations,
        device=args.device,
        fingerprint=fingerprint,
    )
    for horizon_block in results["horizons"]:
        print(
            f"H={horizon_block['horizon_days']}d windows={horizon_block['windows']}"
        )
        for model in horizon_block["models"]:
            if model["model"] in ("mean", "persistence", "ridge", "twin_tst"):
                mae = model["mae"]["mean"]
                r2 = model["r2"]["mean"] if model["r2"] else float("nan")
                auroc_mean = model["auroc"]["mean"]
                print(
                    f"  {model['model']:<12} mae={mae:.4f} r2={r2:+.4f} "
                    f"auroc={auroc_mean:.4f}"
                )
    print(f"written: {args.out}")
    return 0


def _cmd_lock(args: argparse.Namespace) -> int:
    """Inspect or reclaim the project GPU-experiment lock."""
    from neura_twin.utils.resources import ProjectLock

    lock = ProjectLock(args.path)
    if args.reclaim:
        reclaimed = lock.reclaim_if_stale()
        print(
            f"lock at {args.path}: "
            + ("reclaimed (the owning process is gone)" if reclaimed
               else "NOT reclaimed (a live process still owns it)")
        )
        return 0 if reclaimed else 1
    owner = lock.read_owner()
    alive = lock.owner_is_alive()
    print(f"lock at {args.path}: owner={owner} alive={alive}")
    return 0


def _cmd_train_engine_ii(args: argparse.Namespace) -> int:
    """Fine-tune the conditional generator with QLoRA."""
    from neura_twin.generation.dataset import (
        build_conditioned_examples,
        extract_pairs,
        load_conversations,
    )
    from neura_twin.generation.train import (
        EngineIITrainConfig,
        build_training_records,
        train_engine_ii,
    )
    from neura_twin.utils.integrity import write_json_atomic

    conversations = load_conversations(args.esconv)
    pairs = extract_pairs(conversations)
    manifest = _conversation_split(pairs)
    from neura_twin.generation.dataset import build_conditioning_payloads

    payloads = build_conditioning_payloads(conversations)
    examples = build_conditioned_examples(
        pairs, manifest, variant=args.variant, conditionings=payloads
    )
    risk_bands = {
        cid: payload.risk_band for cid, payload in payloads.items()
    }
    records = build_training_records(
        examples, variant=args.variant, risk_bands=risk_bands
    )

    config = EngineIITrainConfig(
        base_model_path=args.model,
        output_dir=args.out,
        epochs=args.epochs,
        per_device_batch_size=args.batch_size,
        gradient_accumulation=args.grad_accum,
        max_len=args.max_len,
        learning_rate=args.lr,
        precision=args.precision,
        load_in_4bit=not args.no_4bit,
        device=args.device,
        seed=args.seed,
    )
    result = train_engine_ii(config, records, run_id="engine2")
    write_json_atomic(Path(args.out) / "engine2_result.json", result.to_dict())
    print(f"adapter written to: {result.adapter_path}")
    print(
        f"best epoch: {result.best_epoch} | best {config.selection_metric}: "
        f"{result.best_metric}"
    )
    return 0


def _conversation_split(pairs):
    """Assign conversations to partitions with the same hash rule as the
    forecasting split, so the two suites agree on what a participant is."""
    from neura_twin.data.splits import assign_conversations

    return assign_conversations(
        [p.conversation_id for p in pairs],
        {"train": 0.7, "validation": 0.1, "test": 0.2},
        salt="neura_twin_research/v1",
    )


def _cmd_report(args: argparse.Namespace) -> int:
    from neura_twin.experiments.reporting import (
        build_report,
        render_markdown_report,
        write_report,
    )
    from neura_twin.experiments.runner import RunRegistry

    registry = RunRegistry(args.registry)
    experiments = (
        [e.strip() for e in args.experiments.split(",") if e.strip()]
        if args.experiments
        else sorted({r.experiment for r in registry.records})
    )
    report = build_report(registry, experiments)
    markdown = render_markdown_report(report)
    destination = Path(args.out) if args.out else Path("results/experiment_report.json")
    write_report(destination, report, markdown=markdown)
    print(markdown)
    print(f"report written to {destination}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="neura-twin",
        description="Neura Twin Research — offline research tooling.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    audit = sub.add_parser("audit", help="inventory a data directory")
    audit.add_argument("path", help="directory or file to audit")
    audit.add_argument("--out", default="results/data_audit.json")
    audit.set_defaults(func=_cmd_audit)

    preflight = sub.add_parser("preflight", help="environment checks")
    preflight.add_argument("--gpu", action="store_true", help="also plan GPU devices")
    preflight.add_argument("--gpus", type=int, default=1)
    preflight.add_argument("--out", default=None)
    preflight.set_defaults(func=_cmd_preflight)

    experiments = sub.add_parser("experiments", help="list the experiment matrix")
    experiments.add_argument("--out", default=None)
    experiments.set_defaults(func=_cmd_experiments)

    split = sub.add_parser("split", help="write a stable split manifest")
    split.add_argument("ids", help="file with one identifier per line")
    split.add_argument("--kind", choices=["participant", "conversation"], default="participant")
    split.add_argument("--train", type=float, default=0.70)
    split.add_argument("--validation", type=float, default=0.10)
    split.add_argument("--test", type=float, default=0.20)
    split.add_argument("--salt", default="neura_twin_research/v1")
    split.add_argument("--out", default="data/manifests/split.json")
    split.set_defaults(func=_cmd_split)

    verify = sub.add_parser("verify", help="verify a run's artefacts")
    verify.add_argument("run_dir")
    verify.set_defaults(func=_cmd_verify)

    smoke = sub.add_parser("smoke", help="run the CPU smoke test")
    smoke.set_defaults(func=_cmd_smoke)

    forecast = sub.add_parser(
        "run-forecasting", help="run the forecasting suite for one experiment"
    )
    forecast.add_argument("--experiment", default="forecast_tst")
    forecast.add_argument("--model", default="tst")
    forecast.add_argument(
        "--schema",
        default="default",
        choices=["default", "studentlife"],
        help="which verified feature schema the observations carry",
    )
    forecast.add_argument("--seeds", default="0,1,2,3,4")
    forecast.add_argument("--epochs", type=int, default=30)
    forecast.add_argument("--batch-size", type=int, default=256)
    forecast.add_argument("--device", default="auto")
    forecast.add_argument("--root", default=".", help="project root")
    forecast.add_argument("--out", default=None)
    # The provenance gate's inputs. A primary run without a manifest is
    # refused by the gate, not by argument parsing.
    forecast.add_argument(
        "--mode",
        default="primary_real_data",
        choices=[
            "unit_test",
            "synthetic_diagnostic",
            "exploratory",
            "primary_real_data",
            "final_evaluation",
        ],
    )
    forecast.add_argument("--manifest", default=None, help="provenance manifest")
    forecast.add_argument("--split-manifest", default=None)
    forecast.add_argument("--expected-fingerprint", default=None)
    forecast.add_argument(
        "--observations",
        default="data/processed/observations.jsonl",
        help="the observation file the suite reads",
    )
    forecast.set_defaults(func=_cmd_run_forecasting)

    lock = sub.add_parser("lock", help="inspect or reclaim the GPU run lock")
    lock.add_argument("--path", default="results/.gpu_experiment.lock")
    lock.add_argument("--reclaim", action="store_true")
    lock.set_defaults(func=_cmd_lock)

    twin = sub.add_parser(
        "run-twin",
        help="amendment-v2 Digital-Twin suite (personalised, EWMA target)",
    )
    twin.add_argument(
        "--observations", default="data/processed/observations.jsonl"
    )
    twin.add_argument("--out", default="results/twin_suite/twin_results.json")
    twin.add_argument("--horizons", default="1,3")
    twin.add_argument("--seeds", default="0,1,2,3,4")
    twin.add_argument("--epochs", type=int, default=30)
    twin.add_argument(
        "--ablations",
        default="",
        help="comma-separated channel groups to drop: sleep, "
        "screen_phone_usage, social_activity, target_lags",
    )
    twin.add_argument("--device", default="auto")
    twin.add_argument("--root", default=".")
    twin.set_defaults(func=_cmd_run_twin)

    engine2 = sub.add_parser(
        "train-engine-ii", help="QLoRA fine-tune the conditional generator"
    )
    engine2.add_argument("--esconv", default="data/esconv", help="ESConv dataset dir")
    engine2.add_argument("--model", default="models/llama3-8b-base")
    engine2.add_argument("--adapter", default="artifacts/adapters/aura")
    engine2.add_argument("--out", default="results/engine2")
    engine2.add_argument("--variant", default="state_and_risk")
    engine2.add_argument("--epochs", type=int, default=3)
    engine2.add_argument("--batch-size", type=int, default=2)
    engine2.add_argument("--grad-accum", type=int, default=8)
    engine2.add_argument("--max-len", type=int, default=1024)
    engine2.add_argument("--lr", type=float, default=2e-4)
    engine2.add_argument("--lora-r", type=int, default=16)
    engine2.add_argument("--lora-alpha", type=int, default=32)
    engine2.add_argument(
        "--precision", default="fp16", choices=["fp16", "bf16", "fp32"]
    )
    engine2.add_argument("--no-4bit", action="store_true")
    engine2.add_argument("--device", default="auto")
    engine2.add_argument("--seed", type=int, default=20261022)
    engine2.set_defaults(func=_cmd_train_engine_ii)

    report = sub.add_parser("report", help="build a report from a run registry")
    report.add_argument("--registry", default="results/run_registry.json")
    report.add_argument("--experiments", default=None)
    report.add_argument("--out", default=None)
    report.set_defaults(func=_cmd_report)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

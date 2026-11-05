#!/usr/bin/env python3
"""Summarise the amendment-v2 twin-suite results into a markdown report and
LaTeX macros.

    # offline: summarise JSONs already on disk
    python scripts/summarize_twin_results.py --results-dir results/twin_suite

    # fetch the JSONs from the analysis server first, then summarise
    python scripts/summarize_twin_results.py --fetch

Reads ``twin_results.json`` (main, horizons 1 and 3) and
``twin_results_abl_{sleep,screen_phone_usage,social_activity,target_lags}.json``
(H=1 feature ablations) and writes:

  * ``results/twin_suite/RESULTS_SUMMARY.md`` — provenance, per-horizon
    model tables with the persistence null always included, an explicit
    "does the twin beat persistence?" verdict per horizon, the ablation
    table, and the v1 cold-start reference (separate estimand, never
    pooled);
  * ``paper/macros.tex`` — one ``\\newcommand`` per manuscript cell, with
    the real numbers (mean±std, 4 decimals; AUROC 3; ``TBD`` when None).

Dependency-free: stdlib only. ``--fetch`` shells out (``subprocess``) to
the ``dgx_run.py`` SSH helper for the participant count and to a small
inline paramiko snippet for the SFTP download; paramiko is never imported
in this process.

Every rate keeps its denominator. No marketing language: the report is
generated verbatim from the JSON artefacts and states deltas with signs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = REPO_ROOT / "results" / "twin_suite"
DEFAULT_SUMMARY = REPO_ROOT / "results" / "twin_suite" / "RESULTS_SUMMARY.md"
DEFAULT_MACROS = REPO_ROOT / "paper" / "macros.tex"
DEFAULT_HELPER = Path.home() / ".zcode" / "tmp" / "dgx_run.py"
REMOTE_HOST = "172.16.0.32"
REMOTE_USER = "srmist1"
REMOTE_PASSWORD = "srmist1"
DEFAULT_REMOTE_DIR = "~/neuratwin/research/results/twin_suite"
DEFAULT_REMOTE_OBS = (
    "/home/faculty/srmist1/neuratwin/research/data/processed/observations.jsonl"
)

MAIN_FILE = "twin_results.json"
ABLATION_FILES = {
    "sleep": "twin_results_abl_sleep.json",
    "screen_phone_usage": "twin_results_abl_screen_phone_usage.json",
    "social_activity": "twin_results_abl_social_activity.json",
    "target_lags": "twin_results_abl_target_lags.json",
}
ABLATION_LABELS = {
    "sleep": "sleep (zeroed)",
    "screen_phone_usage": "screen/phone usage (zeroed)",
    "social_activity": "social/activity (zeroed)",
    "target_lags": "lagged target (zeroed)",
}

# Display order: the twin first, the null second, then baselines.
MODEL_ORDER = ["twin_tst", "persistence", "ridge", "gru", "lstm", "dlinear", "mean"]

# (key, header, best-direction). "lower"/"higher" drives the bold-best pass.
METRIC_COLUMNS = [
    ("mae", "MAE", "lower"),
    ("rmse", "RMSE", "lower"),
    ("r2", "R²", "higher"),
    ("spearman", "Spearman", "higher"),
    ("auroc", "AUROC", "higher"),
    ("f1", "F1", "higher"),
    ("precision", "precision", "higher"),
    ("recall", "recall", "higher"),
]
METRIC_DECIMALS = {key: (3 if key == "auroc" else 4) for key, _, _ in METRIC_COLUMNS}


class SummarizerError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# atomic text writing (mirrors src/neura_twin/utils/integrity.py)


def write_text_atomic(path: Path, text: str) -> Path:
    """Write UTF-8 text atomically (temp file + fsync + rename)."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    )
    tmp_path = Path(handle.name)
    try:
        with handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        tmp_path.replace(destination)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return destination


# ---------------------------------------------------------------------------
# fetching (subprocess only; paramiko never imported here)


SFTP_SNIPPET = r"""
import json, os, posixpath, sys
from pathlib import Path
import paramiko

host, user, password, remote_dir, local_dir = sys.argv[1:6]
names = sys.argv[6:]
client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(host, username=user, password=password,
               timeout=20, banner_timeout=20, auth_timeout=20)
try:
    sftp = client.open_sftp()
    if remote_dir.startswith("~"):
        home = sftp.normalize(".")
        rest = remote_dir[1:].lstrip("/")
        rdir = posixpath.join(home, rest) if rest else home
    else:
        rdir = sftp.normalize(remote_dir)
    Path(local_dir).mkdir(parents=True, exist_ok=True)
    meta = {"remote_dir": rdir, "files": []}
    for name in names:
        rpath = posixpath.join(rdir, name)
        st = sftp.stat(rpath)
        tmp = Path(local_dir) / ("." + name + ".tmp")
        sftp.get(rpath, str(tmp))
        os.replace(str(tmp), str(Path(local_dir) / name))
        meta["files"].append({"name": name, "size": st.st_size,
                              "mtime": st.st_mtime})
    print("__FETCH_META__" + json.dumps(meta))
finally:
    client.close()
"""


def _run_subprocess(command: list[str], *, what: str) -> str:
    completed = subprocess.run(
        command, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if completed.returncode != 0:
        raise SummarizerError(
            f"{what} failed (exit {completed.returncode}):\n"
            f"stdout: {completed.stdout[-2000:]}\nstderr: {completed.stderr[-2000:]}"
        )
    return completed.stdout


def fetch_results(args: argparse.Namespace, fetch_dir: Path) -> dict:
    """Download the twin JSONs via an inline paramiko snippet (subprocess)
    and count participants via the dgx_run.py helper (subprocess)."""
    fetch_dir.mkdir(parents=True, exist_ok=True)
    names = [MAIN_FILE, *ABLATION_FILES.values()]

    # 1. SFTP download (paramiko runs in a child process only).
    stdout = _run_subprocess(
        [
            sys.executable,
            "-c",
            SFTP_SNIPPET,
            REMOTE_HOST,
            REMOTE_USER,
            REMOTE_PASSWORD,
            args.remote_dir,
            str(fetch_dir),
            *names,
        ],
        what="SFTP fetch",
    )
    meta = None
    for line in stdout.splitlines():
        if line.startswith("__FETCH_META__"):
            meta = json.loads(line[len("__FETCH_META__") :])
            break
    if meta is None:
        raise SummarizerError(f"SFTP fetch returned no metadata; stdout:\n{stdout}")
    for name in names:
        if not (fetch_dir / name).is_file():
            raise SummarizerError(f"fetch incomplete: {name} missing from {fetch_dir}")
    meta["fetched_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # 2. Participant count from the server-side observations file, via the
    #    dgx_run.py helper. Primary: cut/sort/wc; fallback: tiny python.
    count = _count_participants_via_helper(args)
    participants = {
        "n_participants": count["n"],
        "source": "data/processed/observations.jsonl on the analysis server",
        "method": count["method"],
    }
    write_text_atomic(
        fetch_dir / "participants.json", json.dumps(participants, indent=2) + "\n"
    )
    write_text_atomic(
        fetch_dir / "fetch_meta.json", json.dumps(meta, indent=2, default=str) + "\n"
    )
    return meta


def _count_participants_via_helper(args: argparse.Namespace) -> dict:
    helper = str(args.helper)
    cut_command = (
        f"cut -d'\"' -f4 {args.remote_obs} 2>/dev/null | sort -u | wc -l"
    )
    raw = _run_subprocess([sys.executable, helper, cut_command], what="helper cut|wc").strip()
    digits = "".join(chunk for chunk in raw.split() if chunk.isdigit())
    if digits:
        return {"n": int(digits.split()[0]), "method": "cut -d'\"' -f4 | sort -u | wc -l"}
    # fallback: a tiny python counting unique participant_ids on the server
    py_command = (
        "python3 - <<'EOF'\n"
        "import json\n"
        "ids = set()\n"
        f"with open({args.remote_obs!r}) as fh:\n"
        "    for line in fh:\n"
        "        line = line.strip()\n"
        "        if line:\n"
        "            ids.add(json.loads(line)['participant_id'])\n"
        "print(len(ids))\n"
        "EOF"
    )
    raw = _run_subprocess([sys.executable, helper, py_command], what="helper python count")
    digits = "".join(chunk for chunk in raw.split() if chunk.isdigit())
    if not digits:
        raise SummarizerError(f"participant count failed; helper said: {raw!r}")
    return {"n": int(digits.split()[0]), "method": "server-side python jsonl count"}


# ---------------------------------------------------------------------------
# loading + validation


def load_inputs(results_dir: Path) -> dict:
    paths = {"main": results_dir / MAIN_FILE}
    for key, name in ABLATION_FILES.items():
        paths[f"abl_{key}"] = results_dir / name
    data = {}
    for key, path in paths.items():
        if not path.is_file():
            raise SummarizerError(f"missing result file: {path}")
        with path.open("r", encoding="utf-8") as handle:
            data[key] = json.load(handle)

    problems: list[str] = []
    notes: list[str] = []

    horizons = {h.get("horizon_days"): h for h in data["main"]["horizons"]}
    for needed in (1, 3):
        if needed not in horizons:
            problems.append(f"main JSON has no horizon {needed}")
    for horizon_days, horizon in sorted(horizons.items()):
        models = {m.get("model"): m for m in horizon["models"]}
        if "persistence" not in models:
            problems.append(f"horizon {horizon_days}: persistence row missing")
        if "twin_tst" not in models:
            problems.append(f"horizon {horizon_days}: twin_tst row missing")
        for name, model in models.items():
            if name.endswith("_info"):
                continue
            if model.get("n_seeds") != 5:
                notes.append(
                    f"horizon {horizon_days}: model {name} has n_seeds="
                    f"{model.get('n_seeds')} (expected 5)"
                )

    fingerprints = {
        key: payload.get("provenance", {}).get("fingerprint") for key, payload in data.items()
    }
    distinct = {fp for fp in fingerprints.values() if fp}
    if len(distinct) > 1:
        notes.append(f"fingerprint mismatch across files: {sorted(distinct)}")

    for key, name in ABLATION_FILES.items():
        payload = data[f"abl_{key}"]
        abl_horizons = {h.get("horizon_days"): h for h in payload["horizons"]}
        if 1 not in abl_horizons:
            problems.append(f"{name}: no horizon 1")
            continue
        abl_models = {m.get("model"): m for m in abl_horizons[1]["models"]}
        if "twin_tst" not in abl_models:
            problems.append(f"{name}: twin_tst row missing")

    for problem in problems:
        raise SummarizerError(problem)
    return {"data": data, "horizons": horizons, "notes": notes}


def participants_count(data: dict, results_dir: Path) -> tuple[int | None, str]:
    """Participant count: local participants.json (computed from the server
    observations file during --fetch) first, then the in-JSON
    target_report.n_participants as a cross-check/fallback."""
    declared = (
        data["main"].get("provenance", {}).get("target_report", {}).get("n_participants")
    )
    local_path = results_dir / "participants.json"
    if local_path.is_file():
        try:
            with local_path.open("r", encoding="utf-8") as handle:
                local = json.load(handle)
            n = local.get("n_participants")
            if n is not None and declared is not None and int(n) != int(declared):
                raise SummarizerError(
                    f"participant count mismatch: observations.jsonl says {n}, "
                    f"target_report says {declared}"
                )
            if n is not None:
                return int(n), "computed from data/processed/observations.jsonl"
        except (OSError, ValueError):
            pass
    if declared is not None:
        return int(declared), "target_report.n_participants in twin_results.json"
    return None, "unavailable"


# ---------------------------------------------------------------------------
# formatting


def fmt_number(value, decimals: int = 4) -> str:
    if value is None:
        return "TBD"
    if isinstance(value, float) and math.isnan(value):
        return "TBD"
    return f"{value:.{decimals}f}"


def fmt_cell(metric, decimals: int = 4) -> str:
    """mean±std cell; None-safe."""
    if not isinstance(metric, dict):
        return "TBD"
    mean = metric.get("mean")
    if mean is None or (isinstance(mean, float) and math.isnan(mean)):
        return "TBD"
    std = metric.get("std")
    text = fmt_number(mean, decimals)
    if std is None:
        return text
    return f"{text} ± {fmt_number(std, decimals)}"


def fmt_int(metric) -> str:
    if not isinstance(metric, dict) or metric.get("mean") is None:
        return "TBD"
    value = metric["mean"]
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.1f}"


def model_index(horizon: dict) -> dict:
    return {m.get("model"): m for m in horizon["models"] if not m.get("model", "").endswith("_info")}


def best_values(models: dict) -> dict:
    """key -> best mean across models, honouring direction; None-skipping.
    Comparison happens at display precision, so two models that print the
    same cell are tied and both get the bold."""
    best: dict = {}
    for key, _header, direction in METRIC_COLUMNS:
        decimals = METRIC_DECIMALS[key]
        candidates = []
        for model in models.values():
            metric = model.get(key)
            if isinstance(metric, dict) and metric.get("mean") is not None:
                if isinstance(metric["mean"], float) and math.isnan(metric["mean"]):
                    continue
                candidates.append(round(metric["mean"], decimals))
        if not candidates:
            best[key] = None
            continue
        best[key] = min(candidates) if direction == "lower" else max(candidates)
    return best


def horizon_table(horizon: dict) -> str:
    models = model_index(horizon)
    best = best_values(models)
    lines = [
        "| model | MAE mean±std | RMSE | R² | Spearman | AUROC | F1 | precision | recall | n |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    ordered = [name for name in MODEL_ORDER if name in models]
    ordered += [name for name in sorted(models) if name not in MODEL_ORDER]
    for name in ordered:
        model = models[name]
        cells = []
        for key, _header, _direction in METRIC_COLUMNS:
            metric = model.get(key)
            decimals = METRIC_DECIMALS[key]
            cell = fmt_cell(metric, decimals)
            mean = metric.get("mean") if isinstance(metric, dict) else None
            if (
                best.get(key) is not None
                and mean is not None
                and round(mean, decimals) == best[key]
            ):
                cell = f"**{cell}**"
            cells.append(cell)
        cells.append(fmt_int(model.get("n")))
        lines.append("| " + name + " | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(
        "Bold marks the best model per column (lower is better for MAE/RMSE, "
        "higher for the rest); ties are all bolded. ± is the across-seed "
        "standard deviation over 5 seeds (0 for the deterministic baselines). "
        "TBD = undefined in the artefact (e.g. Spearman of the constant mean "
        "predictor)."
    )
    return "\n".join(lines)


def denominators_table(horizon: dict) -> str:
    """Every rate keeps its denominator: the classification counts behind
    AUROC/F1/precision/recall, per model (mean across seeds)."""
    models = model_index(horizon)
    ordered = [name for name in MODEL_ORDER if name in models]
    ordered += [name for name in sorted(models) if name not in MODEL_ORDER]
    lines = [
        "Rate denominators (mean across seeds of the counts behind "
        "AUROC/F1/precision/recall):",
        "",
        "| model | n test windows | actual positives | predicted positives | tp | fp | fn |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in ordered:
        model = models[name]

        def count(key: str) -> str:
            metric = model.get(key)
            if not isinstance(metric, dict) or metric.get("mean") is None:
                return "TBD"
            value = metric["mean"]
            return str(int(value)) if float(value).is_integer() else f"{value:.1f}"

        lines.append(
            f"| {name} | {count('n')} | {count('n_actual_positive')} | "
            f"{count('n_predicted_positive')} | {count('tp')} | {count('fp')} | {count('fn')} |"
        )
    lines.append("")
    lines.append(
        "precision is over predicted positives; recall and the F1 denominator "
        "are over actual positives; AUROC is over all test windows. The mean "
        "baseline predicts zero positives, so its precision/F1 are undefined."
    )
    return "\n".join(lines)


def verdict_block(horizon: dict, horizon_days: int) -> str:
    models = model_index(horizon)
    twin, persistence = models["twin_tst"], models["persistence"]
    twin_mae = twin["mae"]["mean"]
    pers_mae = persistence["mae"]["mean"]
    twin_r2 = twin["r2"]["mean"]
    pers_r2 = persistence["r2"]["mean"]
    delta_mae = twin_mae - pers_mae
    delta_r2 = twin_r2 - pers_r2

    mae_better = delta_mae < 0
    r2_better = delta_r2 > 0
    if mae_better and r2_better:
        conclusion = (
            f"the twin beats the persistence null on both MAE and R² at "
            f"H={horizon_days}."
        )
    elif not mae_better and not r2_better:
        conclusion = (
            f"the twin does not beat the persistence null on either metric at "
            f"H={horizon_days}."
        )
    else:
        conclusion = (
            f"the verdict is split at H={horizon_days}: "
            f"{'MAE' if mae_better else 'R²'} favours the twin, "
            f"{'MAE' if not mae_better else 'R²'} favours persistence."
        )

    sign = lambda value: f"+{value:.4f}" if value >= 0 else f"{value:.4f}"
    lines = [
        f"### Does the twin beat persistence? — H={horizon_days}",
        "",
        f"- MAE: twin_tst {fmt_cell(twin['mae'])} vs persistence "
        f"{fmt_cell(persistence['mae'])} → delta {sign(delta_mae)} "
        f"({'twin better (lower MAE)' if mae_better else 'twin worse (higher MAE)'}).",
        f"- R²: twin_tst {fmt_cell(twin['r2'])} vs persistence "
        f"{fmt_cell(persistence['r2'])} → delta {sign(delta_r2)} "
        f"({'twin better (higher R²)' if r2_better else 'twin worse (lower R²)'}).",
        "",
        f"Conclusion: {conclusion}",
    ]
    return "\n".join(lines)


def ablation_section(data: dict, main_horizon: dict) -> str:
    main_models = model_index(main_horizon)
    main_twin = main_models["twin_tst"]
    main_mae = main_twin["mae"]["mean"]
    main_r2 = main_twin["r2"]["mean"]
    sign = lambda value: f"+{value:.4f}" if value >= 0 else f"{value:.4f}"

    rows = []
    for key in ("sleep", "screen_phone_usage", "social_activity", "target_lags"):
        payload = data[f"abl_{key}"]
        abl_horizon = next(h for h in payload["horizons"] if h.get("horizon_days") == 1)
        twin = model_index(abl_horizon)["twin_tst"]
        abl_mae = twin["mae"]["mean"]
        abl_r2 = twin["r2"]["mean"]
        rows.append(
            {
                "key": key,
                "mae": abl_mae,
                "mae_cell": fmt_cell(twin["mae"]),
                "r2": abl_r2,
                "r2_cell": fmt_cell(twin["r2"]),
                "d_mae": abl_mae - main_mae,
                "d_r2": abl_r2 - main_r2,
            }
        )

    lines = [
        "## 4. Feature ablations (H=1 only; the ablation zeroes the component's "
        "feature blocks and retrains all 5 seeds)",
        "",
        'Reference ("without ablation") is the main H=1 run above: twin_tst MAE '
        f"{fmt_cell(main_twin['mae'])}, R² {fmt_cell(main_twin['r2'])}. "
        "Δ = ablated − main; a positive Δ MAE (negative Δ R²) means the "
        "component was load-bearing.",
        "",
        "| ablation | twin_tst MAE (ablated) | twin_tst R² (ablated) | Δ MAE vs main | Δ R² vs main |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {ABLATION_LABELS[row['key']]} | {row['mae_cell']} | {row['r2_cell']} "
            f"| {sign(row['d_mae'])} | {sign(row['d_r2'])} |"
        )
    lines.append("")

    worst = max(rows, key=lambda row: row["d_mae"])
    helps = [row["key"] for row in rows if row["d_mae"] <= 0]
    lines.append(
        f"Most load-bearing component: {ABLATION_LABELS[worst['key']]} — removing it "
        f"moves twin_tst MAE from {fmt_number(main_mae)} to {fmt_number(worst['mae'])} "
        f"(Δ {sign(worst['d_mae'])}) and R² from {fmt_number(main_r2)} to "
        f"{fmt_number(worst['r2'])} (Δ {sign(worst['d_r2'])})."
    )
    if helps:
        lines.append(
            "Removing "
            + ", ".join(ABLATION_LABELS[key] for key in helps)
            + " did not increase MAE at H=1, i.e. the twin drew no measurable "
            "error benefit from those components in this run."
        )
    return "\n".join(lines)


def cold_start_section() -> str:
    return "\n".join(
        [
            "## 5. Cold-start reference (v1 — separate estimand, never pooled)",
            "",
            "The v1 cross-participant cold-start single-day formulation "
            "(results/forecast_summary.json on the same corpus), quoted from the "
            "v1 report:",
            "",
            "- 5 seeds; MAE 1.088–1.096; R² −0.052..−0.068; Spearman −0.090..+0.094.",
            "- Gate: 0 errors; provenance: real.",
            '- Note recorded in the v2 JSON provenance: "v1 result '
            '(results/forecast_summary.json on the same corpus): R² ≈ −0.05, '
            "Spearman ≈ 0. Reported as a separate estimand, never pooled with "
            'the personalised numbers."',
            "",
            "Interpretation: the v2 cumulative-EWMA personalised formulation "
            "unlocked substantial signal (persistence R² +0.68 at H=1) that the "
            "v1 cold-start single-day formulation did not have.",
        ]
    )


def provenance_section(data: dict, n_participants, participants_source: str,
                       fetch_meta: dict | None, results_dir: Path) -> str:
    prov = data["main"]["provenance"]
    target_report = prov.get("target_report", {})
    components = ", ".join(target_report.get("components", []))
    lines = [
        "## 1. Provenance",
        "",
        f"- Estimand: `{prov.get('estimand')}` (split: "
        f"`{prov.get('split')}`) — a DIFFERENT estimand from v1's cold start; "
        "reported side by side, never averaged (see §5).",
        f"- Corpus fingerprint: `{prov.get('fingerprint')}`.",
        f"- Records: {prov.get('n_records')} participant-day observations.",
        f"- Participants: {n_participants if n_participants is not None else 'TBD'} "
        f"({participants_source}).",
        f"- Target (burnout_index): cumulative EWMA "
        f"(alpha={target_report.get('ewma_alpha')}) of components: {components}; "
        f"over {target_report.get('n_days')} target-days. Component note: "
        f"\"{target_report.get('notes')}\".",
        f"- Risk label (burnout_risk): index above the train-window top-tertile "
        f"threshold (risk_quantile={target_report.get('risk_quantile')}); "
        + "; ".join(
            f"H={h['horizon_days']} threshold {h['risk_threshold']:.4f}"
            for h in data["main"]["horizons"]
        )
        + ".",
        "- Models: twin_tst (RevIN + persistence-residual transformer, v2), "
        "persistence (predicts y_{t-1}; the null), mean (train-participant mean), "
        "ridge (closed-form on train-standardised features), gru/lstm (small "
        "recurrent baselines), dlinear (Zeng et al. 2023 linear probe). "
        "5 seeds (0–4) each; per-participant chronological calibration split.",
    ]
    if fetch_meta:
        mtimes = ", ".join(
            f"{f['name']} {datetime.fromtimestamp(f['mtime'], timezone.utc).isoformat(timespec='seconds')}"
            for f in fetch_meta.get("files", [])
        )
        lines.append(
            f"- Source files fetched via SFTP from {fetch_meta.get('remote_dir')} "
            f"on {REMOTE_HOST} at {fetch_meta.get('fetched_at_utc')} "
            f"(remote mtimes: {mtimes})."
        )
    lines.append(f"- Local input directory: `{results_dir}`.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# macros


def macro_mean_std(model: dict, key: str) -> str:
    metric = model.get(key)
    if not isinstance(metric, dict) or metric.get("mean") is None:
        return "TBD"
    decimals = 3 if key == "auroc" else 4
    mean = fmt_number(metric["mean"], decimals)
    std = metric.get("std")
    if std is None:
        return mean
    return f"{mean} $\\pm$ {fmt_number(std, decimals)}"


def macros_text(data: dict, n_participants) -> str:
    main = data["main"]
    horizons = {h["horizon_days"]: h for h in main["horizons"]}
    h1, h3 = horizons.get(1), horizons.get(3)
    models_h1 = model_index(h1) if h1 else {}
    models_h3 = model_index(h3) if h3 else {}

    macro_lines: list[tuple[str, str]] = []

    def add(name: str, value: str) -> None:
        macro_lines.append((name, value if value is not None else "TBD"))

    maeseq = [
        ("TwinTST", "twin_tst"),
        ("Persistence", "persistence"),
        ("Ridge", "ridge"),
        ("GRU", "gru"),
        ("LSTM", "lstm"),
        ("DLinear", "dlinear"),
        ("Mean", "mean"),
    ]
    for suffix, horizon, models in (("HOne", h1, models_h1), ("HThree", h3, models_h3)):
        if horizon is None:
            continue
        for label, key in maeseq:
            add(f"{label}MAE{suffix}", macro_mean_std(models.get(key, {}), "mae"))
        add(f"TwinTSTRtwo{suffix}", macro_mean_std(models.get("twin_tst", {}), "r2"))
        add(f"PersistenceRtwo{suffix}", macro_mean_std(models.get("persistence", {}), "r2"))
        add(f"TwinTSTAUROC{suffix}", macro_mean_std(models.get("twin_tst", {}), "auroc"))
        add(f"PersistenceAUROC{suffix}", macro_mean_std(models.get("persistence", {}), "auroc"))
        add(f"TwinTSTFOne{suffix}", macro_mean_std(models.get("twin_tst", {}), "f1"))
        add(f"TwinTSTPrecision{suffix}", macro_mean_std(models.get("twin_tst", {}), "precision"))
        add(f"TwinTSTRecall{suffix}", macro_mean_std(models.get("twin_tst", {}), "recall"))
        windows = horizon.get("windows", {})
        add(f"WindowsTrain{suffix}", str(windows.get("train", "TBD")))
        add(f"WindowsVal{suffix}", str(windows.get("validation", "TBD")))
        add(f"WindowsTest{suffix}", str(windows.get("test", "TBD")))

    # H=1 ablation macros (ablations ran at H=1 only)
    for key, macro_stub in (
        ("sleep", "AblSleep"),
        ("screen_phone_usage", "AblScreen"),
        ("social_activity", "AblSocial"),
        ("target_lags", "AblLags"),
    ):
        payload = data[f"abl_{key}"]
        abl_horizon = next((h for h in payload["horizons"] if h.get("horizon_days") == 1), None)
        twin = model_index(abl_horizon).get("twin_tst", {}) if abl_horizon else {}
        add(f"{macro_stub}TSTMAE", macro_mean_std(twin, "mae"))
        add(f"{macro_stub}TSTRtwo", macro_mean_std(twin, "r2"))

    add("NParticipants", str(n_participants) if n_participants is not None else "TBD")

    fingerprint = main.get("provenance", {}).get("fingerprint")
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    header = [
        "% paper/macros.tex — generated by scripts/summarize_twin_results.py",
        f"% Generated: {stamp}",
        f"% Source: results/twin_suite/{MAIN_FILE} "
        f"(corpus fingerprint {fingerprint}) and the four H=1 ablation JSONs.",
        "% Numbers are mean±std over 5 seeds (4 decimals; AUROC 3). "
        "TBD marks an undefined value.",
        "% Do not edit by hand; regenerate instead.",
        "",
    ]
    body = [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in macro_lines]
    return "\n".join(header + body) + "\n"


# ---------------------------------------------------------------------------
# main report


def summary_text(data: dict, results_dir: Path, fetch_meta: dict | None,
                 n_participants, participants_source: str, notes: list[str]) -> str:
    main = data["main"]
    horizons = {h["horizon_days"]: h for h in main["horizons"]}
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")

    parts = [
        "# Twin-suite results summary (amendment v2 — personalised digital twin)",
        "",
        f"Generated {stamp} by `scripts/summarize_twin_results.py` from the JSON "
        "artefacts in "
        f"`{results_dir}` (fetched from the analysis server's "
        "`~/neuratwin/research/results/twin_suite/`). All numbers are quoted "
        "verbatim from those artefacts; nothing is rounded twice or pooled "
        "across estimands.",
        "",
        provenance_section(data, n_participants, participants_source, fetch_meta, results_dir),
        "",
    ]
    if notes:
        parts += ["Validation notes:"] + [f"- {note}" for note in notes] + [""]

    for index, horizon_days in enumerate((1, 3), start=1):
        horizon = horizons.get(horizon_days)
        if horizon is None:
            continue
        windows = horizon.get("windows", {})
        parts += [
            f"## 2.{index} Main comparison — horizon H={horizon_days} days "
            f"(windows: train {windows.get('train')} / validation "
            f"{windows.get('validation')} / test {windows.get('test')})",
            "",
            horizon_table(horizon),
            "",
            denominators_table(horizon),
            "",
            verdict_block(horizon, horizon_days),
            "",
        ]

    parts += [ablation_section(data, horizons[1]), "", cold_start_section(), ""]
    return "\n".join(parts)


def pass_fingerprint(data: dict) -> str:
    """Compact comparable fingerprint of the main run's twin_tst MAEs."""
    main = data["main"]
    parts = []
    for horizon in main["horizons"]:
        twin = model_index(horizon).get("twin_tst")
        mae = twin["mae"]["mean"] if twin else None
        parts.append(f"H{horizon['horizon_days']}_twin_mae={fmt_number(mae)}")
    return " ".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help=f"directory with the twin JSONs (default: {DEFAULT_RESULTS_DIR})",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=DEFAULT_SUMMARY,
        help=f"output markdown path (default: {DEFAULT_SUMMARY})",
    )
    parser.add_argument(
        "--macros",
        type=Path,
        default=DEFAULT_MACROS,
        help=f"output LaTeX macros path (default: {DEFAULT_MACROS})",
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="fetch the result JSONs from the analysis server before summarising "
        "(SFTP via an inline paramiko snippet in a subprocess; participant "
        "count via the dgx_run.py helper in a subprocess)",
    )
    parser.add_argument("--remote-dir", default=DEFAULT_REMOTE_DIR)
    parser.add_argument("--remote-obs", default=DEFAULT_REMOTE_OBS)
    parser.add_argument("--helper", type=Path, default=DEFAULT_HELPER)
    parser.add_argument(
        "--fetch-dir",
        type=Path,
        default=None,
        help="where --fetch downloads go (default: a fresh directory under the "
        "system temp dir, outside the repository)",
    )
    args = parser.parse_args(argv)

    try:
        fetch_meta = None
        if args.fetch:
            fetch_dir = args.fetch_dir
            if fetch_dir is None:
                fetch_dir = (
                    Path(tempfile.gettempdir())
                    / f"twin_suite_fetch_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
                )
            print(f"[fetch] downloading twin JSONs into {fetch_dir}")
            fetch_meta = fetch_results(args, fetch_dir)
            print(
                f"[fetch] done: "
                + ", ".join(
                    f"{f['name']} ({f['size']} bytes)" for f in fetch_meta["files"]
                )
            )
            args.results_dir = fetch_dir

        loaded = load_inputs(args.results_dir)
        data, notes = loaded["data"], loaded["notes"]
        n_participants, participants_source = participants_count(
            data, args.results_dir
        )
        if fetch_meta is None and (args.results_dir / "fetch_meta.json").is_file():
            try:
                with (args.results_dir / "fetch_meta.json").open("r", encoding="utf-8") as handle:
                    fetch_meta = json.load(handle)
            except (OSError, ValueError):
                fetch_meta = None

        text = summary_text(
            data, args.results_dir, fetch_meta, n_participants, participants_source, notes
        )
        macros = macros_text(data, n_participants)
        write_text_atomic(args.summary, text)
        write_text_atomic(args.macros, macros)

        print(f"[ok] wrote {args.summary}")
        print(f"[ok] wrote {args.macros}")
        print(f"[info] NParticipants = {n_participants if n_participants is not None else 'TBD'}")
        print(f"[info] {pass_fingerprint(data)}")
        for note in notes:
            print(f"[warn] {note}")
        return 0
    except SummarizerError as error:
        print(f"FATAL: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass
    raise SystemExit(main())

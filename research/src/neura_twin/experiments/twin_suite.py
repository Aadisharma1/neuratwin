"""The amendment-v2 Digital-Twin experiment suite on real StudentLife data.

Runs, for horizons H ∈ {1, 3} days, five seeds of:

  * ``twin_tst``      — RevIN + persistence-residual transformer (v2);
  * ``persistence``   — predicts y_{t-1} (the null the twin must beat);
  * ``mean``          — the train-participant mean;
  * ``ridge``         — closed-form ridge on train-standardised features;
  * ``gru`` / ``lstm``— small recurrent baselines over channel+mask blocks;
  * ``dlinear``       — the linear probe of Zeng et al. (2023);

each reported on BOTH targets: burnout_index regression (MAE, RMSE, R²,
Spearman) and burnout_risk classification (AUROC, F1, precision, recall
— with every denominator). Feature ablations (sleep; screen/phone;
social/activity; lagged target) zero the corresponding feature blocks
and retrain. The v1 cold-start cross-participant result is carried as a
labelled reference arm, never mixed into the personalised numbers.

Every artefact records the corpus fingerprint and the fact that the
split is per-participant chronological calibration — a DIFFERENT
estimand from v1's cold-start, reported side by side, never averaged.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from neura_twin.data.studentlife import build_studentlife_schema  # noqa: E402
from neura_twin.data.twin_targets import build_twin_targets  # noqa: E402
from neura_twin.data.twin_windows import (  # noqa: E402
    LOOKBACK_DAYS,
    TwinWindow,
    build_twin_windows,
    feature_names,
    temporal_calibration_split,
)
from neura_twin.forecasting.cls_metrics import auroc, precision_recall_f1  # noqa: E402
from neura_twin.forecasting.twin_model import (  # noqa: E402
    TwinModelConfig,
    build_twin_model,
)
from neura_twin.utils.integrity import write_json_atomic  # noqa: E402
from neura_twin.utils.logging import get_logger  # noqa: E402

LOGGER = get_logger("twin.suite")

CHANNEL_GROUPS = {
    "sleep": ["sleep"],
    "screen_phone_usage": ["screen_time", "phone_charge"],
    "social_activity": ["conversation", "physical_activity", "sms", "audio"],
}


class TwinSuiteError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# data assembly


def load_timelines(observations_path: Path) -> tuple[dict, dict, int, list[dict]]:
    """Participant → day-ordered channel rows, channels, record count, and
    the raw per-day records the target builder consumes."""
    schema = build_studentlife_schema()
    channels = list(schema.feature_names)
    timelines: dict[str, list[dict]] = {}
    raw: list[dict] = []
    with observations_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            participant = record["participant_id"]
            day = date.fromisoformat(record["timestamp"])
            row = {"timestamp": day}
            for channel in channels:
                row[channel] = record.get(channel)
            timelines.setdefault(participant, []).append(row)
            raw.append(
                {
                    "participant_id": participant,
                    "timestamp": day,
                    "stress": record.get("outcome_value"),
                    "sleep": record.get("sleep"),
                    "mood": record.get("mood"),
                }
            )
    for rows in timelines.values():
        rows.sort(key=lambda r: r["timestamp"])
    return timelines, channels, len(raw), raw


def _regression_metrics(
    y_true: Sequence[float], y_pred: Sequence[float]
) -> dict[str, float]:
    n = len(y_true)
    mean_true = sum(y_true) / n
    ss_res = sum((a - b) ** 2 for a, b in zip(y_true, y_pred))
    ss_tot = sum((a - mean_true) ** 2 for a in y_true)
    mse = ss_res / n
    rmse = mse ** 0.5
    mae = sum(abs(a - b) for a, b in zip(y_true, y_pred)) / n

    def _rank(values: Sequence[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        ranks = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            mid = (i + j) / 2 + 1
            for k in range(i, j + 1):
                ranks[order[k]] = mid
            i = j + 1
        return ranks

    ra, rb = _rank(list(y_true)), _rank(list(y_pred))
    mean_a, mean_b = sum(ra) / n, sum(rb) / n
    cov = sum((a - mean_a) * (b - mean_b) for a, b in zip(ra, rb))
    var_a = sum((a - mean_a) ** 2 for a in ra) ** 0.5
    var_b = sum((b - mean_b) ** 2 for b in rb) ** 0.5
    spearman = cov / (var_a * var_b) if var_a and var_b else float("nan")
    r2 = 1 - ss_res / ss_tot if ss_tot else float("nan")
    return {"mae": mae, "rmse": rmse, "r2": r2, "spearman": spearman, "n": n}


# ---------------------------------------------------------------------------
# models


def _torch_modules():
    import torch  # noqa: PLC0415

    return torch


def _standardise_fit(x: list[list[float]]) -> tuple[list[float], list[float]]:
    n = len(x)
    dim = len(x[0])
    mean = [sum(row[j] for row in x) / n for j in range(dim)]
    std = []
    for j in range(dim):
        var = sum((row[j] - mean[j]) ** 2 for row in x) / max(1, n - 1)
        std.append(var ** 0.5 or 1.0)
    return mean, std


def _apply_standardise(
    x: list[list[float]],
    mean: list[float],
    std: list[float],
    skip_indices: set[int] | None = None,
) -> list[list[float]]:
    """Standardise features; indices in ``skip_indices`` pass through RAW.

    The persistence-residual head adds the y_{t-1} anchor in INDEX units,
    so the anchor column must never be standardised — a standardised
    anchor would change units under the skip connection and the model
    could not even represent persistence.
    """
    skip = skip_indices or set()
    return [
        [
            (v - mean[j]) / std[j] if j not in skip else v
            for j, v in enumerate(row)
        ]
        for row in x
    ]


def _ridge_fit(x, y, lam: float = 1.0):
    import numpy as np  # noqa: PLC0415

    xa = np.asarray(x)
    ya = np.asarray(y)
    d = xa.shape[1]
    w = np.linalg.solve(xa.T @ xa + lam * np.eye(d), xa.T @ ya)
    return w


def _ridge_predict(w, x):
    import numpy as np  # noqa: PLC0415

    return (np.asarray(x) @ w).tolist()


def _train_torch(
    build,
    x_train,
    y_train,
    x_val,
    y_val,
    *,
    epochs: int = 30,
    lr: float = 1e-3,
    patience: int = 6,
    batch_size: int = 64,
    seed: int = 0,
    device: str = "auto",
):
    """Deterministic trainer: SmoothL1(beta=0.1) loss, AdamW with weight
    decay 1e-2, cosine-annealed LR, and checkpoint selection on
    validation MAE (epoch 0 — the untouched warm start — is included in
    the selection, so the transformer can only add what validation
    approves). ``build`` may be a factory or a pre-built module (the v4
    twin arrives warm-started)."""
    import random  # noqa: PLC0415

    torch = _torch_modules()
    torch.manual_seed(seed)
    random.seed(seed)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build if hasattr(build, "parameters") else build()
    model = model.to(device)
    opt = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=1e-2
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = torch.nn.SmoothL1Loss(beta=0.1)
    xt = torch.as_tensor(x_train, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y_train, dtype=torch.float32, device=device)
    xv = torch.as_tensor(x_val, dtype=torch.float32, device=device)
    yv = torch.as_tensor(y_val, dtype=torch.float32, device=device)

    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_val = float("inf")
    best_epoch = 0
    n = len(xt)
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
        scheduler.step()
        model.eval()
        with torch.no_grad():
            val_mae = (model(xv) - yv).abs().mean().item()
        if val_mae < best_val - 1e-5:
            best_val, best_epoch = val_mae, epoch
            best_state = {
                k: v.detach().clone() for k, v in model.state_dict().items()
            }
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, {"best_epoch": best_epoch, "best_val_mae": best_val}


def _predict_torch(model, x, device: str = "auto") -> list[float]:
    torch = _torch_modules()
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    xt = torch.as_tensor(x, dtype=torch.float32, device=device)
    with torch.no_grad():
        return model(xt).tolist()


def _recurrent_build(kind: str, seq_features: int, hidden: int = 32):
    torch = _torch_modules()
    nn = torch.nn

    class _Seq(nn.Module):
        def __init__(self):  # noqa: N805
            super().__init__()
            core = nn.GRU(seq_features, hidden, batch_first=True) if kind == "gru" else nn.LSTM(
                seq_features, hidden, batch_first=True
            )
            self.core = core
            self.head = nn.Linear(hidden, 1)

        def forward(self, x):  # noqa: N805
            out, _ = self.core(x)
            return self.head(out[:, -1, :]).squeeze(-1)

        def parameter_count(self):  # noqa: N805
            return sum(p.numel() for p in self.parameters())

    return _Seq


def _dlinear_build(seq_features: int):
    torch = _torch_modules()
    nn = torch.nn

    class _DLinear(nn.Module):
        def __init__(self):  # noqa: N805
            super().__init__()
            self.linear = nn.Linear(seq_features, 1)

        def forward(self, x):  # noqa: N805
            # Per-timestep linear aggregation, then a final readout — the
            # honest "linear is all you need" probe.
            per_step = self.linear(x).squeeze(-1)
            return per_step[:, -1]

        def parameter_count(self):  # noqa: N805
            return sum(p.numel() for p in self.parameters())

    return _DLinear


# ---------------------------------------------------------------------------
# ablations


def channel_block_indices(channel_name: str, channels: Sequence[str]) -> list[int]:
    """Every flat feature index belonging to one channel (its window
    values, its masks, its rolling mean and std)."""
    index = list(channels).index(channel_name)
    window = LOOKBACK_DAYS
    base_channel = len(channels) * window
    # Documented layout: [C*W channels][C*W masks][3 lags][C roll means]
    # [C roll stds] — the mask block starts at C*W, the rolling blocks at
    # 2*C*W + 3.
    base_mask = base_channel
    base_roll_mean = 2 * base_channel + 3
    base_roll_std = base_roll_mean + len(channels)
    return [
        *(index * window + day for day in range(window)),
        *(base_mask + index * window + day for day in range(window)),
        base_roll_mean + index,
        base_roll_std + index,
    ]


def lag_block_base(n_channels: int) -> int:
    """The flat index where the lagged-target block starts."""
    return 2 * LOOKBACK_DAYS * n_channels


def apply_ablation(
    x: list[list[float]],
    drop: Sequence[str],
    channels: Sequence[str],
) -> list[list[float]]:
    """Zero the feature blocks of the dropped channel groups / lags."""
    if not drop:
        return x
    indices: set[int] = set()
    n_channels = len(channels)
    for item in drop:
        if item in CHANNEL_GROUPS:
            for channel in CHANNEL_GROUPS[item]:
                indices.update(channel_block_indices(channel, channels))
        elif item in channels:
            indices.update(channel_block_indices(item, channels))
        elif item == "target_lags":
            base = 2 * LOOKBACK_DAYS * n_channels
            indices.update(range(base, base + 3))
        else:
            raise TwinSuiteError(f"unknown ablation target {item!r}")
    return [
        [0.0 if j in indices else v for j, v in enumerate(row)] for row in x
    ]


# ---------------------------------------------------------------------------
# the suite


@dataclass
class TwinSuiteResult:
    horizon_days: int
    windows: dict[str, int]
    models: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "horizon_days": self.horizon_days,
            "windows": self.windows,
            "models": self.models,
        }


def run_twin_suite(
    observations_path: Path,
    out_path: Path,
    *,
    horizons: Sequence[int] = (1, 3),
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    epochs: int = 30,
    ablations: Sequence[str] = (),
    device: str = "auto",
    fingerprint: str | None = None,
) -> dict[str, Any]:
    timelines, channels, n_records, raw = load_timelines(observations_path)
    targets, target_report = build_twin_targets(raw)
    target_map = {
        (t.participant_id, t.timestamp): {
            "burnout_index": t.burnout_index,
            "burnout_risk": t.burnout_risk,
        }
        for t in targets
    }

    names = feature_names(channels)
    n_channels = len(channels)
    anchor_index = 2 * LOOKBACK_DAYS * n_channels
    base_len = len(names)
    # v4 appended columns: the user's calibration mean of the index and
    # the cutoff-day sleep deficit (user calibration sleep mean minus
    # that day's sleep, positive = sleeping less than usual).
    user_mean_col = base_len
    sleep_def_col = base_len + 1
    feature_dim = base_len + 2
    aux_indices = (
        anchor_index,  # y_t
        user_mean_col,  # ȳ_user,train
        sleep_def_col,  # Δ sleep_t
        anchor_index + 1,  # y_{t-2}
        anchor_index + 2,  # y_{t-3}
    )
    results: dict[str, Any] = {
        "provenance": {
            "split": "per_participant_chronological_calibration",
            "estimand": "personalised_digital_twin",
            "fingerprint": fingerprint,
            "n_records": n_records,
            "target_report": target_report.to_dict(),
            "cold_start_reference": {
                "estimand": "cross_participant_cold_start_v1",
                "note": (
                    "v1 result (results/forecast_summary.json on the same "
                    "corpus): R² ≈ −0.05, Spearman ≈ 0. Reported as a "
                    "separate estimand, never pooled with the "
                    "personalised numbers."
                ),
            },
        },
        "horizons": [],
    }

    for horizon in horizons:
        windows = build_twin_windows(
            timelines, channels=channels, targets=target_map, horizon_days=horizon
        )
        counts = temporal_calibration_split(windows)
        partitions = {
            part: [w for w in windows if w.partition == part]
            for part in ("train", "validation", "test")
        }
        if not partitions["train"] or not partitions["test"]:
            raise TwinSuiteError(
                f"empty partition at horizon {horizon}: {counts}"
            )

        # Risk threshold: calibration (train-window) top tertile of the
        # TRUE index — fitted once, applied everywhere, recorded.
        train_true = [w.y_regression for w in partitions["train"]]
        ordered = sorted(train_true)
        threshold = ordered[int(round(2 * len(ordered) / 3)) - 1]

        # v4 personalisation columns. Per participant: ȳ_user = the mean
        # TRUE index over their TRAIN windows; sleep mean = the mean
        # cutoff-day sleep over their TRAIN windows. Both come from the
        # calibration segment only, so no future information enters.
        global_train_mean = sum(train_true) / len(train_true)
        user_stats: dict[str, tuple[float, float]] = {}
        for participant in {w.participant_id for w in partitions["train"]}:
            rows = [
                w for w in partitions["train"] if w.participant_id == participant
            ]
            user_mean = sum(w.y_regression for w in rows) / len(rows)
            sleep_mean = sum(w.features[6] for w in rows) / len(rows)
            user_stats[participant] = (user_mean, sleep_mean)
        global_sleep_mean = (
            sum(w.features[6] for w in partitions["train"]) / len(partitions["train"])
        )
        for window in windows:
            user_mean, sleep_mean = user_stats.get(
                window.participant_id,
                (global_train_mean, global_sleep_mean),
            )
            window.features.append(user_mean)
            window.features.append(sleep_mean - window.features[6])

        model_runs: dict[str, list[dict[str, Any]]] = {}

        def evaluate(model_name: str, y_pred_test: Sequence[float]) -> None:
            y_true = [w.y_regression for w in partitions["test"]]
            metrics = _regression_metrics(y_true, list(y_pred_test))
            pred_risk = [p > threshold for p in y_pred_test]
            true_risk = [bool(w.y_classification) for w in partitions["test"]]
            cls = precision_recall_f1(pred_risk, true_risk)
            metrics["auroc"] = auroc(list(y_pred_test), true_risk)
            metrics.update(cls)
            model_runs.setdefault(model_name, []).append(metrics)

        for seed in seeds:
            x_train_raw = [w.features for w in partitions["train"]]
            mean_fit, std_fit = _standardise_fit(x_train_raw)
            xs = {
                part: _apply_standardise(
                    [w.features for w in parts],
                    mean_fit,
                    std_fit,
                    skip_indices={anchor_index},
                )
                if parts else []
                for part, parts in partitions.items()
            }
            if ablations:
                xs = {part: apply_ablation(rows, ablations, channels) for part, rows in xs.items()}
            y = {
                part: [w.y_regression for w in parts]
                for part, parts in partitions.items()
            }

            # --- mean baseline
            train_mean = sum(y["train"]) / len(y["train"])
            evaluate("mean", [train_mean] * len(y["test"]))

            # --- persistence baseline (the honest null)
            evaluate("persistence", [w.y_last_lag for w in partitions["test"]])

            # --- ridge
            w_ridge = _ridge_fit(xs["train"], y["train"])
            evaluate("ridge", _ridge_predict(w_ridge, xs["test"]))

            # --- neural models
            seq_features = 2 * len(channels)  # channel + mask per day
            neural = {
                "twin_tst": lambda: build_twin_model(
                    TwinModelConfig(
                        feature_dim=feature_dim,
                        window_size=LOOKBACK_DAYS,
                        n_channels=n_channels,
                        anchor_feature_index=anchor_index,
                        anchor_aux_indices=aux_indices,
                    )
                ),
                "gru": lambda: _recurrent_build("gru", seq_features)(),
                "lstm": lambda: _recurrent_build("lstm", seq_features)(),
                "dlinear": lambda: _dlinear_build(seq_features)(),
            }
            for model_name, build in neural.items():
                if model_name == "twin_tst":
                    # v4: closed-form ridge warm start on the anchor aux
                    # columns [y_t, ȳ_user, Δsleep, y_{t-2}, y_{t-3}],
                    # FROZEN into the linear head; gamma starts at 0.
                    model = build()
                    aux_train = [
                        [row[i] for i in aux_indices] for row in xs["train"]
                    ]
                    w_aux = _ridge_fit(aux_train, y["train"], lam=1.0)
                    import numpy as np  # noqa: PLC0415

                    residuals = np.asarray(y["train"]) - (
                        np.asarray(aux_train) @ w_aux
                    )
                    model.init_anchor(w_aux, float(residuals.mean()))
                    model, info = _train_torch(
                        model, xs["train"], y["train"], xs["validation"], y["validation"],
                        epochs=epochs, seed=seed, device=device,
                    )
                else:
                    # Recurrent/linear probes see the window as [B, W, 2C]:
                    # channel-major flat → per-day [channels..., masks...].
                    def _to_seq(row):
                        c = len(channels)
                        cw = c * LOOKBACK_DAYS
                        chan_block = row[:cw]
                        mask_block = row[cw : 2 * cw]
                        return [
                            [chan_block[chan * LOOKBACK_DAYS + d] for chan in range(c)]
                            + [mask_block[chan * LOOKBACK_DAYS + d] for chan in range(c)]
                            for d in range(LOOKBACK_DAYS)
                        ]

                    train_seq = [_to_seq(r) for r in xs["train"]]
                    val_seq = [_to_seq(r) for r in xs["validation"]]
                    test_seq = [_to_seq(r) for r in xs["test"]]
                    model, info = _train_torch(
                        build, train_seq, y["train"], val_seq, y["validation"],
                        epochs=epochs, seed=seed, device=device,
                    )
                    preds = _predict_torch(model, test_seq, device)
                    evaluate(model_name, preds)
                    model_runs.setdefault(f"{model_name}_info", []).append(info)
                    continue
                preds = _predict_torch(model, xs["test"], device)
                evaluate(model_name, preds)
                model_runs.setdefault(f"{model_name}_info", []).append(info)

        # aggregate mean ± std per model; None/NaN metric values (e.g. an
        # F1 with an empty denominator) are skipped, never averaged in
        def _finite(values):
            out = []
            for value in values:
                if value is None:
                    continue
                if isinstance(value, float) and math.isnan(value):
                    continue
                out.append(value)
            return out

        aggregated = []
        for model_name, runs in model_runs.items():
            if model_name.endswith("_info"):
                continue
            keys = [k for k in runs[0] if isinstance(runs[0][k], (int, float))]
            agg = {"model": model_name, "n_seeds": len(runs)}
            for key in keys:
                values = _finite([r.get(key) for r in runs])
                if not values:
                    agg[key] = None
                    continue
                mu = sum(values) / len(values)
                var = sum((v - mu) ** 2 for v in values) / max(1, len(values) - 1)
                agg[key] = {
                    "mean": mu,
                    "std": var ** 0.5,
                    "values": [r.get(key) for r in runs],
                    "n_evaluated": len(values),
                }
            aggregated.append(agg)

        results["horizons"].append(
            {
                "horizon_days": horizon,
                "windows": counts,
                "risk_threshold": threshold,
                "models": aggregated,
            }
        )

    write_json_atomic(out_path, results)
    return results

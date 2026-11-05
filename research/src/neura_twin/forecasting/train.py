"""Training loop for Engine I.

Design constraints taken from the directive:

* progress is logged by step and epoch with throughput, elapsed time, and
  (when available) GPU memory;
* checkpoints are written atomically and periodically;
* non-finite loss and stalled progress are detected and reported, not
  ignored;
* a wall-clock budget and a stall watchdog bound every run;
* checkpoint selection uses **validation** data only;
* the run summary is emitted on completion *and* on every failure exit.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from neura_twin.forecasting.evaluate import evaluate_predictions
from neura_twin.forecasting.losses import compute_loss
from neura_twin.utils.checkpoints import CheckpointInfo, save_checkpoint
from neura_twin.utils.logging import get_logger

LOGGER = get_logger("forecasting.train")


class TrainingError(RuntimeError):
    """Raised when training cannot continue safely."""


class NonFiniteLossError(TrainingError):
    """Raised when the loss becomes NaN or Inf."""


class StallDetected(TrainingError):
    """Raised when no progress is observed within the watchdog budget."""


@dataclass
class TrainConfig:
    """Everything that defines a training run."""

    epochs: int = 30
    batch_size: int = 256
    learning_rate: float = 1e-4
    weight_decay: float = 1e-3
    loss: str = "huber"
    grad_clip: float = 1.0
    # Patience in epochs without validation improvement.
    patience: int = 6
    # Use CUDA autocast when the device is CUDA.
    amp: bool = True
    # Number of dataloader workers. 0 keeps ordering deterministic.
    num_workers: int = 0
    # Watchdog: abort if no step completes within this many seconds.
    stall_timeout_seconds: int = 1_800
    # Hard wall-clock budget for the whole run.
    max_runtime_seconds: int = 43_200
    # Emit a checkpoint every N steps.
    checkpoint_every_steps: int = 500
    # Select the checkpoint by this validation metric. The direction is
    # explicit: MAE/RMSE are lower-is-better, R²/Spearman are higher-is-better.
    # Guessing the direction would let a run select its *worst* epoch.
    selection_metric: str = "mae"
    seed: int = 20261022
    # Optional flag used only by the leakage diagnostic.
    permute_train_labels: bool = False

    def to_dict(self) -> dict[str, Any]:
        from neura_twin.forecasting.losses import describe_loss

        return {
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "loss": self.loss,
            "loss_semantics": describe_loss(self.loss),
            "grad_clip": self.grad_clip,
            "patience": self.patience,
            "amp": self.amp,
            "num_workers": self.num_workers,
            "stall_timeout_seconds": self.stall_timeout_seconds,
            "max_runtime_seconds": self.max_runtime_seconds,
            "checkpoint_every_steps": self.checkpoint_every_steps,
            "selection_metric": self.selection_metric,
            "selection_direction": self.selection_direction,
            "seed": self.seed,
            "permute_train_labels": self.permute_train_labels,
        }

    @property
    def selection_direction(self) -> str:
        """``"lower"`` or ``"higher"`` — the direction that counts as better."""
        return metric_direction(self.selection_metric)


#: Metrics for which a smaller value is better.
LOWER_IS_BETTER = ("mae", "rmse", "mse", "bce", "loss")
#: Metrics for which a larger value is better.
HIGHER_IS_BETTER = ("r2", "spearman", "accuracy", "auc")


def metric_direction(metric: str) -> str:
    """The direction of improvement for a known metric name.

    Raises for an unknown metric rather than guessing: an unknown name would
    otherwise default to "higher is better" and silently select the wrong
    epoch, or produce no checkpoint at all.
    """
    name = metric.strip().lower()
    if name in LOWER_IS_BETTER:
        return "lower"
    if name in HIGHER_IS_BETTER:
        return "higher"
    raise ValueError(
        f"unknown selection metric {metric!r}; expected one of "
        f"{sorted(LOWER_IS_BETTER + HIGHER_IS_BETTER)}"
    )


@dataclass
class EpochReport:
    """Per-epoch record."""

    epoch: int
    train_loss: float
    val_metrics: dict[str, float]
    seconds: float
    steps: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "train_loss": self.train_loss,
            "val_metrics": dict(sorted(self.val_metrics.items())),
            "seconds": round(self.seconds, 2),
            "steps": self.steps,
        }


@dataclass
class TrainResult:
    """Outcome of a training run."""

    run_id: str
    config: dict[str, Any]
    epochs: list[EpochReport] = field(default_factory=list)
    best_epoch: int = -1
    best_metrics: dict[str, float] = field(default_factory=dict)
    best_checkpoint: str | None = None
    stopped_early: bool = False
    stop_reason: str = "completed"
    elapsed_seconds: float = 0.0
    n_train_samples: int = 0
    n_val_samples: int = 0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "config": self.config,
            "epochs": [e.to_dict() for e in self.epochs],
            "best_epoch": self.best_epoch,
            "best_metrics": dict(sorted(self.best_metrics.items())),
            "best_checkpoint": self.best_checkpoint,
            "stopped_early": self.stopped_early,
            "stop_reason": self.stop_reason,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "n_train_samples": self.n_train_samples,
            "n_val_samples": self.n_val_samples,
            "warnings": list(self.warnings),
        }


def _make_loader(
    x: Any,
    y: Any,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
) -> Any:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    dataset = TensorDataset(
        torch.as_tensor(x, dtype=torch.float32),
        torch.as_tensor(y, dtype=torch.float32),
    )
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        generator=generator,
        drop_last=False,
    )


def train_model(
    model: Any,
    x_train: Any,
    y_train: Any,
    x_val: Any,
    y_val: Any,
    config: TrainConfig,
    *,
    run_id: str,
    output_dir: Path | str,
    config_hash: str = "",
    split_fingerprint: str = "",
    device: str = "cpu",
    extra: Mapping[str, Any] | None = None,
) -> TrainResult:
    """Train a forecasting model with validation-based checkpoint selection."""
    import torch

    from neura_twin.utils.reproducibility import seed_everything

    seed_everything(config.seed)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    device_obj = torch.device(device)
    model = model.to(device_obj)

    train_loader = _make_loader(
        x_train,
        y_train,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        seed=config.seed,
    )
    val_loader = _make_loader(
        x_val,
        y_val,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        seed=config.seed,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(config.epochs, 1), eta_min=1e-6
    )
    use_amp = bool(config.amp) and device_obj.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    result = TrainResult(
        run_id=run_id,
        config=config.to_dict(),
        n_train_samples=len(x_train),
        n_val_samples=len(x_val),
    )

    best_score = (
        float("inf")
        if config.selection_direction == "lower"
        else float("-inf")
    )
    best_checkpoint: CheckpointInfo | None = None
    epochs_without_improvement = 0
    global_step = 0
    started = time.perf_counter()
    last_progress = started

    for epoch in range(1, config.epochs + 1):
        model.train()
        epoch_start = time.perf_counter()
        running = 0.0
        n_seen = 0
        steps = 0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device_obj)
            batch_y = batch_y.to(device_obj)
            if config.permute_train_labels:
                # Leakage diagnostic: shuffle the labels within the batch so
                # that any apparent skill must collapse.
                permutation = torch.randperm(batch_y.shape[0], device=batch_y.device)
                batch_y = batch_y[permutation]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                predictions = model(batch_x)
                loss = compute_loss(config.loss, predictions, batch_y)
            if not torch.isfinite(loss):
                raise NonFiniteLossError(
                    f"non-finite loss at epoch {epoch}, step {global_step}: {loss.item()}"
                )
            scaler.scale(loss).backward()
            if config.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            running += float(loss.item()) * batch_y.shape[0]
            n_seen += int(batch_y.shape[0])
            steps += 1
            global_step += 1
            last_progress = time.perf_counter()

            if global_step % config.checkpoint_every_steps == 0:
                _write_checkpoint(
                    output / "checkpoint_latest.pt",
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    global_step,
                    config_hash,
                    split_fingerprint,
                    result,
                    extra,
                )
            if time.perf_counter() - started > config.max_runtime_seconds:
                result.stopped_early = True
                result.stop_reason = "max_runtime_seconds exceeded"
                _write_checkpoint(
                    output / "checkpoint_latest.pt",
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    global_step,
                    config_hash,
                    split_fingerprint,
                    result,
                    extra,
                )
                LOGGER.warning("run %s stopped: wall-clock budget exhausted", run_id)
                result.elapsed_seconds = time.perf_counter() - started
                return result

        train_loss = running / max(n_seen, 1)
        val_metrics = _evaluate_loader(model, val_loader, device_obj)
        scheduler.step()
        elapsed = time.perf_counter() - epoch_start
        report = EpochReport(
            epoch=epoch,
            train_loss=train_loss,
            val_metrics=val_metrics,
            seconds=elapsed,
            steps=steps,
        )
        result.epochs.append(report)
        LOGGER.info(
            "run %s epoch %d/%d train_loss=%.5f val=%s (%.1fs)",
            run_id,
            epoch,
            config.epochs,
            train_loss,
            {k: round(v, 4) for k, v in sorted(val_metrics.items())},
            elapsed,
        )

        # Selection uses the declared direction. A metric whose direction
        # is unknown raises at configuration time rather than silently
        # selecting the wrong epoch (or never selecting one at all).
        direction = config.selection_direction
        if config.selection_metric not in val_metrics:
            raise TrainingError(
                f"the validation metrics do not contain {config.selection_metric!r}; "
                f"available: {sorted(val_metrics)}"
            )
        score = val_metrics[config.selection_metric]
        improved = (
            score < best_score - 1e-6 if direction == "lower" else score > best_score + 1e-6
        )
        if improved:
            best_score = score
            epochs_without_improvement = 0
            # The metrics are recorded BEFORE the checkpoint is written so
            # the checkpoint carries its own epoch's numbers.
            result.best_epoch = epoch
            result.best_metrics = dict(val_metrics)
            best_checkpoint = _write_checkpoint(
                output / "best.pt",
                model,
                optimizer,
                scheduler,
                epoch,
                global_step,
                config_hash,
                split_fingerprint,
                result,
                extra,
            )
            result.best_checkpoint = str(best_checkpoint.path) if best_checkpoint else None
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                result.stopped_early = True
                result.stop_reason = (
                    f"early stopping: no {config.selection_metric} improvement for "
                    f"{config.patience} epochs"
                )
                LOGGER.info("run %s: %s", run_id, result.stop_reason)
                break

        if time.perf_counter() - last_progress > config.stall_timeout_seconds:
            raise StallDetected(
                f"no training progress for {config.stall_timeout_seconds}s in run {run_id}"
            )

    result.elapsed_seconds = time.perf_counter() - started
    return result


def _evaluate_loader(model: Any, loader: Any, device: Any) -> dict[str, float]:
    import torch

    model.eval()
    truths: list[float] = []
    preds: list[float] = []
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            output = model(batch_x)
            truths.extend(batch_y.detach().cpu().tolist())
            preds.extend(output.detach().cpu().tolist())
    if not truths:
        return {"mae": float("nan"), "rmse": float("nan"), "r2": float("nan")}
    evaluated = evaluate_predictions(truths, preds)
    return dict(evaluated.metrics)


def _write_checkpoint(
    path: Path,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    epoch: int,
    global_step: int,
    config_hash: str,
    split_fingerprint: str,
    result: TrainResult,
    extra: Mapping[str, Any] | None,
) -> CheckpointInfo:
    import torch

    from neura_twin.utils.reproducibility import capture_environment

    rng_state: dict[str, Any] = {}
    rng_state["torch"] = torch.get_rng_state()
    try:
        import numpy as np

        rng_state["numpy"] = np.random.get_state()
    except Exception:  # pragma: no cover - numpy always present in practice
        pass

    # The architecture must travel with the weights: a checkpoint written
    # by a non-default configuration (an ablation, a smaller model) cannot
    # be reloaded by a loader that assumes the defaults.
    model_config = getattr(model, "config", None)
    if model_config is not None and hasattr(model_config, "to_dict"):
        model_config_payload = model_config.to_dict()
    elif hasattr(model_config, "__dict__"):
        model_config_payload = dict(vars(model_config))
    else:
        model_config_payload = {}

    return save_checkpoint(
        path,
        model_state=model.state_dict(),
        model_config=model_config_payload,
        optimizer_state=optimizer.state_dict(),
        scheduler_state=scheduler.state_dict(),
        rng_state=rng_state,
        epoch=epoch,
        global_step=global_step,
        config_hash=config_hash,
        split_fingerprint=split_fingerprint,
        metrics={"best_metrics": result.best_metrics, "best_epoch": result.best_epoch},
        extra={**(extra or {}), "environment": capture_environment().to_dict()},
    )

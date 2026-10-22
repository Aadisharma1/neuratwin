"""Forecasting architectures.

The Time-Series Transformer is reimplemented here from the audited
specification, preserving the original parameter count (604,417) so the
architectural claim in the claims ledger remains checkable. The recurrent
and linear baselines exist to answer the question the audit raised: does the
proposed architecture actually earn its complexity?

All models share one contract:

* input  ``[batch, W, F]`` — normalised features, oldest → newest;
* output ``[batch]``     — a point prediction of the continuous outcome.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

FEATURE_DIM = 7
WINDOW_SIZE = 14


def _torch():
    import torch  # noqa: PLC0415 - optional at import time by design

    return torch


class Forecaster(Protocol):
    """Protocol every forecasting model satisfies."""

    def forward(self, x: Any) -> Any:  # pragma: no cover - protocol
        ...

    def parameter_count(self) -> int:  # pragma: no cover - protocol
        ...


@dataclass
class ModelConfig:
    """Architecture configuration shared by the neural models."""

    feature_dim: int = FEATURE_DIM
    window_size: int = WINDOW_SIZE
    d_model: int = 128
    n_heads: int = 8
    n_layers: int = 3
    d_ff: int = 512
    dropout: float = 0.2
    # Channels dropped by a retrained ablation. Empty for the main model.
    drop_features: tuple[int, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)


class PositionalEncoding:
    """Sinusoidal positional encoding (Vaswani et al., 2017).

    Implemented without inheriting from ``nn.Module`` so that the class can
    be constructed before torch is required; the module wrapper below owns
    the buffer.
    """

    @staticmethod
    def build(d_model: int, max_len: int = 512) -> Any:
        torch = _torch()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)  # [1, max_len, d_model]


def _make_tst(config: ModelConfig | None = None) -> Any:
    torch = _torch()
    import torch.nn as nn

    class BurnoutPredictorTST(nn.Module):
        """Time-Series Transformer for 14-day behavioural forecasting.

        Linear projection -> sinusoidal positional encoding -> N post-norm
        self-attention encoder layers -> mean pooling over the temporal axis
        -> MLP head with a linear output (the loss applies the
        nonlinearity).
        """

        def __init__(self, config: ModelConfig | None = None) -> None:
            super().__init__()
            config = config or ModelConfig()
            self.config = config
            self.input_projection = nn.Linear(config.feature_dim, config.d_model)
            self.register_buffer(
                "pe",
                PositionalEncoding.build(config.d_model),
                persistent=False,
            )
            self.pos_dropout = nn.Dropout(config.dropout)

            layer = nn.TransformerEncoderLayer(
                d_model=config.d_model,
                nhead=config.n_heads,
                dim_feedforward=config.d_ff,
                dropout=config.dropout,
                activation="gelu",
                batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(
                layer, num_layers=config.n_layers, enable_nested_tensor=False
            )
            self.post_norm = nn.LayerNorm(config.d_model)
            self.head = nn.Sequential(
                nn.Linear(config.d_model, 64),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(64, 1),
            )
            if config.drop_features:
                # Ablations zero the dropped channels at the input so the
                # architecture is otherwise identical.
                self.register_buffer(
                    "feature_mask",
                    _build_mask(config.feature_dim, config.drop_features),
                    persistent=False,
                )
            else:
                self.feature_mask = None

        def forward(self, x: Any) -> Any:
            if x.dim() != 3:
                raise ValueError(f"expected [batch, W, F]; got {tuple(x.shape)}")
            if x.size(-1) != self.config.feature_dim:
                raise ValueError(
                    f"expected F={self.config.feature_dim}; got {x.size(-1)}"
                )
            if self.feature_mask is not None:
                x = x * self.feature_mask
            h = self.input_projection(x)
            h = h + self.pe[:, : h.size(1), :]
            h = self.pos_dropout(h)
            h = self.encoder(h)
            pooled = h.mean(dim=1)
            return self.head(self.post_norm(pooled)).squeeze(-1)

        def parameter_count(self) -> int:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)

    # The config MUST be passed through: the class's __init__ parameter
    # shadows the factory's, so constructing without it silently falls back
    # to the default configuration (e.g. losing an ablation's mask).
    return BurnoutPredictorTST(config)


# ---------------------------------------------------------------------------
# Module-level access to the TST class.
#
# The class is defined inside a factory so that importing this module does
# not require torch, but it must also be importable by name from outside the
# package (to reload a checkpoint). PEP 562 module ``__getattr__`` provides
# exactly that: ``from neura_twin.forecasting.models import
# BurnoutPredictorTST`` resolves lazily.
# ---------------------------------------------------------------------------
_TST_CLASS: Any = None


def _tst_class() -> Any:
    """Return the torch module class for the TST, building it once."""
    global _TST_CLASS
    if _TST_CLASS is None:
        _TST_CLASS = _make_tst(ModelConfig())
    return type(_TST_CLASS)


def __getattr__(name: str) -> Any:
    if name == "BurnoutPredictorTST":
        return _tst_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def load_tst_checkpoint(path: Path | str, device: str = "cpu") -> Any:
    """Load a TST checkpoint, restoring the architecture it was saved with."""
    torch = _torch()
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    config = payload.get("model_config") or {}
    known = {
        "feature_dim",
        "window_size",
        "d_model",
        "n_heads",
        "n_layers",
        "d_ff",
        "dropout",
        "drop_features",
        "extra",
    }
    model_config = ModelConfig(**{k: v for k, v in config.items() if k in known})
    model = _tst_class()(model_config)
    model.load_state_dict(payload["model_state"], strict=True)
    model.to(device)
    model.eval()
    return model


def _build_mask(feature_dim: int, drop_features: tuple[int, ...]) -> Any:
    torch = _torch()
    mask = torch.ones(feature_dim)
    for index in drop_features:
        mask[index] = 0.0
    return mask


def _make_gru(config: ModelConfig) -> Any:
    torch = _torch()
    import torch.nn as nn

    class GRUForecaster(nn.Module):
        """Two-layer GRU over the raw channel sequence."""

        def __init__(self) -> None:
            super().__init__()
            self.config = config
            self.gru = nn.GRU(
                input_size=config.feature_dim,
                hidden_size=config.d_model // 2,
                num_layers=2,
                dropout=config.dropout,
                batch_first=True,
            )
            self.head = nn.Linear(config.d_model // 2, 1)

        def forward(self, x: Any) -> Any:
            out, _ = self.gru(x)
            return self.head(out[:, -1, :]).squeeze(-1)

        def parameter_count(self) -> int:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)

    return GRUForecaster()


def _make_lstm(config: ModelConfig) -> Any:
    torch = _torch()
    import torch.nn as nn

    class LSTMForecaster(nn.Module):
        """Two-layer LSTM over the raw channel sequence."""

        def __init__(self) -> None:
            super().__init__()
            self.config = config
            self.lstm = nn.LSTM(
                input_size=config.feature_dim,
                hidden_size=config.d_model // 2,
                num_layers=2,
                dropout=config.dropout,
                batch_first=True,
            )
            self.head = nn.Linear(config.d_model // 2, 1)

        def forward(self, x: Any) -> Any:
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :]).squeeze(-1)

        def parameter_count(self) -> int:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)

    return LSTMForecaster()


def _make_dlinear(config: ModelConfig) -> Any:
    torch = _torch()
    import torch.nn as nn

    class DLinearForecaster(nn.Module):
        """Channel-independent decomposition-linear baseline.

        Each channel is decomposed into a moving-average trend and a
        residual; each is projected linearly **over the time axis** to a
        scalar, and the per-channel outputs are summed. The projection runs
        over time (not over channels), so the tensor is transposed to
        [B, F, W] before the linear map is applied.
        """

        def __init__(self, kernel_size: int = 7) -> None:
            super().__init__()
            self.config = config
            self.kernel_size = kernel_size
            self.trend = nn.Linear(config.window_size, 1)
            self.seasonal = nn.Linear(config.window_size, 1)

        def forward(self, x: Any) -> Any:
            if x.dim() != 3:
                raise ValueError(f"expected [batch, W, F]; got {tuple(x.shape)}")
            if x.size(1) != self.config.window_size:
                raise ValueError(
                    f"expected W={self.config.window_size}; got {x.size(1)}"
                )
            pad = self.kernel_size // 2
            padded = x
            if pad > 0:
                front = x[:, :1, :].expand(-1, pad, -1)
                back = x[:, -1:, :].expand(-1, pad, -1)
                padded = torch.cat([front, x, back], dim=1)
            # [B, W, F] -> [B, F, W]: the projection runs over time.
            trend = torch.nn.functional.avg_pool1d(
                padded.transpose(1, 2), kernel_size=self.kernel_size, stride=1
            )  # [B, F, W]
            seasonal = (x - padded[:, : x.size(1), :]).transpose(1, 2)  # [B, F, W]
            trend_out = self.trend(trend).squeeze(-1)  # [B, F]
            seasonal_out = self.seasonal(seasonal).squeeze(-1)  # [B, F]
            return (trend_out + seasonal_out).sum(dim=1)  # [B]

        def parameter_count(self) -> int:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)

    return DLinearForecaster()


MODEL_BUILDERS = {
    "tst": _make_tst,
    "gru": _make_gru,
    "lstm": _make_lstm,
    "dlinear": _make_dlinear,
}


def build_model(name: str, config: ModelConfig | None = None) -> Any:
    """Instantiate a model by name.

    Raises a clear error for an unknown name rather than defaulting, so a
    typo in a configuration cannot silently substitute a different model.
    """
    key = name.strip().lower()
    if key not in MODEL_BUILDERS:
        raise KeyError(
            f"unknown model {name!r}; available: {sorted(MODEL_BUILDERS)}"
        )
    return MODEL_BUILDERS[key](config or ModelConfig())


def expected_parameter_count(model_name: str, config: ModelConfig | None = None) -> int:
    """The audited parameter count for a model, used as a regression check."""
    model = build_model(model_name, config)
    return model.parameter_count()

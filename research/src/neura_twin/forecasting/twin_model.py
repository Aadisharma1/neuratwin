"""Digital-Twin forecaster: RevIN + a persistence-residual head.

Amendment v2 architecture for small-to-medium real longitudinal data:

* **Reversible Instance Normalisation (RevIN)** per window — each
  window's channel block is standardised by its OWN mean/std before the
  encoder, absorbing each participant's non-stationary baseline without
  leaking across participants.
* **Persistence-residual head** — the window's last observed target lag
  (y_{t-1}) rides a skip connection straight to the output: the network
  learns the *delta* over the persistence baseline. If the encoder
  outputs zero, the model degenerates exactly to persistence — the
  honest null the twin must beat.

Input contract: the flat channel-major window vector produced by
``data/twin_windows.py`` — [C*W channel values, C*W mask values, 3
target lags, C rolling means, C rolling stds] — reshaped internally to
a per-day sequence plus one summary step. Feature-block ablations are
applied on the suite side (zeroing flat entries); this module stays
layout-pure. The v1 architecture (``forecasting/models.py``) is
untouched for the cold-start comparison arm.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

FEATURE_DIM = 35
WINDOW_SIZE = 7


def _torch():
    import torch  # noqa: PLC0415 - optional at import time by design

    return torch


@dataclass
class TwinModelConfig:
    """Configuration for the twin forecaster."""

    feature_dim: int = FEATURE_DIM
    window_size: int = WINDOW_SIZE
    n_channels: int = 5  # channels per day in the flat vector
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 128
    dropout: float = 0.1
    revin: bool = True
    persistence_residual: bool = True
    # Flat feature index of the y_{t-1} anchor: after the channel block
    # (C*W) and the mask block (C*W).
    anchor_feature_index: int = 28


class RevIN:
    """Reversible instance normalisation over the window axis.

    Parameter-free (the non-learned variant of Kim et al., 2021): each
    window's features are standardised by that window's own statistics
    and the statistics are kept for the inverse.
    """

    def __init__(self, eps: float = 1e-5) -> None:
        self.eps = eps
        self._mean: Any = None
        self._std: Any = None

    def __call__(self, x: Any) -> Any:
        self._mean = x.mean(dim=1, keepdim=True)
        self._std = (x.var(dim=1, keepdim=True, unbiased=False) + self.eps) ** 0.5
        return (x - self._mean) / self._std

    def inverse(self, x: Any) -> Any:
        if self._mean is None:
            raise RuntimeError("RevIN.inverse called before __call__")
        return x * self._std + self._mean


class TwinTST:
    """The twin transformer. ``build()`` returns a real torch module."""

    def __init__(self, config: TwinModelConfig) -> None:
        self.config = config

    def build(self) -> Any:
        torch = _torch()
        nn = torch.nn
        cfg = self.config

        class _TwinNet(nn.Module):
            def __init__(inner):  # noqa: N805 - torch idiom
                super().__init__()
                inner.window = cfg.window_size
                inner.channels = cfg.n_channels
                inner.anchor_index = cfg.anchor_feature_index
                inner.residual = cfg.persistence_residual
                # Sequence: W per-day steps (channels+masks) + 1 summary
                # step (lags + rolling statistics).
                inner.step_features = 2 * cfg.n_channels + 3 + 2 * cfg.n_channels
                inner.revin = RevIN() if cfg.revin else None
                inner.input_proj = nn.Linear(
                    inner.step_features, cfg.d_model
                )
                inner.pos = nn.Parameter(
                    torch.zeros(1, cfg.window_size + 1, cfg.d_model)
                )
                layer = nn.TransformerEncoderLayer(
                    d_model=cfg.d_model,
                    nhead=cfg.n_heads,
                    dim_feedforward=cfg.d_ff,
                    dropout=cfg.dropout,
                    batch_first=True,
                    norm_first=True,
                )
                inner.encoder = nn.TransformerEncoder(
                    layer, num_layers=cfg.n_layers
                )
                inner.head = nn.Linear(cfg.d_model, 1)

            def _assemble(inner, x):  # noqa: N805
                batch = x.shape[0]
                channels, window = inner.channels, inner.window
                chan = (
                    x[:, : channels * window]
                    .view(batch, channels, window)
                    .transpose(1, 2)
                )  # [B, W, C]
                masks = (
                    x[:, channels * window : 2 * channels * window]
                    .view(batch, channels, window)
                    .transpose(1, 2)
                )  # [B, W, C]
                extra = x[:, 2 * channels * window :].unsqueeze(1)  # [B, 1, 3+2C]
                if inner.revin is not None:
                    chan = inner.revin(chan)
                steps = x.new_zeros(batch, window + 1, inner.step_features)
                steps[:, :window, :channels] = chan
                steps[:, :window, channels : 2 * channels] = masks
                steps[:, window:, 2 * channels :] = extra
                return steps

            def forward(inner, x):  # noqa: N805
                torch = _torch()
                anchor = None
                if inner.residual:
                    anchor = x[:, inner.anchor_index].unsqueeze(-1)
                steps = inner._assemble(x)
                h = inner.encoder(inner.input_proj(steps) + inner.pos)
                delta = inner.head(h[:, -1, :])
                out = delta if anchor is None else anchor + delta
                return out.squeeze(-1)

            def parameter_count(inner):  # noqa: N805
                return sum(p.numel() for p in inner.parameters())

        return _TwinNet()


def build_twin_model(config: TwinModelConfig | None = None) -> Any:
    """Construct the twin model's torch module."""
    return TwinTST(config or TwinModelConfig()).build()

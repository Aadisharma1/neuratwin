"""Engine I: forecasting models, baselines, training, evaluation, uncertainty.

``torch`` is imported lazily by the modules themselves, so importing this
package does not require a GPU or a CUDA build.
"""

from __future__ import annotations

__all__ = ["baselines", "evaluate", "losses", "models", "train", "uncertainty"]

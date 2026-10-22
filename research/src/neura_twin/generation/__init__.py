"""Engine II: conditional generation.

The optional ``transformers``/``peft``/``bitsandbytes`` stack is imported
lazily. Without it, :mod:`neura_twin.generation.model` exposes a mock
backend for interface tests, and the mock is always tagged so it can never
be reported as a trained model.
"""

from __future__ import annotations

__all__ = ["dataset", "evaluate", "model", "safety"]

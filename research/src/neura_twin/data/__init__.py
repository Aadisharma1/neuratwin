"""Data layer: schema, causal preprocessing, windowing, splitting, auditing.

This layer is importable with numpy only; torch is required solely by the
modelling code.
"""

from __future__ import annotations

__all__ = ["audit", "preprocessing", "schema", "splits", "windows"]

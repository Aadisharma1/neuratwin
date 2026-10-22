"""Neura Twin Research.

A research rebuild of the dual-engine digital twin concept. The package is
deliberately importable without optional dependencies:

* ``torch`` is required only for the modelling and training modules, which
  import it lazily so that the data layer, audits, and statistical tooling
  work in a minimal environment.
* ``transformers`` / ``peft`` / ``bitsandbytes`` are required only for
  Engine II. When absent, :mod:`neura_twin.generation.model` exposes a
  documented mock interface for interface-level tests. A mock is never
  reported as a trained model.

The scientific posture of this codebase is recorded in ``docs/``: see
``docs/SCIENTIFIC_AUDIT.md`` for the target-validity findings and
``docs/CLAIMS_LEDGER.md`` for the status of every inherited claim.
"""

from __future__ import annotations

__version__ = "0.1.0"
__all__ = ["__version__"]

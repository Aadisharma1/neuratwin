"""Test package marker.

Its presence makes pytest treat the ``tests`` directory as a package, so
``from tests.conftest import ...`` resolves and the project root is placed
on ``sys.path`` automatically.
"""

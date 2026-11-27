"""SuperADD GUI — application package.

Eager-imports ``torch`` *before* any PyQt5 module can grab the DLL search
path. See ``src._bootstrap`` for the Windows WinError 1114 rationale.
"""
from src import _bootstrap  # noqa: F401  (must be the first import)

__all__ = ["_bootstrap"]

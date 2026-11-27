"""Eager-import ``torch`` before any PyQt5 module can load.

Why this module exists
----------------------
On Windows, importing ``PyQt5`` *before* ``torch`` breaks the GPU runtime.
PyQt5 prepends its Qt5 DLL directory to ``PATH`` and pre-loads the MSVC++
runtime DLLs, which collide with torch's ``c10.dll`` loader. The failure
surfaces as::

    OSError: [WinError 1114] DLL initialization routine failed.
    Error loading ".../torch/lib/c10.dll" or one of its dependencies.

Importing ``torch`` first lets its DLL dependencies resolve against the
original ``PATH`` before Qt mutates it, which avoids the clash entirely.

This mirrors the fix already proven in the sibling ``autolabel-dock`` project
(``src/_bootstrap.py``). The import is *eager* and *side-effect only* — the
module exposes no API.

Note: this must run before ``QApplication`` is constructed, and before any
``from PyQt5...`` import anywhere in the process. ``src/__init__.py``
re-imports this module so that ``import src.<anything>`` is safe too.
"""

# ruff: noqa: F401  (side-effect import — the whole point of this module)

try:
    import torch  # noqa: F401
except Exception as exc:  # pragma: no cover - torch is a hard dependency
    # A missing/broken torch must not silently disappear: the app would fail
    # later with a far more confusing error. Log-free raise keeps the trace
    # pointing at the real cause.
    raise ImportError(
        "SuperADD GUI requires PyTorch. Install the CUDA build matching your "
        "GPU before launching. Original error: " + repr(exc)
    ) from exc

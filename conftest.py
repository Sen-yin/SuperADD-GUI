"""Root pytest configuration.

The import order here is load-bearing. ``pytest-qt`` imports PyQt5 during
plugin initialisation, and on Windows PyQt5 prepends its Qt5 DLL directory
to ``PATH`` and pre-loads the MSVC++ runtime DLLs. When torch is imported
*after* that, its ``c10.dll`` loader fails with::

    OSError: [WinError 1114] DLL initialization routine failed

Importing torch first — before any Qt module can be loaded — makes the
conflict impossible. ``src/_bootstrap.py`` does the same thing for the
application entry point; this file is the test-suite equivalent.
"""
import os
import sys

import torch  # noqa: F401  (eager side-effect import — see the note above)

# Make the repository root importable so `import src...` works from pytest
# regardless of the invocation directory.
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# The UI tests need a QApplication; the offscreen platform plugin keeps
# them headless (no display server required).
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

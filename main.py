"""SuperADD GUI — entry point.

Usage::

    python main.py

IMPORTANT: ``torch`` MUST be imported before PyQt5 on Windows. PyQt5 prepends
its Qt5 DLL directory to ``PATH`` and pre-loads the MSVC++ runtime DLLs,
which collide with torch's ``c10.dll`` loader and produce::

    OSError: [WinError 1114] DLL initialization routine failed.

See ``src/_bootstrap.py`` for the full rationale.
"""

import sys

# The torch import must happen before any PyQt5 import — see the note above.
import torch  # noqa: F401  (eager side-effect import)

from PyQt5.QtWidgets import QApplication

from src.app import MainWindow
from src.ui.theme import apply_theme
from src.utils.logging_config import setup_logging


def main() -> int:
    """Launch the application."""
    setup_logging()

    app = QApplication(sys.argv)
    app.setApplicationName("SuperADD")
    app.setApplicationDisplayName("SuperADD · 工业异常检测平台")
    apply_theme(app)

    window = MainWindow()
    window.show()

    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())

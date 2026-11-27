"""Centralized logging configuration for the SuperADD GUI.

Mirrors the convention established in the sibling ``autolabel-dock`` project:
a rotating file handler at DEBUG level plus a console handler at INFO level,
both UTF-8 so Chinese dataset/folder names render correctly in modern Windows
terminals.

Log location: ``~/.superadd/logs/superadd.log``.
"""

from __future__ import annotations

import contextlib
import logging
import logging.handlers
import sys
from pathlib import Path

_configured = False

LOG_DIR = Path.home() / ".superadd" / "logs"
LOG_FILE = LOG_DIR / "superadd.log"


def setup_logging(log_dir: Path | None = None) -> None:
    """Configure application-wide logging with console and rotating file handlers.

    Safe to call more than once — subsequent calls are no-ops.

    Args:
        log_dir: Directory for log files. Defaults to ``~/.superadd/logs/``.
    """
    global _configured
    if _configured:
        return

    if log_dir is None:
        log_dir = LOG_DIR
    log_dir.mkdir(parents=True, exist_ok=True)

    fmt = "[%(asctime)s] [%(levelname)-5s] [%(name)s] %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"
    formatter = logging.Formatter(fmt, datefmt=datefmt)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    # Force UTF-8 on Windows so Chinese project/directory names render
    # correctly in modern terminals instead of raising UnicodeEncodeError.
    # ``reconfigure`` does not exist before Python 3.7 and is not
    # implemented on every stream, hence the broad suppression.
    with contextlib.suppress(AttributeError, OSError):
        sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")

    console = logging.StreamHandler(sys.stderr)
    console.setLevel(logging.INFO)
    console.setFormatter(formatter)
    root.addHandler(console)

    file_handler = logging.handlers.RotatingFileHandler(
        LOG_FILE, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    # Suppress noisy third-party loggers.
    logging.getLogger("PIL").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)

    _configured = True

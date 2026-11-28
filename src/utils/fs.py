"""Filesystem helpers — Qt-free.

Small, focused path utilities shared by the core, engine and controller
layers. Nothing here imports PyQt5: the domain layer must stay headless so
it can be tested without a display.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

#: Image extensions accepted when scanning user data folders.
IMAGE_EXTENSIONS = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
)


def ensure_dir(path: Path | str) -> Path:
    """Create a directory (and parents) and return it."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_json(path: Path | str) -> Any | None:
    """Read JSON, returning ``None`` when the file is missing or corrupt.

    Tolerant by design: a corrupt registry must not stop the app from
    starting — it simply means the registry gets rebuilt from scratch.
    """
    p = Path(path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def write_json(path: Path | str, data: Any) -> None:
    """Write JSON with UTF-8 encoding and stable, diff-friendly formatting.

    The write is atomic: the data goes to a temporary file next to the
    target and the temporary file is then renamed over it. A crash or a
    full disk during the write therefore leaves the previous file intact
    instead of truncating it — which matters for the config file, where
    a truncated file means the user's settings are lost.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=2, ensure_ascii=False)

    tmp = p.with_name(f"{p.name}.tmp")
    try:
        tmp.write_text(payload, encoding="utf-8")
        # ``os.replace`` is atomic on Windows and on POSIX, and it
        # overwrites an existing target.
        os.replace(tmp, p)
    except OSError:
        # Leave the original file alone if the write could not be
        # completed — a half-written config is worse than a stale one.
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def iter_images(folder: Path | str, recursive: bool = False) -> Iterator[Path]:
    """Yield image files in ``folder``, sorted for deterministic ordering.

    Args:
        folder: Directory to scan. Missing directories yield nothing.
        recursive: Walk sub-directories as well.
    """
    root = Path(folder)
    if not root.is_dir():
        return
    entries = root.rglob("*") if recursive else root.iterdir()
    for p in sorted(entries):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            yield p


def count_images(folder: Path | str, recursive: bool = True) -> int:
    """Count image files under ``folder``."""
    return sum(1 for _ in iter_images(folder, recursive=recursive))


def dir_size(path: Path | str) -> int:
    """Total size in bytes of every file under ``path``."""
    root = Path(path)
    if not root.exists():
        return 0
    if root.is_file():
        return root.stat().st_size
    return sum(f.stat().st_size for f in root.rglob("*") if f.is_file())


def human_size(num_bytes: int) -> str:
    """Format a byte count for display (e.g. ``1.4 GB``)."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.1f} TB"


def unique_path(path: Path | str) -> Path:
    """Return ``path`` or the first ``name (n).ext`` variant that is free."""
    p = Path(path)
    if not p.exists():
        return p
    stem, suffix, parent = p.stem, p.suffix, p.parent
    for n in range(1, 1000):
        candidate = parent / f"{stem} ({n}){suffix}"
        if not candidate.exists():
            return candidate
    return parent / f"{stem} ({os.getpid()}){suffix}"


def safe_rmtree(path: Path | str) -> bool:
    """Delete a directory tree, tolerating a missing target.

    Returns ``True`` when the tree is gone afterwards.
    """
    p = Path(path)
    if not p.exists():
        return True
    try:
        shutil.rmtree(p)
    except OSError:
        return False
    return True

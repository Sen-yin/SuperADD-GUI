"""Model run naming — Qt-free.

A trained model has to be identifiable at a glance. The user trains
several versions of the same model over a day and needs to tell them
apart: *which one is the newest*, *which one did I retrain after fixing
the data*.

Two things carry that information:

* the **folder name** under ``<project>/models/`` — so the models are
  distinguishable straight in the file manager;
* the **display name** in the model list — so they are distinguishable in
  the app.

Both use the same shape::

    <dataset>_<YYYYMMDD-HHMMSS>_<short-id>
    连接法兰模型_20261127-081530_a1b2c3

The dataset prefix keeps models from different datasets apart when several
projects share a folder, the timestamp says *when*, and the short id keeps
two runs in the same second apart.

The timestamp is deliberately *not* the only differentiator: a user can
train twice within one second on a fast machine, and the id breaks the tie.

Existing models keep their random-hex folder names — the name is only
applied to new runs, so renaming nothing that is already on disk.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime
from pathlib import Path

#: The timestamp format used in run folders: ``20261127-081530``.
TIMESTAMP_FORMAT = "%Y%m%d-%H%M%S"

#: Matches the timestamp part of a run folder name.
TIMESTAMP_PATTERN = re.compile(r"(\d{8}-\d{6})")


def make_run_id(dataset_dir: str | Path | None = "", now: datetime | None = None) -> str:
    """Build a unique, human-readable run folder name.

    Args:
        dataset_dir: The dataset the model is trained on. Only its folder
            name is used, as a prefix.
        now: The timestamp to use. Defaults to the current time — pass it
            explicitly in tests.

    Returns:
        The run id, e.g. ``连接法兰模型_20261127-081530_a1b2c3``.
    """
    stamp = (now or datetime.now()).strftime(TIMESTAMP_FORMAT)
    prefix = _safe_prefix(dataset_dir)
    suffix = _short_suffix()
    if prefix:
        return f"{prefix}_{stamp}_{suffix}"
    return f"{stamp}_{suffix}"


def make_display_name(
    dataset_dir: str | Path | None = "",
    now: datetime | None = None,
    image_count: int = 0,
) -> str:
    """Build the name shown in the model list.

    Args:
        dataset_dir: The dataset the model is trained on.
        now: The timestamp to use. Defaults to the current time.
        image_count: How many training images the model was built from.

    Returns:
        The display name, e.g. ``连接法兰模型 2026-11-27 08:15:30 (182 张)``.
    """
    stamp = (now or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
    prefix = _safe_prefix(dataset_dir) or "模型"
    if image_count:
        return f"{prefix} {stamp} ({image_count} 张)"
    return f"{prefix} {stamp}"


def extract_timestamp(run_id: str) -> str:
    """Pull the timestamp out of a run id.

    Args:
        run_id: The run folder name.

    Returns:
        The timestamp in ``YYYY-MM-DD HH:MM:SS`` form, or an empty string
        when the run id carries no timestamp (an older random-hex one).
    """
    match = TIMESTAMP_PATTERN.search(run_id or "")
    if not match:
        return ""
    try:
        parsed = datetime.strptime(match.group(1), TIMESTAMP_FORMAT)
    except ValueError:
        return ""
    return parsed.strftime("%Y-%m-%d %H:%M:%S")


def is_timestamped(run_id: str) -> bool:
    """Whether a run id carries a timestamp.

    Older models used random hex ids; they have no timestamp and the UI
    falls back to the registry's ``trained_at``.
    """
    return bool(TIMESTAMP_PATTERN.search(run_id or ""))


def default_adopted_name(run_id: str) -> str:
    """Build a display name for a model folder found on disk.

    A timestamped folder yields a dated name. An older random-hex folder
    has no date to recover, so the folder name is used as-is.

    Args:
        run_id: The model folder's name.

    Returns:
        The display name.
    """
    stamp = extract_timestamp(run_id)
    if not stamp:
        return run_id

    # Drop the timestamp and the short id from the folder name, keeping the
    # dataset prefix the folder was built from.
    prefix = TIMESTAMP_PATTERN.sub("", run_id)
    prefix = prefix.replace("_", " ").strip(" -")
    if not prefix:
        return f"模型 {stamp}"
    return f"{prefix} {stamp}"


def _safe_prefix(dataset_dir: str | Path | None) -> str:
    """The dataset's folder name, cleaned up for use in a file name."""
    if not dataset_dir:
        return ""
    name = Path(dataset_dir).name or ""
    # Windows forbids these characters in a file name.
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
    return cleaned[:60]


def _short_suffix() -> str:
    """A short random suffix, so two runs in the same second differ."""
    return uuid.uuid4().hex[:6]

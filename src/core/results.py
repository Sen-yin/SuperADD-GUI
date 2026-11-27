"""Persisting detection results — Qt-free.

The GUI's test bench produces one :class:`DetectionResult` per tested image.
Those results are the evidence of a run, so they are written to disk next to
the project instead of living only in the panel:

    <project>/results/
        latest/
            summary.json           # every result of the session
            images/
                <name>.png         # the annotated overlay
                <name>.json        # the raw numbers for that image

The overlay image is the important artifact: it is what a person actually
wants to look at afterwards, and it is what "show me where the defect is"
means in practice.
"""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime
from pathlib import Path

from src.core.types import DetectionResult
from src.utils.fs import write_json

logger = logging.getLogger(__name__)

#: Name of the folder results are written into, under ``<project>/results/``.
RESULTS_SUBDIR = "latest"


def results_dir(project_dir: Path | str) -> Path:
    """The folder results for a project are written to."""
    return Path(project_dir) / "results" / RESULTS_SUBDIR


def save_result(
    result: DetectionResult,
    project_dir: Path | str,
    overlay: bytes | None = None,
) -> Path:
    """Write one detection result to the project's results folder.

    Args:
        result: The detection result to persist.
        project_dir: The project root.
        overlay: Optional PNG bytes of the annotated image. When given, the
            overlay is written next to the JSON so the user can see the
            defect without re-running the model.

    Returns:
        The directory the result was written to.
    """
    out = results_dir(project_dir)
    images_dir = out / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    stem = _unique_stem(result.image_path)

    write_json(images_dir / f"{stem}.json", result.to_dict())

    if overlay is not None:
        (images_dir / f"{stem}.png").write_bytes(overlay)

    return out


def save_session(
    results: list[DetectionResult],
    project_dir: Path | str,
    model_run_id: str = "",
    model_name: str = "",
    threshold: float | None = None,
) -> Path:
    """Write every result of a test session, plus a summary.

    Args:
        results: The results of the session.
        project_dir: The project root.
        model_run_id: The ``run_id`` of the model that produced them.
        model_name: The model's display name.
        threshold: The threshold in effect.

    Returns:
        The directory the session was written to.
    """
    out = results_dir(project_dir)
    out.mkdir(parents=True, exist_ok=True)

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model_run_id": model_run_id,
        "model_name": model_name,
        "threshold": threshold,
        "image_count": len(results),
        "anomalous_count": sum(1 for r in results if r.is_anomalous),
        "results": [r.to_dict() for r in results],
    }
    write_json(out / "summary.json", payload)

    # Keep the individual per-image files in step with the summary.
    images_dir = out / "images"
    for result in results:
        stem = _unique_stem(result.image_path)
        write_json(images_dir / f"{stem}.json", result.to_dict())

    logger.info("Saved %d detection results to %s", len(results), out)
    return out


def _unique_stem(image_path: str) -> str:
    """A file stem for a result, unique across different folders.

    Two images with the same name in different folders would otherwise
    overwrite each other. The suffix is derived from the parent folder so
    the same image always maps to the same file — Python's built-in
    ``hash()`` is randomized per process and cannot be used here.
    """
    path = Path(image_path)
    stem = path.stem or "image"

    digest = hashlib.md5(str(path.parent).encode("utf-8")).hexdigest()
    return f"{stem}_{digest[:5]}"

"""Registry of trained anomaly models — Qt-free.

Mirrors the ``ModelRegistry`` pattern from the sibling ``autolabel-dock``
project: a JSON file listing every trained run with its hyper-parameters and
metrics, so the UI can show run history and load any previous model.

Each registered model points at a directory containing the SuperADD artifacts:

    <project>/models/<run_id>/
        model.json      # SuperADD constructor + trained configuration
        model.npz       # prototype embeddings
        meta.json       # run metadata (hyper-parameters, dataset, metrics)
"""

from __future__ import annotations

import logging
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from src.core.model_naming import default_adopted_name
from src.utils.fs import read_json, write_json

logger = logging.getLogger(__name__)


def _has_timestamp(text: str) -> bool:
    """Whether a display name already carries a date.

    A name built by :func:`~src.core.model_naming.make_display_name` looks
    like ``连接法兰模型 2026-11-27 08:15:30`` — appending the time again
    would repeat it.
    """
    return bool(re.search(r"\d{4}-\d{2}-\d{2}", text or ""))


@dataclass
class ModelInfo:
    """Metadata for one trained anomaly model.

    Attributes:
        run_id: Unique identifier, also the subfolder name under
            ``<project>/models/``.
        name: Human-readable display name.
        dataset_dir: The dataset folder the model was trained on.
        train_image_count: Number of normal images used for training.
        val_image_count: Number of images used for threshold calibration.
        anomaly_image_count: Number of known-defective images available
            for scoring the model.
        threshold: The auto-detected detection threshold.
        params: The SuperADD constructor hyper-parameters.
        metrics: Evaluation metrics (AUROC, TPR, FPR, ...).
        trained_at: ISO timestamp of when training finished.
    """

    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    name: str = ""
    dataset_dir: str = ""
    train_image_count: int = 0
    val_image_count: int = 0
    anomaly_image_count: int = 0
    threshold: float = 0.0
    params: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    trained_at: str = field(
        default_factory=lambda: datetime.now().isoformat(timespec="seconds")
    )

    @property
    def display_name(self) -> str:
        """The name to show in the model lists.

        Models trained after the naming feature arrived already carry a
        timestamp in their name. Older ones do not, so the time is taken
        from ``trained_at`` and appended — the user must be able to tell
        the versions apart either way.
        """
        base = self.name or self.run_id
        if _has_timestamp(base):
            return base

        stamp = self.timestamp_label()
        if not stamp:
            return base
        return f"{base} · {stamp}"

    def timestamp_label(self) -> str:
        """The model's time, as a short human-readable stamp.

        Returns:
            The timestamp in ``YYYY-MM-DD HH:MM`` form, or an empty string.
        """
        from src.core.model_naming import extract_timestamp

        stamp = extract_timestamp(self.run_id)
        if stamp:
            return stamp[:16]
        # Fall back to the registry's own timestamp for older models.
        if self.trained_at:
            return self.trained_at.replace("T", " ")[:16]
        return ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ModelInfo":
        known = {f for f in cls.__dataclass_fields__}
        payload = {k: v for k, v in d.items() if k in known}
        params = payload.get("params")
        metrics = payload.get("metrics")
        payload["params"] = params if isinstance(params, dict) else {}
        payload["metrics"] = metrics if isinstance(metrics, dict) else {}
        return cls(**payload)


class ModelRegistry:
    """Manages the model registry (``<project>/models/registry.json``)."""

    def __init__(self, models_dir: Path | str):
        self.models_dir = Path(models_dir)
        self._models: list[ModelInfo] = []

    @property
    def registry_path(self) -> Path:
        return self.models_dir / "registry.json"

    def load(self) -> None:
        """Load the registry from disk. A corrupt file yields an empty registry."""
        data = read_json(self.registry_path)
        if not isinstance(data, dict):
            self._models = []
            return
        raw_models = data.get("models", [])
        models: list[ModelInfo] = []
        if isinstance(raw_models, list):
            for entry in raw_models:
                if isinstance(entry, dict):
                    try:
                        models.append(ModelInfo.from_dict(entry))
                    except TypeError:
                        logger.warning("Skipping malformed registry entry")
        self._models = models
        # Newest first — the model the user most likely wants is the one
        # they just trained.
        self._models.sort(key=lambda m: m.trained_at or "", reverse=True)
        logger.info("Registry loaded: %d models from %s", len(self._models), self.registry_path)

    def save(self) -> None:
        """Persist the registry to disk."""
        self.models_dir.mkdir(parents=True, exist_ok=True)
        write_json(
            self.registry_path,
            {"models": [m.to_dict() for m in self._models]},
        )

    @property
    def models(self) -> list[ModelInfo]:
        return list(self._models)

    def add(self, info: ModelInfo) -> None:
        """Register a model, replacing any existing entry with the same id."""
        self._models = [m for m in self._models if m.run_id != info.run_id]
        self._models.insert(0, info)
        self.save()

    def get(self, run_id: str) -> ModelInfo | None:
        for m in self._models:
            if m.run_id == run_id:
                return m
        return None

    def remove(self, run_id: str) -> bool:
        """Remove a model from the registry. Returns whether anything was removed."""
        before = len(self._models)
        self._models = [m for m in self._models if m.run_id != run_id]
        if len(self._models) != before:
            self.save()
            return True
        return False

    def model_dir(self, run_id: str) -> Path:
        """Directory holding one model's artifacts."""
        return self.models_dir / run_id

    def discover_unregistered(self) -> list[Path]:
        """Find model folders on disk that the registry does not know about.

        A model can end up on disk without a registry entry — for example
        when training was interrupted between writing the artifacts and
        registering the run, or when the registry file was lost. Those
        models are perfectly usable; they are just not listed. This finds
        them so the UI can offer to adopt them.

        Returns:
            The artifact directories, newest first.
        """
        if not self.models_dir.is_dir():
            return []

        known = {m.run_id for m in self._models}
        found: list[Path] = []

        for entry in self.models_dir.iterdir():
            if not entry.is_dir() or entry.name in known:
                continue
            stem = entry / "model"
            if not stem.with_suffix(".json").exists():
                continue
            if not stem.with_suffix(".npz").exists():
                continue
            found.append(entry)

        # Newest first — the most recent model is the one the user most
        # likely wants.
        found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return found

    def adopt(self, model_dir: Path | str, name: str = "") -> ModelInfo:
        """Register a model folder found on disk.

        The artifacts stay where they are; only the registry entry is
        created, pointing at the existing folder.

        Args:
            model_dir: The folder holding ``model.json`` and ``model.npz``.
            name: A display name. Defaults to a name derived from the
                folder — a timestamped folder yields a dated name, an
                older random-hex folder yields the folder name.

        Returns:
            The newly registered :class:`ModelInfo`.
        """
        directory = Path(model_dir)
        run_id = directory.name
        threshold = 0.0

        # Read the threshold from the model's own config when possible.
        meta = directory / "model.json"
        if meta.exists():
            from src.utils.fs import read_json

            data = read_json(meta)
            if isinstance(data, dict):
                trained = data.get("trained")
                if isinstance(trained, dict):
                    value = trained.get("threshold")
                    if isinstance(value, (int, float)):
                        threshold = float(value)

        info = ModelInfo(
            run_id=run_id,
            name=name or default_adopted_name(run_id),
            threshold=threshold,
        )
        self.add(info)
        logger.info("Adopted unregistered model: %s", run_id)
        return info

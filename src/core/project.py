"""Project management — Qt-free.

A SuperADD GUI "project" is a directory holding one dataset's models and
detection results:

    my_project/
        project.json          # project configuration
        models/
            registry.json     # trained model history
            <run_id>/         # model.json + model.npz + meta.json
        results/
            <run_id>/
                summary.json  # per-image scores
                detections/   # per-image region geometry
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from src.core.dataset import DatasetLayout
from src.core.model_registry import ModelRegistry
from src.utils.fs import write_json

logger = logging.getLogger(__name__)

PROJECT_FILE = "project.json"


@dataclass
class ProjectConfig:
    """Project configuration stored in ``project.json``."""

    name: str = ""
    dataset_dir: str = ""
    created_at: str = ""
    version: str = "1.0"
    default_model: str = ""
    detection_threshold: float | None = None
    heatmap_opacity: float = 0.55

    # What the dataset looked like when the project was created. Recorded
    # so the project can be reopened without rescanning the images.
    dataset_summary: str = ""
    dataset_mode: str = ""
    train_image_count: int = 0
    val_image_count: int = 0
    anomaly_image_count: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> ProjectConfig:
        known = set(cls.__dataclass_fields__)
        payload = {k: v for k, v in d.items() if k in known}
        threshold = payload.get("detection_threshold")
        if not isinstance(threshold, (int, float)) or isinstance(threshold, bool):
            payload["detection_threshold"] = None

        # The counts must be numbers — a hand-edited file must not crash
        # the app on startup.
        for key in ("train_image_count", "val_image_count", "anomaly_image_count"):
            value = payload.get(key, 0)
            if not isinstance(value, int) or isinstance(value, bool):
                payload[key] = 0

        for key in ("dataset_summary", "dataset_mode"):
            value = payload.get(key, "")
            payload[key] = value if isinstance(value, str) else ""

        return cls(**payload)


class ProjectManager:
    """Owns a project directory and its configuration."""

    def __init__(self, project_dir: Path | str):
        self.project_dir = Path(project_dir)
        self.config = ProjectConfig()

    # ── Paths ────────────────────────────────────────────────────────────
    @property
    def config_path(self) -> Path:
        return self.project_dir / PROJECT_FILE

    @property
    def models_dir(self) -> Path:
        return self.project_dir / "models"

    @property
    def results_dir(self) -> Path:
        return self.project_dir / "results"

    def result_dir(self, run_id: str) -> Path:
        return self.results_dir / run_id

    # ── Lifecycle ────────────────────────────────────────────────────────
    @classmethod
    def create(
        cls,
        project_dir: Path | str,
        name: str,
        dataset_dir: str,
        layout: DatasetLayout | None = None,
    ) -> ProjectManager:
        """Create a new project directory and write its configuration.

        Everything the application needs is generated here, so the user
        never has to create folders or files by hand:

            <project>/
                project.json       # project configuration
                models/
                    registry.json  # the (empty) model registry
                results/
                    latest/        # where test results are written

        Args:
            project_dir: Where the project lives.
            name: The project's display name.
            dataset_dir: The folder holding the training images.
            layout: The dataset layout, when it is already known. It is
                recorded in the configuration so the project can be
                reopened without rescanning.

        Returns:
            The newly created :class:`ProjectManager`.
        """
        pm = cls(project_dir)
        pm.project_dir.mkdir(parents=True, exist_ok=True)
        pm.models_dir.mkdir(parents=True, exist_ok=True)
        pm.results_dir.mkdir(parents=True, exist_ok=True)
        (pm.results_dir / "latest").mkdir(parents=True, exist_ok=True)

        pm.config = ProjectConfig(
            name=name,
            dataset_dir=dataset_dir,
            created_at=datetime.now().isoformat(timespec="seconds"),
        )
        if layout is not None:
            pm.config.dataset_summary = layout.summary()
            pm.config.dataset_mode = layout.mode
            pm.config.train_image_count = len(layout.train_images)
            pm.config.val_image_count = len(layout.val_images)
            pm.config.anomaly_image_count = len(layout.anomaly_images)

        pm.save()

        # Write the registry straight away, so the project is complete on
        # disk the moment it is created.
        ModelRegistry(pm.models_dir).save()

        logger.info("Project created: %s (%s)", pm.project_dir, name)
        return pm

    @classmethod
    def open(cls, project_dir: Path | str) -> ProjectManager:
        """Open an existing project. Raises ``FileNotFoundError`` if invalid."""
        pm = cls(project_dir)
        if not pm.config_path.exists():
            raise FileNotFoundError(f"不是有效的项目目录（缺少 {PROJECT_FILE}）: {pm.project_dir}")

        from src.utils.fs import read_json

        data = read_json(pm.config_path)
        if not isinstance(data, dict):
            # A corrupt config file is bad *content*, not a wrong type
            # argument — ``TypeError`` would send the caller looking for a
            # programming mistake that is not there.
            raise ValueError(
                f"项目配置损坏: {pm.config_path}"
            )
        pm.config = ProjectConfig.from_dict(data)
        pm.models_dir.mkdir(parents=True, exist_ok=True)
        pm.results_dir.mkdir(parents=True, exist_ok=True)
        return pm

    def save(self) -> None:
        """Write the project configuration to disk."""
        self.project_dir.mkdir(parents=True, exist_ok=True)
        write_json(self.config_path, self.config.to_dict())

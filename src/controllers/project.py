"""Project controller — creating, opening and closing projects."""

from __future__ import annotations

import logging
from pathlib import Path

from src.core.dataset import MIN_SIDE, DatasetLayout, discover_dataset, validate_images
from src.core.model_registry import ModelRegistry
from src.core.project import ProjectManager

logger = logging.getLogger(__name__)


class ProjectController:
    """Owns the currently open project and its dataset layout."""

    def __init__(self):
        self._project: ProjectManager | None = None
        self._layout: DatasetLayout | None = None
        self._registry: ModelRegistry | None = None

    @property
    def project(self) -> ProjectManager | None:
        return self._project

    @property
    def layout(self) -> DatasetLayout | None:
        return self._layout

    @property
    def registry(self) -> ModelRegistry | None:
        return self._registry

    # ── Lifecycle ────────────────────────────────────────────────────────
    def create(self, project_dir: Path | str, name: str, dataset_dir: Path | str) -> ProjectManager:
        """Create a new project and scan its dataset.

        The dataset is scanned *before* the project is written, so the
        configuration can record what the data looks like — the user sees
        the image counts immediately, without waiting for a rescan.
        """
        layout = self._scan(dataset_dir)
        project = ProjectManager.create(
            project_dir, name, str(dataset_dir), layout=layout
        )
        self._project = project
        self._registry = ModelRegistry(project.models_dir)
        self._registry.load()
        self._layout = layout
        logger.info("Project created: %s", project.project_dir)
        return project

    @staticmethod
    def _scan(dataset_dir: Path | str) -> DatasetLayout | None:
        """Scan a dataset folder, tolerating an unset path.

        An empty dataset directory means "no dataset yet" — scanning it
        would walk the current working directory, which is never intended.
        """
        if not str(dataset_dir):
            return None

        layout = discover_dataset(dataset_dir)
        valid, warnings = validate_images(layout.train_images, MIN_SIDE)
        layout.train_images = valid
        layout.warnings.extend(warnings)

        valid_val, val_warnings = validate_images(layout.val_images, MIN_SIDE)
        layout.val_images = valid_val
        layout.warnings.extend(val_warnings)
        return layout

    def open(self, project_dir: Path | str) -> ProjectManager:
        """Open an existing project and rescan its dataset."""
        project = ProjectManager.open(project_dir)
        self._project = project
        self._registry = ModelRegistry(project.models_dir)
        self._registry.load()
        self.refresh_layout()
        logger.info("Project opened: %s", project.project_dir)
        return project

    def close(self) -> None:
        """Close the current project."""
        self._project = None
        self._layout = None
        self._registry = None

    def refresh_layout(self) -> DatasetLayout | None:
        """Rescan the project's dataset folder.

        Returns:
            The refreshed layout, or ``None`` if no project is open.
        """
        if self._project is None:
            return None

        dataset_dir = self._project.config.dataset_dir
        if not dataset_dir:
            self._layout = None
            return None

        layout = discover_dataset(dataset_dir)

        # Filter out images too small for the patch execution, so the user
        # finds out now rather than as a cryptic assertion error mid-training.
        valid, warnings = validate_images(layout.train_images, MIN_SIDE)
        layout.train_images = valid
        layout.warnings.extend(warnings)

        valid_val, val_warnings = validate_images(layout.val_images, MIN_SIDE)
        layout.val_images = valid_val
        layout.warnings.extend(val_warnings)

        self._layout = layout
        logger.info("Dataset layout: %s", layout.summary())
        return layout

    # ── Derived views of the data ────────────────────────────────────────
    def training_images(self) -> list[Path]:
        """The images used to build the memory bank."""
        return list(self._layout.train_images) if self._layout else []

    def holdout_images(self) -> list[Path]:
        """The held-out images used to calibrate and evaluate the threshold."""
        return list(self._layout.val_images) if self._layout else []

    def anomaly_images(self) -> list[Path]:
        """The images known to be defective."""
        return list(self._layout.anomaly_images) if self._layout else []

    def normal_paths(self) -> set[str]:
        """Paths of images known to be normal (the training set)."""
        return {str(p) for p in self.training_images()}

    def all_images(self) -> list[Path]:
        """Every image in the dataset, training and held-out."""
        if self._layout is None:
            return []
        return list(self._layout.train_images) + list(self._layout.val_images)

    def anomaly_path_set(self) -> set[str]:
        """Paths of images in a folder explicitly labelled as defective."""
        return {str(p) for p in self.anomaly_images()}

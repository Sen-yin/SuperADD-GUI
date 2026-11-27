"""Training controller — owns the training worker's lifecycle.

Follows the convention from the sibling ``autolabel-dock`` project: the panel
emits intent, the controller owns the worker, and the MainWindow wires the
worker's signals to the panel.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

from src.core.dataset import DatasetLayout
from src.core.model_naming import make_display_name, make_run_id
from src.core.model_registry import ModelInfo, ModelRegistry
from src.engine.trainer import TrainConfig
from src.utils.workers import TrainWorker

logger = logging.getLogger(__name__)


class TrainController:
    """Coordinates a training run from start to registry entry.

    Attributes:
        worker: The currently running worker, or ``None``.
    """

    def __init__(self, registry: ModelRegistry | None = None):
        self._registry = registry
        self._worker: TrainWorker | None = None
        # Snapshot of the training context captured at start(). The finished
        # handler reads from these rather than from live UI state, so the user
        # switching datasets mid-training cannot misregister the model.
        self._layout_at_start: DatasetLayout | None = None
        self._output_dir_at_start: Path | None = None
        #: When the current run started, for the report.
        self._started_at: str = ""

    @property
    def worker(self) -> TrainWorker | None:
        return self._worker

    @property
    def is_running(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def set_registry(self, registry: ModelRegistry) -> None:
        """Attach the model registry used to register finished runs."""
        self._registry = registry

    def start(
        self,
        config: TrainConfig,
        layout: DatasetLayout,
        output_dir: Path,
        parent=None,
    ) -> TrainWorker:
        """Create and start a training worker.

        Args:
            config: The training parameters.
            layout: The dataset layout supplying the training images.
            output_dir: Where the model artifacts are written.
            parent: Optional Qt parent for the worker.

        Returns:
            The started :class:`TrainWorker`.

        Raises:
            RuntimeError: If a previous training is still running.
            ValueError: If there are no usable training images.
        """
        if self.is_running:
            raise RuntimeError("已有训练任务在运行中")

        images = layout.train_images
        if not images:
            raise ValueError("数据集中没有可用于训练的正常样本")

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        self._layout_at_start = layout
        self._output_dir_at_start = output_dir
        self._started_at = datetime.now().isoformat(timespec="seconds")

        self._worker = TrainWorker(config, images, output_dir, parent=parent)
        self._worker.start()
        logger.info(
            "Training started: %d images -> %s", len(images), output_dir
        )
        return self._worker

    def stop(self) -> None:
        """Request a graceful stop of the running training."""
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            logger.info("Training cancellation requested")

    def evaluate_holdout(self, model) -> dict[str, float]:
        """Score the trained model on the hold-out split.

        The hold-out images (the ones the model never saw) are run through
        the model, and the peak scores are compared against the folder
        labels: images in a folder named ``正常``/``good`` count as normal,
        the rest count as defective.

        This is what turns "the model trained" into "the model is X% good".

        Args:
            model: The trained :class:`SuperADD`.

        Returns:
            The metrics dict. Empty when there is nothing to evaluate.
        """
        from src.core.dataset import ImageDataset
        from src.engine.evaluation import evaluate_holdout
        from src.engine.predictor import Detector

        layout = self._layout_at_start
        if layout is None:
            return {}

        holdout = list(layout.val_images) + list(layout.anomaly_images)
        if not holdout:
            logger.info("No hold-out images; skipping evaluation")
            return {}

        try:
            dataset = ImageDataset(holdout)
            tensors = dataset.load_all()
        except Exception as exc:  # noqa: BLE001 - evaluation is best-effort
            logger.warning("Hold-out evaluation failed to load images: %s", exc)
            return {}

        if not tensors:
            return {}

        try:
            detector = Detector(model)
            results = []
            for path, tensor in zip(holdout, tensors):
                result = detector.detect(tensor, str(path))
                results.append(result)
        except Exception as exc:  # noqa: BLE001 - evaluation is best-effort
            logger.warning("Hold-out evaluation failed: %s", exc)
            return {}

        # Which images count as normal decides whether the numbers mean
        # anything. In the MVTec-style layout the held-out split holds the
        # *defective* samples, so treating them as normal would report a
        # 100% false-positive rate for a model that works perfectly.
        if layout.holdout_is_defective:
            normal_paths: set[str] = set()
        else:
            normal_paths = {str(p) for p in layout.val_images}

        metrics = evaluate_holdout(results, normal_paths, float(model.threshold))
        logger.info("Hold-out evaluation: %s", metrics)
        return metrics

    def register_result(
        self,
        model,
        output_dir: Path,
        metrics: dict[str, float] | None = None,
        history: list | None = None,
        duration: float = 0.0,
    ) -> ModelInfo | None:
        """Register the just-trained model in the registry.

        Uses the snapshot captured at ``start()`` so that switching datasets
        mid-training cannot misroute the registration.

        Args:
            model: The trained :class:`SuperADD`.
            output_dir: Where the artifacts were written.
            metrics: Optional evaluation metrics.
            history: The per-stage metrics of the run.
            duration: Wall-clock seconds the run took.

        Returns:
            The registered :class:`ModelInfo`, or ``None`` if no registry is
            attached.
        """
        if self._registry is None:
            logger.warning("No registry attached; trained model not registered")
            return None

        layout = self._layout_at_start
        dataset_dir = str(layout.root) if layout else ""

        # The run id doubles as the model's folder name, so it carries the
        # dataset name and a timestamp: the user can tell at a glance which
        # run is the newest.
        run_id = make_run_id(dataset_dir)
        name = make_display_name(
            dataset_dir, image_count=len(layout.train_images) if layout else 0,
        )
        # Two runs can land in the same second. The display name then has
        # to break the tie, or the list shows two identical rows.
        name = self._unique_name(name)
        # The registry holds the headline metrics only — the raw score lists
        # and the bookkeeping flags belong to the report.
        registry_metrics = {
            k: v for k, v in (metrics or {}).items()
            if k not in ("normal_scores", "abnormal_scores", "auroc_defined")
        }
        info = ModelInfo(
            run_id=run_id,
            name=name,
            dataset_dir=dataset_dir,
            train_image_count=len(layout.train_images) if layout else 0,
            val_image_count=len(layout.val_images) if layout else 0,
            anomaly_image_count=self._anomaly_count(layout),
            threshold=float(model.threshold),
            params=model.to_dict() if hasattr(model, "to_dict") else {},
            metrics=registry_metrics,
        )

        # Move the artifacts into the registry's run folder so the registry
        # and the files stay in sync.
        run_dir = self._registry.model_dir(info.run_id)
        run_dir.mkdir(parents=True, exist_ok=True)

        source = Path(output_dir)
        for filename in ("model.json", "model.npz"):
            src_file = source / filename
            if src_file.exists():
                (run_dir / filename).write_bytes(src_file.read_bytes())

        self._registry.add(info)

        # Write the training report next to the model. A trained model
        # without a report is a black box — the user cannot tell how good
        # it is or on what data it was trained.
        self._write_report(info, model, run_dir, metrics, history, duration)

        logger.info("Registered model %s (%s)", info.name, info.run_id)
        return info

    def _write_report(
        self,
        info: ModelInfo,
        model,
        run_dir: Path,
        metrics: dict[str, float] | None,
        history: list | None,
        duration: float,
    ) -> None:
        """Write ``report.json`` and ``report.md`` next to the model."""
        from src.core.train_report import build_report, write_report

        layout = self._layout_at_start
        model_size = 0
        npz = run_dir / "model.npz"
        if npz.exists():
            model_size = npz.stat().st_size

        # The score lists belong to the report, not to the metric summary —
        # they are the raw data behind the distribution plot.
        metrics = dict(metrics or {})
        normal_scores = metrics.pop("normal_scores", []) or []
        abnormal_scores = metrics.pop("abnormal_scores", []) or []

        # When the hold-out split holds the defects, the "validation" images
        # are the defective ones — reporting them as a normal count would
        # contradict the metrics right above it.
        holdout_is_defective = bool(layout and layout.holdout_is_defective)
        anomaly_count = len(layout.anomaly_images) if layout else 0
        if holdout_is_defective:
            anomaly_count += len(layout.val_images) if layout else 0

        report = build_report(
            run_id=info.run_id,
            name=info.name,
            dataset_dir=info.dataset_dir,
            threshold=float(model.threshold),
            params=info.params,
            metrics=metrics,
            history=history,
            train_image_count=info.train_image_count,
            val_image_count=0 if holdout_is_defective else info.val_image_count,
            anomaly_image_count=anomaly_count,
            dataset_summary=layout.summary() if layout else "",
            duration=duration,
            started_at=self._started_at,
            device=getattr(model, "device", "") or "",
            model_size=model_size,
            normal_scores=normal_scores,
            abnormal_scores=abnormal_scores,
        )

        try:
            write_report(report, run_dir)
        except OSError as exc:
            logger.warning("Failed to write training report: %s", exc)

    def _unique_name(self, name: str) -> str:
        """Make a display name unique within the registry.

        Two runs finished in the same second would otherwise share a name
        and show up as two identical rows in the model list. The second one
        gets a ``(2)`` suffix.

        Args:
            name: The proposed name.

        Returns:
            The name, with a suffix if it collides.
        """
        if self._registry is None:
            return name

        existing = {m.name for m in self._registry.models}
        if name not in existing:
            return name

        for n in range(2, 100):
            candidate = f"{name} ({n})"
            if candidate not in existing:
                return candidate
        return f"{name} ({len(existing) + 1})"

    @staticmethod
    def _anomaly_count(layout: DatasetLayout | None) -> int:
        """How many known-defective images the dataset offers.

        When the hold-out split holds the defects, those images count too.
        """
        if layout is None:
            return 0
        count = len(layout.anomaly_images)
        if layout.holdout_is_defective:
            count += len(layout.val_images)
        return count

"""QThread workers for long-running jobs — the GUI's concurrency layer.

Adapted from the sibling ``autolabel-dock`` project's ``src/utils/workers.py``.

Every worker follows the same contract:

* Subclasses ``QThread`` and does all work in ``run()``.
* Emits ``finished_ok`` on success, ``cancelled`` on graceful abort, and
  ``error(str)`` on failure.
* Catches ``Exception`` broadly in ``run()`` — an uncaught exception in a
  ``QThread`` silently kills the thread with no user-visible feedback.
* Releases GPU resources in a ``finally`` block so a cancelled or failed run
  does not leave VRAM occupied.

The SuperADD-specific addition is *cancellation*: training and detection both
take minutes, so the user must be able to stop them. The cancel request is
recorded in a flag *before* the worker starts, so a cancel arriving during
model loading is not lost.
"""

from __future__ import annotations

import logging
from pathlib import Path

from PyQt5.QtCore import QMutex, QThread, pyqtSignal

from src.core.train_report import MetricHistory, StageMetrics

logger = logging.getLogger(__name__)


class BaseWorker(QThread):
    """Common cancellation and cleanup behaviour for all workers."""

    #: Emitted with a human-readable message when the job progresses.
    progress = pyqtSignal(str)

    #: Emitted when the job completes successfully.
    finished_ok = pyqtSignal(object)

    #: Emitted when the job was cancelled by the user.
    cancelled = pyqtSignal()

    #: Emitted with an error message when the job fails.
    error = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._cancel_requested = False
        self._mutex = QMutex()

    def cancel(self) -> None:
        """Request graceful cancellation.

        The flag is set unconditionally — even before the heavy resource
        exists — so a cancel that lands during model loading is not lost.
        """
        self._mutex.lock()
        try:
            self._cancel_requested = True
        finally:
            self._mutex.unlock()

    @property
    def cancel_requested(self) -> bool:
        self._mutex.lock()
        try:
            return self._cancel_requested
        finally:
            self._mutex.unlock()

    def _release_gpu(self) -> None:
        """Free GPU memory. Safe to call when torch never touched CUDA."""
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # best-effort cleanup
            logger.debug("GPU release failed", exc_info=True)
        import gc

        gc.collect()


class TrainWorker(BaseWorker):
    """Trains a SuperADD model in a background thread.

    Signals:
        progress(str): Human-readable status message.
        stage(str, int, int): ``(phase, current, total)`` progress detail.
        metric(object): A :class:`StageMetrics` record, for the curves.
        finished_ok(object): The trained model and its metadata.
        cancelled(): Training was aborted by the user.
        error(str): Training failed with this message.
    """

    stage = pyqtSignal(str, int, int)

    #: Emitted with a :class:`StageMetrics` for every recorded step.
    metric = pyqtSignal(object)

    def __init__(self, config, image_paths: list[Path], output_dir: Path, parent=None):
        super().__init__(parent)
        self._config = config
        self._image_paths = list(image_paths)
        self._output_dir = Path(output_dir)
        self._trainer = None
        #: The per-stage metrics of this run, for the curves and the report.
        self._history = MetricHistory()

    def run(self) -> None:
        from src.core.dataset import ImageDataset
        from src.engine.trainer import Trainer, TrainingCancelled

        trainer = None
        try:
            trainer = Trainer(self._config)
            self._trainer = trainer
            if self.cancel_requested:
                trainer.request_cancel()

            # ── Load images ───────────────────────────────────────────────
            self.progress.emit("正在加载训练图像…")
            dataset = ImageDataset(self._image_paths)
            tensors = dataset.load_all(
                progress=lambda i, total: self.progress.emit(
                    f"加载训练图像 {i}/{total}"
                )
            )
            if not tensors:
                raise ValueError("没有加载到任何训练图像")
            if self.cancel_requested:
                trainer.request_cancel()

            # ── Train ─────────────────────────────────────────────────────
            def on_progress(phase: str, current: int, total: int, message: str) -> None:
                self.stage.emit(phase, current, total)
                self.progress.emit(message)

            def on_metrics(
                stage: str, index: int, total: int, value, label: str, extra: dict
            ) -> None:
                metrics = StageMetrics(
                    stage=stage,
                    index=index,
                    total=total,
                    value=value,
                    label=label,
                    extra=dict(extra or {}),
                )
                self._history.add(metrics)
                self.metric.emit(metrics)

            model = trainer.train(
                tensors,
                on_progress=on_progress,
                should_cancel=lambda: trainer.cancelled,
                on_metrics=on_metrics,
            )

            if trainer.cancelled:
                self.cancelled.emit()
                return

            # ── Save ──────────────────────────────────────────────────────
            self.progress.emit("正在保存模型…")
            out_dir = trainer.save(model, self._output_dir)
            self.finished_ok.emit(
                {
                    "model": model,
                    "output_dir": out_dir,
                    "history": self._history.as_dicts(),
                    "duration": self._history.elapsed(),
                }
            )

        except TrainingCancelled:
            self.cancelled.emit()
        except Exception as e:
            # Broad catch intentional: uncaught exceptions in QThread silently
            # kill the thread with no user-visible feedback.
            logger.exception("Training failed")
            self.error.emit(str(e))
        finally:
            if trainer is not None:
                trainer.release()
            self._trainer = None
            self._release_gpu()


class TestWorker(BaseWorker):
    """Tests one image with one model in a background thread.

    This is the worker behind the standalone "测试" page. It handles
    exactly one image, so it can report progress without pretending to be
    a batch, and it never keeps the raw anomaly map around — the test page
    does not offer interactive re-thresholding, so caching the map would
    only waste memory on a high-resolution image.

    Signals:
        progress(str): Human-readable status message.
        finished_ok(object): The :class:`DetectionResult`.
        finished_with_overlay(object, object): The result plus the PNG bytes
            of the annotated overlay.
        cancelled(): Testing was aborted by the user.
        error(str): Testing failed with this message.
    """

    #: Tells pytest this is not a test class — the name starts with
    #: ``Test``, which pytest would otherwise try to collect.
    __test__ = False

    #: Emitted with the result and the PNG bytes of the annotated overlay.
    finished_with_overlay = pyqtSignal(object, object)

    def __init__(self, model, image_path: Path, options, parent=None):
        super().__init__(parent)
        self._model = model
        self._image_path = Path(image_path)
        self._options = options

    def run(self) -> None:
        from src.engine.predictor import DetectionCancelled, Detector

        detector = None
        try:
            self.progress.emit(f"正在加载 {self._image_path.name}…")

            from src.utils.image import load_for_inference

            tensor, rgb, size = load_for_inference(self._image_path)

            if self.cancel_requested:
                raise DetectionCancelled()

            self.progress.emit("正在检测…")
            detector = Detector(self._model, self._options)
            result = detector.detect(tensor, str(self._image_path))
            result.image_size = size

            # Render the annotated overlay here, while the anomaly map is
            # still around — the caller receives it as PNG bytes so it can
            # be written to the project's results folder.
            overlay = self._render_overlay(detector, result, rgb)

            self.finished_ok.emit(result)
            self.finished_with_overlay.emit(result, overlay)

        except DetectionCancelled:
            self.cancelled.emit()
        except Exception as e:
            logger.exception("Test failed")
            self.error.emit(str(e))
        finally:
            self._release_gpu()

    def _render_overlay(self, detector, result, rgb) -> bytes | None:
        """Render the annotated image and encode it as PNG bytes.

        Returns ``None`` when the overlay cannot be produced — a missing
        overlay must never fail the test itself.
        """
        try:
            import io

            import numpy as np
            from PIL import Image

            from src.engine.predictor import Detector

            anomaly_map = detector.raw_maps.get(result.image_path)
            if anomaly_map is None or rgb is None:
                return None

            overlay = Detector.build_overlay(
                np.asarray(rgb),
                anomaly_map,
                result.regions,
                result.threshold,
            )

            buffer = io.BytesIO()
            Image.fromarray(overlay).save(buffer, format="PNG")
            return buffer.getvalue()
        except Exception as exc:  # noqa: BLE001 - best effort
            logger.warning("Failed to render overlay: %s", exc)
            return None

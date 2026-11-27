"""Test controller — the standalone single-image testing page.

Keeps the "测试" page's logic out of the view: it owns the model cache and
the test worker's lifecycle, so the page only has to render state and emit
intent.

The controller deliberately keeps its own model cache rather than reusing
the one in :class:`MainWindow`. The test page must be able to run a model
that is *not* the globally active one — that is the whole point of having
a dedicated page — and swapping the active model behind the user's back
would be surprising.
"""

from __future__ import annotations

import logging
from pathlib import Path

from src.engine.predictor import DetectionOptions, Detector
from src.utils.workers import TestWorker

logger = logging.getLogger(__name__)


class TestController:
    """Runs single-image tests with an explicitly chosen model."""

    #: Tells pytest this is not a test class — the name starts with
    #: ``Test``, which pytest would otherwise try to collect.
    __test__ = False

    def __init__(self):
        self._worker: TestWorker | None = None
        #: Models loaded by this controller, keyed by ``run_id``.
        #:
        #: Loading a model reads a multi-hundred-megabyte memory bank, so
        #: the cache avoids re-loading the same model over and over while
        #: the user tries different images.
        self._models: dict[str, object] = {}
        #: The most recently used model, so a page with no explicit choice
        #: still has something to run with.
        self._last_run_id: str = ""

    # ── State ────────────────────────────────────────────────────────────
    @property
    def worker(self) -> TestWorker | None:
        return self._worker

    @property
    def is_running(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    @property
    def last_run_id(self) -> str:
        """The ``run_id`` of the model used for the most recent test."""
        return self._last_run_id

    # ── Model loading ────────────────────────────────────────────────────
    def load_model(self, run_id: str, model_dir: Path | str) -> object:
        """Load (or reuse) a model by ``run_id``.

        Args:
            run_id: The registry id of the model.
            model_dir: The directory holding the model's artifacts.

        Returns:
            The loaded model.

        Raises:
            FileNotFoundError: If the artifacts are missing.
        """
        cached = self._models.get(run_id)
        if cached is not None:
            return cached

        model = Detector.load(model_dir)
        self._models[run_id] = model
        logger.info("Test model loaded: %s", run_id)
        return model

    def forget_model(self, run_id: str) -> None:
        """Drop a cached model, e.g. after it was deleted."""
        self._models.pop(run_id, None)
        if self._last_run_id == run_id:
            self._last_run_id = ""

    def clear_models(self) -> None:
        """Drop every cached model."""
        self._models.clear()
        self._last_run_id = ""

    # ── Running ──────────────────────────────────────────────────────────
    def create(
        self,
        model,
        image_path: Path | str,
        threshold: float | None,
        parent=None,
    ) -> TestWorker:
        """Create a test worker without starting it.

        Splitting creation from starting lets the caller wire up the
        worker's signals *before* the thread runs, so a fast test cannot
        finish before the result handler is connected.

        Args:
            model: A loaded model.
            image_path: The image to test.
            threshold: The threshold to use, or ``None`` for the model's own.
            parent: Optional Qt parent for the worker.

        Returns:
            The idle :class:`TestWorker`.

        Raises:
            RuntimeError: If a previous test is still running.
            ValueError: If no image was given.
        """
        if self.is_running:
            raise RuntimeError("已有测试任务在运行中")
        if not image_path:
            raise ValueError("没有待测试的图片")

        options = DetectionOptions(threshold=threshold)
        self._worker = TestWorker(model, Path(image_path), options, parent=parent)
        return self._worker

    def start(
        self,
        model,
        image_path: Path | str,
        threshold: float | None,
        parent=None,
    ) -> TestWorker:
        """Create and start a test worker.

        Args:
            model: A loaded model.
            image_path: The image to test.
            threshold: The threshold to use, or ``None`` for the model's own.
            parent: Optional Qt parent for the worker.

        Returns:
            The started :class:`TestWorker`.

        Raises:
            RuntimeError: If a previous test is still running.
            ValueError: If no image was given.
        """
        worker = self.create(model, image_path, threshold, parent=parent)
        worker.start()
        logger.info("Test started: %s", image_path)
        return worker

    def stop(self) -> None:
        """Request a graceful stop of the running test."""
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            logger.info("Test cancellation requested")

    def remember(self, run_id: str) -> None:
        """Record which model was used, so the page can pre-select it."""
        self._last_run_id = run_id

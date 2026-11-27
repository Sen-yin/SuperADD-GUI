"""Tests for the standalone testing controller."""
import pytest

from src.controllers.test import TestController


class _FakeWorker:
    """Stand-in for :class:`TestWorker` that never touches a thread."""

    def __init__(self, model, image_path, options, parent=None):
        self.model = model
        self.image_path = image_path
        self.options = options
        self.parent = parent
        self.started = False
        self.cancelled = False

    def start(self):
        self.started = True

    def isRunning(self):
        return self.started

    def cancel(self):
        self.cancelled = True


class TestTestController:
    def test_starts_idle(self):
        ctrl = TestController()
        assert ctrl.worker is None
        assert ctrl.is_running is False
        assert ctrl.last_run_id == ""

    def test_start_without_an_image_raises(self, monkeypatch):
        import src.controllers.test as mod

        monkeypatch.setattr(mod, "TestWorker", _FakeWorker)
        ctrl = TestController()

        with pytest.raises(ValueError):
            ctrl.start(object(), "", 0.5)

    def test_start_creates_a_worker(self, monkeypatch, tmp_path):
        import src.controllers.test as mod

        monkeypatch.setattr(mod, "TestWorker", _FakeWorker)
        ctrl = TestController()

        worker = ctrl.start(object(), tmp_path / "a.png", 0.5)
        assert worker.started is True
        assert worker.image_path == tmp_path / "a.png"
        assert ctrl.is_running is True

    def test_start_refuses_a_second_run(self, monkeypatch, tmp_path):
        import src.controllers.test as mod

        monkeypatch.setattr(mod, "TestWorker", _FakeWorker)
        ctrl = TestController()

        ctrl.start(object(), tmp_path / "a.png", 0.5)
        with pytest.raises(RuntimeError):
            ctrl.start(object(), tmp_path / "b.png", 0.5)

    def test_stop_requests_cancellation(self, monkeypatch, tmp_path):
        import src.controllers.test as mod

        monkeypatch.setattr(mod, "TestWorker", _FakeWorker)
        ctrl = TestController()

        worker = ctrl.start(object(), tmp_path / "a.png", 0.5)
        ctrl.stop()
        assert worker.cancelled is True

    def test_stop_without_a_run_is_a_noop(self):
        TestController().stop()

    def test_create_does_not_start_the_worker(self, monkeypatch, tmp_path):
        import src.controllers.test as mod

        monkeypatch.setattr(mod, "TestWorker", _FakeWorker)
        ctrl = TestController()

        worker = ctrl.create(object(), tmp_path / "a.png", 0.5)
        assert worker.started is False
        assert ctrl.is_running is False

    def test_create_then_start_runs_the_worker(self, monkeypatch, tmp_path):
        import src.controllers.test as mod

        monkeypatch.setattr(mod, "TestWorker", _FakeWorker)
        ctrl = TestController()

        worker = ctrl.create(object(), tmp_path / "a.png", 0.5)
        worker.start()
        assert worker.started is True

    def test_remember_tracks_the_last_model(self):
        ctrl = TestController()
        ctrl.remember("run-1")
        assert ctrl.last_run_id == "run-1"

    def test_forget_model_clears_the_last_run_id(self):
        ctrl = TestController()
        ctrl.remember("run-1")
        ctrl.forget_model("run-1")
        assert ctrl.last_run_id == ""

    def test_models_are_cached(self, monkeypatch, tmp_path):
        import src.controllers.test as mod

        sentinel = object()
        calls = []

        def _fake_load(model_dir, device=None):
            calls.append(model_dir)
            return sentinel

        monkeypatch.setattr(mod.Detector, "load", _fake_load)

        ctrl = TestController()
        first = ctrl.load_model("run-1", tmp_path)
        second = ctrl.load_model("run-1", tmp_path)

        assert first is sentinel
        assert second is sentinel
        # The second call must come from the cache, not from disk.
        assert len(calls) == 1

    def test_clear_models_drops_the_cache(self, monkeypatch, tmp_path):
        import src.controllers.test as mod

        calls = []
        monkeypatch.setattr(
            mod.Detector,
            "load",
            lambda model_dir, device=None: calls.append(model_dir) or object(),
        )

        ctrl = TestController()
        ctrl.load_model("run-1", tmp_path)
        ctrl.clear_models()
        ctrl.load_model("run-1", tmp_path)

        # The cache was cleared, so the model was loaded from disk twice.
        assert len(calls) == 2

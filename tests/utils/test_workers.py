"""Tests for the QThread workers."""

from src.utils.workers import BaseWorker, TestWorker, TrainWorker


class TestBaseWorker:
    def test_starts_not_cancelled(self, qapp):
        worker = BaseWorker()
        assert worker.cancel_requested is False

    def test_cancel_sets_the_flag(self, qapp):
        worker = BaseWorker()
        worker.cancel()
        assert worker.cancel_requested is True

    def test_cancel_before_the_resource_exists_is_not_lost(self, qapp):
        # A cancel landing during model loading must survive.
        worker = BaseWorker()
        worker.cancel()
        assert worker.cancel_requested is True

    def test_gpu_release_is_safe_without_cuda(self, qapp):
        # Must never raise, even when torch never touched CUDA.
        BaseWorker()._release_gpu()

    def test_declares_the_common_signals(self, qapp):
        assert hasattr(BaseWorker, "progress")
        assert hasattr(BaseWorker, "finished_ok")
        assert hasattr(BaseWorker, "cancelled")
        assert hasattr(BaseWorker, "error")


class TestTrainWorker:
    def test_stores_its_inputs(self, qapp, tmp_path):
        worker = TrainWorker("cfg", [tmp_path / "a.png"], tmp_path / "out")
        assert worker._config == "cfg"
        assert len(worker._image_paths) == 1

    def test_emits_an_error_when_there_are_no_images(self, qapp, tmp_path):
        errors = []
        worker = TrainWorker("cfg", [], tmp_path / "out")
        worker.error.connect(errors.append)
        worker.run()  # synchronous — no thread
        assert errors
        assert "训练图像" in errors[0]

    def test_declares_the_stage_signal(self, qapp):
        assert hasattr(TrainWorker, "stage")


class TestTestWorker:
    def test_stores_its_inputs(self, qapp, tmp_path):
        worker = TestWorker("model", tmp_path / "a.png", "options")
        assert worker._model == "model"
        assert worker._image_path == tmp_path / "a.png"

    def test_declares_the_common_signals(self, qapp):
        assert hasattr(TestWorker, "progress")
        assert hasattr(TestWorker, "finished_ok")
        assert hasattr(TestWorker, "cancelled")
        assert hasattr(TestWorker, "error")

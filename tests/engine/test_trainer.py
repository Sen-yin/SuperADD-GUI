"""Tests for the training engine's configuration and validation."""
import pytest

from src.engine.trainer import TrainConfig, Trainer


class TestTrainConfig:
    def test_defaults_are_valid(self):
        cfg = TrainConfig(device="cpu")
        assert cfg.validate() == []

    def test_defaults_match_the_cli(self):
        cfg = TrainConfig()
        assert cfg.backbone == "dinov3_vith16plus"
        assert cfg.layers == [7, 15, 23, 31]
        assert cfg.patch_size == 640
        assert cfg.patch_overlap == 128
        assert cfg.max_database_size == 100000
        assert cfg.threshold_fraction == 8
        assert cfg.threshold_percentile == 95.0
        assert cfg.threshold_factor == 1.421

    def test_to_dict_is_serializable(self):
        payload = TrainConfig().to_dict()
        assert payload["patch_size"] == 640
        assert isinstance(payload["layers"], list)

    def test_constructor_kwargs_include_threshold_fraction(self):
        kwargs = TrainConfig().to_constructor_kwargs()
        assert "threshold_fraction" in kwargs
        assert kwargs["threshold_fraction"] == 8

    def test_resize_factor_is_derived_from_patch_size(self):
        kwargs = TrainConfig(patch_size=512).to_constructor_kwargs()
        assert kwargs["resize_factor"] == 512 / 1024

    def test_layers_are_copied_not_shared(self):
        cfg = TrainConfig()
        kwargs = cfg.to_constructor_kwargs()
        kwargs["layers"].append(99)
        assert cfg.layers == [7, 15, 23, 31]

    def test_brightness_augmentation_is_a_tuple(self):
        kwargs = TrainConfig().to_constructor_kwargs()
        assert kwargs["brightness_augmentation"] == (0.8, 1.2)


class TestTrainConfigValidation:
    def test_rejects_non_positive_patch_size(self):
        cfg = TrainConfig(patch_size=0, device="cpu")
        assert any("patch_size 必须为正数" in p for p in cfg.validate())

    def test_rejects_overlap_larger_than_patch(self):
        cfg = TrainConfig(patch_size=640, patch_overlap=640, device="cpu")
        assert any("2×patch_overlap" in p for p in cfg.validate())

    def test_rejects_non_multiple_of_16(self):
        cfg = TrainConfig(patch_size=100, device="cpu")
        assert any("16 的倍数" in p for p in cfg.validate())

    def test_rejects_threshold_fraction_below_one(self):
        cfg = TrainConfig(threshold_fraction=0, device="cpu")
        assert any("threshold_fraction" in p for p in cfg.validate())

    def test_rejects_percentile_out_of_range(self):
        cfg = TrainConfig(threshold_percentile=0, device="cpu")
        assert any("threshold_percentile" in p for p in cfg.validate())
        cfg = TrainConfig(threshold_percentile=101, device="cpu")
        assert any("threshold_percentile" in p for p in cfg.validate())

    def test_rejects_empty_layers(self):
        cfg = TrainConfig(layers=[], device="cpu")
        assert any("特征层" in p for p in cfg.validate())

    def test_rejects_tiny_memory_bank(self):
        cfg = TrainConfig(max_database_size=10, device="cpu")
        assert any("max_database_size" in p for p in cfg.validate())

    def test_rejects_cuda_without_gpu(self):
        cfg = TrainConfig(device="cuda")
        problems = cfg.validate()
        if not _cuda_available():
            assert any("CUDA" in p for p in problems)


def _cuda_available() -> bool:
    import torch

    try:
        return torch.cuda.is_available()
    except RuntimeError:
        # A driver problem must not break the test collection.
        return False


class TestTrainerCancellation:
    def test_starts_not_cancelled(self):
        assert Trainer(TrainConfig(device="cpu")).cancelled is False

    def test_request_cancel_sets_the_flag(self):
        trainer = Trainer(TrainConfig(device="cpu"))
        trainer.request_cancel()
        assert trainer.cancelled is True

    def test_cancel_is_observed_before_training_starts(self):
        from src.engine.trainer import TrainingCancelled

        trainer = Trainer(TrainConfig(device="cpu"))
        trainer.request_cancel()
        with pytest.raises(TrainingCancelled):
            trainer._check_cancel(lambda: True)

    def test_an_empty_image_list_is_rejected(self):
        """A clear error beats a crash deep inside the model."""
        trainer = Trainer(TrainConfig(device="cpu"))
        with pytest.raises(ValueError):
            trainer.train([])


class TestBackboneWeightProvisioning:
    """The backbone's weights are fetched before the model is built.

    Without this the run died with a bare ``FileNotFoundError`` from
    deep inside the loader, after the user had already waited.
    """

    def _trainer(self, **kwargs):
        return Trainer(TrainConfig(device="cpu", **kwargs))

    def _report(self, seen):
        def on_progress(phase, current, total, message):
            seen.append((phase, message))
        return on_progress

    def test_existing_weights_are_not_fetched(self, tmp_path, monkeypatch):
        from src.core.backbones import get_backbone

        spec = get_backbone("dinov3_vitb16")
        (tmp_path / spec.weights_file).write_bytes(b"x")

        monkeypatch.setattr(
            "src.core.weight_download.weights_dir", lambda: tmp_path,
        )

        calls = []

        def fail(*args, **kwargs):
            calls.append(args)
            raise AssertionError("the weights should not be fetched")

        monkeypatch.setattr("src.core.weight_download.ensure_weights", fail)

        trainer = self._trainer(backbone="dinov3_vitb16")
        seen = []
        trainer._ensure_backbone_weights(
            "dinov3_vitb16", self._report(seen), None,
        )
        assert calls == []
        assert seen == []

    def test_missing_weights_are_fetched(self, tmp_path, monkeypatch):
        from src.core.backbones import get_backbone

        spec = get_backbone("dinov3_vitb16")
        monkeypatch.setattr(
            "src.core.weight_download.weights_dir", lambda: tmp_path,
        )

        def fake_ensure(key, on_progress=None, **kwargs):
            target = tmp_path / spec.weights_file
            target.write_bytes(b"x")
            if on_progress:
                on_progress(10, 100, "下载中")
            return target

        monkeypatch.setattr(
            "src.core.weight_download.ensure_weights", fake_ensure,
        )

        trainer = self._trainer(backbone="dinov3_vitb16")
        seen = []
        trainer._ensure_backbone_weights(
            "dinov3_vitb16", self._report(seen), None,
        )

        phases = [phase for phase, _ in seen]
        assert "download" in phases
        # The user is told when the weights are ready.
        assert any("就绪" in message for _, message in seen)

    def test_a_failed_fetch_is_reported_but_not_fatal(self, tmp_path, monkeypatch):
        from src.core.weight_download import WeightDownloadError

        monkeypatch.setattr(
            "src.core.weight_download.weights_dir", lambda: tmp_path,
        )

        def fake_ensure(key, on_progress=None, **kwargs):
            raise WeightDownloadError("没有网络")

        monkeypatch.setattr(
            "src.core.weight_download.ensure_weights", fake_ensure,
        )

        trainer = self._trainer(backbone="dinov3_vitb16")
        seen = []
        # The loader raises a clear error afterwards, so this must not
        # raise here.
        trainer._ensure_backbone_weights(
            "dinov3_vitb16", self._report(seen), None,
        )
        assert any("失败" in message for _, message in seen)

    def test_an_unknown_backbone_is_ignored(self):
        trainer = self._trainer()
        seen = []
        trainer._ensure_backbone_weights(
            "dinov3_nope", self._report(seen), None,
        )
        assert seen == []


class TestGpuMemorySampling:
    """The memory the run needs is worth showing, not just discovering.

    An out-of-memory crash tells the user nothing until it happens; a
    rising curve tells them *before* it happens which backbone will not
    fit.
    """

    def test_a_cpu_run_reports_no_memory(self):
        from src.engine.trainer import TrainConfig, Trainer

        trainer = Trainer(TrainConfig(device="cpu"))
        seen = []
        trainer._report_memory(
            lambda *args: seen.append(args),
        )
        assert seen == []

    def test_a_gpu_run_reports_the_allocation(self, monkeypatch):
        from src.engine import trainer as trainer_module
        from src.engine.trainer import TrainConfig, Trainer

        monkeypatch.setattr(
            trainer_module.torch.cuda, "memory_allocated", lambda: 1024 ** 3
        )
        monkeypatch.setattr(
            trainer_module.torch.cuda, "memory_reserved", lambda: 2 * 1024 ** 3
        )
        monkeypatch.setattr(
            trainer_module.torch.cuda, "max_memory_allocated", lambda: 3 * 1024 ** 3
        )

        trainer = Trainer(TrainConfig(device="cuda"))
        seen = []
        trainer._report_memory(lambda *args: seen.append(args))

        assert len(seen) == 1
        stage, _index, _total, value, label, extra = seen[0]
        assert stage == "memory"
        assert value == pytest.approx(1024.0)  # MiB
        assert "显存" in label
        assert extra["peak"] == pytest.approx(3072.0)

    def test_the_samples_are_thinned_out(self, monkeypatch):
        """A sample per step would be thousands of points for a big run."""
        from src.engine import trainer as trainer_module
        from src.engine.trainer import (
            MEMORY_SAMPLE_EVERY,
            TrainConfig,
            Trainer,
        )

        monkeypatch.setattr(
            trainer_module.torch.cuda, "memory_allocated", lambda: 0
        )
        monkeypatch.setattr(
            trainer_module.torch.cuda, "memory_reserved", lambda: 0
        )
        monkeypatch.setattr(
            trainer_module.torch.cuda, "max_memory_allocated", lambda: 0
        )

        trainer = Trainer(TrainConfig(device="cuda"))
        seen = []
        for _ in range(MEMORY_SAMPLE_EVERY * 10):
            trainer._report_memory(lambda *args: seen.append(args))

        assert len(seen) == 10

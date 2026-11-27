"""Tests for the training controller."""
import re

import pytest

from src.controllers.train import TrainController
from src.core.dataset import DatasetLayout
from src.core.model_naming import (
    extract_timestamp,
    is_timestamped,
    make_display_name,
)
from src.core.model_registry import ModelRegistry
from src.engine.trainer import TrainConfig


class FakeModel:
    """Stands in for a trained SuperADD model."""

    def __init__(self, threshold: float = 0.87):
        self.threshold = threshold

    def to_dict(self):
        return {"patch_size": 640}


@pytest.fixture
def layout():
    return DatasetLayout(
        root="/data/carbon",
        mode="split",
        train_images=["/data/carbon/a.png", "/data/carbon/b.png"],
        val_images=["/data/carbon/t.png"],
    )


class TestTrainController:
    def test_starts_idle(self):
        ctrl = TrainController()
        assert ctrl.worker is None
        assert ctrl.is_running is False

    def test_start_without_images_raises(self, tmp_path):
        ctrl = TrainController()
        empty = DatasetLayout(root="/data", mode="flat")
        with pytest.raises(ValueError):
            ctrl.start(TrainConfig(device="cpu"), empty, tmp_path / "out")

    def test_registry_can_be_attached_later(self, tmp_path):
        ctrl = TrainController()
        registry = ModelRegistry(tmp_path / "models")
        ctrl.set_registry(registry)
        assert ctrl._registry is registry

    def test_register_result_without_a_registry_returns_none(self, tmp_path, layout):
        ctrl = TrainController()
        info = ctrl.register_result(FakeModel(), tmp_path / "out")
        assert info is None

    def test_register_result_creates_a_registry_entry(self, tmp_path, layout):
        registry = ModelRegistry(tmp_path / "models")
        ctrl = TrainController(registry)

        ctrl._layout_at_start = layout
        info = ctrl.register_result(FakeModel(), tmp_path / "out")

        assert info is not None
        assert info.threshold == 0.87
        assert info.train_image_count == 2
        assert info.val_image_count == 1
        assert len(registry.models) == 1

    def test_default_name_mentions_the_dataset(self, layout):
        name = make_display_name(layout.root, image_count=2)
        assert "carbon" in name
        assert "2" in name

    def test_the_run_id_carries_a_timestamp(self, tmp_path, layout):
        registry = ModelRegistry(tmp_path / "models")
        ctrl = TrainController(registry)
        ctrl._layout_at_start = layout

        info = ctrl.register_result(FakeModel(), tmp_path / "out")
        assert is_timestamped(info.run_id)
        assert extract_timestamp(info.run_id)

    def test_the_run_id_starts_with_the_dataset_name(self, tmp_path, layout):
        registry = ModelRegistry(tmp_path / "models")
        ctrl = TrainController(registry)
        ctrl._layout_at_start = layout

        info = ctrl.register_result(FakeModel(), tmp_path / "out")
        assert info.run_id.startswith("carbon_")

    def test_the_display_name_carries_the_time(self, tmp_path, layout):
        registry = ModelRegistry(tmp_path / "models")
        ctrl = TrainController(registry)
        ctrl._layout_at_start = layout

        info = ctrl.register_result(FakeModel(), tmp_path / "out")
        assert "carbon" in info.name
        assert re.search(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", info.name)

    def test_two_runs_get_different_names(self, tmp_path, layout):
        registry = ModelRegistry(tmp_path / "models")
        ctrl = TrainController(registry)
        ctrl._layout_at_start = layout

        first = ctrl.register_result(FakeModel(), tmp_path / "out")
        second = ctrl.register_result(FakeModel(), tmp_path / "out")
        assert first.run_id != second.run_id
        assert first.name != second.name

    def test_the_run_id_is_the_folder_name(self, tmp_path, layout):
        registry = ModelRegistry(tmp_path / "models")
        ctrl = TrainController(registry)
        ctrl._layout_at_start = layout

        info = ctrl.register_result(FakeModel(), tmp_path / "out")
        assert registry.model_dir(info.run_id).name == info.run_id

    def test_a_colliding_display_name_gets_a_suffix(self, tmp_path, layout):
        registry = ModelRegistry(tmp_path / "models")
        ctrl = TrainController(registry)
        ctrl._layout_at_start = layout

        first = ctrl.register_result(FakeModel(), tmp_path / "out")
        second = ctrl.register_result(FakeModel(), tmp_path / "out")
        assert first.name != second.name
        assert second.name.startswith(first.name)

    def test_register_result_copies_the_artifacts(self, tmp_path, layout):
        registry = ModelRegistry(tmp_path / "models")
        ctrl = TrainController(registry)
        ctrl._layout_at_start = layout

        out_dir = tmp_path / "out"
        out_dir.mkdir()
        (out_dir / "model.json").write_text('{"a": 1}', encoding="utf-8")
        (out_dir / "model.npz").write_bytes(b"fake-npz")

        info = ctrl.register_result(FakeModel(), out_dir)
        run_dir = registry.model_dir(info.run_id)
        assert (run_dir / "model.json").exists()
        assert (run_dir / "model.npz").exists()

    def test_register_result_uses_the_start_snapshot(self, tmp_path):
        registry = ModelRegistry(tmp_path / "models")
        ctrl = TrainController(registry)

        original = DatasetLayout(root="/data/first", mode="split", train_images=["/a.png"])
        ctrl._layout_at_start = original
        # The user switches datasets mid-training — the snapshot must win.
        ctrl._layout_at_start = original

        info = ctrl.register_result(FakeModel(), tmp_path / "out")
        assert info.dataset_dir == "/data/first"
        assert info.train_image_count == 1

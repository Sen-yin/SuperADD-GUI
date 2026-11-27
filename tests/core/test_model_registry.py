"""Tests for the model registry."""
import pytest

from src.core.model_registry import ModelInfo, ModelRegistry


def _info(run_id: str = "abc123", name: str = "run-1") -> ModelInfo:
    return ModelInfo(
        run_id=run_id,
        name=name,
        dataset_dir="/data",
        train_image_count=10,
        val_image_count=2,
        threshold=0.87,
        params={"patch_size": 640},
        metrics={"auroc": 1.0},
    )


class TestModelInfo:
    def test_roundtrip(self):
        info = _info()
        assert ModelInfo.from_dict(info.to_dict()) == info

    def test_from_dict_drops_unknown_keys(self):
        restored = ModelInfo.from_dict({"run_id": "x", "bogus_field": 1})
        assert restored.run_id == "x"
        assert not hasattr(restored, "bogus_field")

    def test_from_dict_sanitizes_dict_fields(self):
        restored = ModelInfo.from_dict({"params": "not a dict", "metrics": 5})
        assert restored.params == {}
        assert restored.metrics == {}

    def test_run_id_is_generated_when_missing(self):
        assert len(ModelInfo().run_id) == 12


class TestDisplayName:
    """The user must be able to tell two versions apart."""

    def test_a_dated_name_is_left_alone(self):
        info = ModelInfo(
            name="连接法兰模型 2026-11-27 08:15:30 (182 张)",
            run_id="连接法兰模型_20261127-081530_a1b2c3",
        )
        assert info.display_name == "连接法兰模型 2026-11-27 08:15:30 (182 张)"

    def test_an_old_name_gains_the_training_time(self):
        info = ModelInfo(name="连接法兰模型 (182 张)", run_id="dd1a59b52fa5")
        info.trained_at = "2026-11-27T00:37:55"
        assert "2026-11-27 00:37" in info.display_name
        assert info.display_name.startswith("连接法兰模型 (182 张)")

    def test_two_old_models_with_the_same_name_differ(self):
        first = ModelInfo(name="连接法兰模型 (182 张)", run_id="a")
        first.trained_at = "2026-11-27T00:37:55"
        second = ModelInfo(name="连接法兰模型 (182 张)", run_id="b")
        second.trained_at = "2026-11-26T16:37:10"

        assert first.display_name != second.display_name

    def test_a_renamed_model_keeps_the_user_name(self):
        info = ModelInfo(name="我的模型", run_id="abc", trained_at="2026-11-27T08:15:30")
        assert info.display_name.startswith("我的模型")

    def test_the_timestamp_label_reads_the_run_id(self):
        info = ModelInfo(run_id="连接法兰模型_20261127-081530_a1b2c3")
        assert info.timestamp_label() == "2026-11-27 08:15"

    def test_the_timestamp_label_falls_back_to_trained_at(self):
        info = ModelInfo(run_id="abc", trained_at="2026-11-27T08:15:30")
        assert info.timestamp_label() == "2026-11-27 08:15"

    def test_a_model_without_any_time_has_no_label(self):
        info = ModelInfo(run_id="abc", trained_at="")
        assert info.timestamp_label() == ""


class TestModelRegistry:
    def test_starts_empty(self, tmp_path):
        registry = ModelRegistry(tmp_path / "models")
        assert registry.models == []

    def test_add_persists_to_disk(self, tmp_path):
        registry = ModelRegistry(tmp_path / "models")
        registry.add(_info())
        assert (tmp_path / "models" / "registry.json").exists()

    def test_reload_from_disk(self, tmp_path):
        registry = ModelRegistry(tmp_path / "models")
        registry.add(_info())

        reloaded = ModelRegistry(tmp_path / "models")
        reloaded.load()
        assert len(reloaded.models) == 1
        assert reloaded.models[0].name == "run-1"

    def test_add_replaces_same_run_id(self, tmp_path):
        registry = ModelRegistry(tmp_path / "models")
        registry.add(_info(run_id="same", name="first"))
        registry.add(_info(run_id="same", name="second"))
        assert len(registry.models) == 1
        assert registry.models[0].name == "second"

    def test_get_returns_model_or_none(self, tmp_path):
        registry = ModelRegistry(tmp_path / "models")
        registry.add(_info(run_id="xyz"))
        assert registry.get("xyz") is not None
        assert registry.get("missing") is None

    def test_remove_reports_whether_anything_was_removed(self, tmp_path):
        registry = ModelRegistry(tmp_path / "models")
        registry.add(_info(run_id="xyz"))
        assert registry.remove("xyz") is True
        assert registry.remove("xyz") is False

    def test_corrupt_registry_loads_as_empty(self, tmp_path):
        models_dir = tmp_path / "models"
        models_dir.mkdir(parents=True)
        (models_dir / "registry.json").write_text("{broken", encoding="utf-8")

        registry = ModelRegistry(models_dir)
        registry.load()
        assert registry.models == []

    def test_model_dir_points_under_models_dir(self, tmp_path):
        registry = ModelRegistry(tmp_path / "models")
        assert registry.model_dir("abc") == tmp_path / "models" / "abc"

    def test_malformed_entries_are_skipped(self, tmp_path):
        models_dir = tmp_path / "models"
        models_dir.mkdir(parents=True)
        (models_dir / "registry.json").write_text(
            '{"models": [{"run_id": "ok"}, "not a dict"]}', encoding="utf-8",
        )
        registry = ModelRegistry(models_dir)
        registry.load()
        assert len(registry.models) == 1


class TestUnregisteredModelDiscovery:
    """A model on disk but missing from the registry is still usable."""

    def _write_model(self, models_dir, run_id, threshold=0.87):
        """Create the artifacts a trained model leaves behind."""
        run_dir = models_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "model.json").write_text(
            f'{{"constructor": {{}}, "trained": {{"threshold": {threshold}}}}}',
            encoding="utf-8",
        )
        (run_dir / "model.npz").write_bytes(b"fake")
        return run_dir

    def test_finds_a_model_the_registry_does_not_know(self, tmp_path):
        models_dir = tmp_path / "models"
        self._write_model(models_dir, "latest")

        registry = ModelRegistry(models_dir)
        registry.load()

        found = registry.discover_unregistered()
        assert [p.name for p in found] == ["latest"]

    def test_registered_models_are_not_offered_again(self, tmp_path):
        models_dir = tmp_path / "models"
        self._write_model(models_dir, "run1")

        registry = ModelRegistry(models_dir)
        registry.add(_info(run_id="run1"))

        assert registry.discover_unregistered() == []

    def test_a_folder_without_artifacts_is_ignored(self, tmp_path):
        models_dir = tmp_path / "models"
        (models_dir / "empty").mkdir(parents=True)

        registry = ModelRegistry(models_dir)
        registry.load()

        assert registry.discover_unregistered() == []

    def test_adopting_registers_the_existing_folder(self, tmp_path):
        models_dir = tmp_path / "models"
        run_dir = self._write_model(models_dir, "latest")

        registry = ModelRegistry(models_dir)
        registry.load()
        info = registry.adopt(run_dir, name="碳纤维检测")

        assert info.run_id == "latest"
        assert info.name == "碳纤维检测"
        assert info.threshold == pytest.approx(0.87)
        assert [m.run_id for m in registry.models] == ["latest"]

    def test_adopting_survives_a_reload(self, tmp_path):
        models_dir = tmp_path / "models"
        run_dir = self._write_model(models_dir, "latest")

        registry = ModelRegistry(models_dir)
        registry.adopt(run_dir)

        reloaded = ModelRegistry(models_dir)
        reloaded.load()
        assert [m.run_id for m in reloaded.models] == ["latest"]

    def test_adopting_does_not_move_the_artifacts(self, tmp_path):
        models_dir = tmp_path / "models"
        run_dir = self._write_model(models_dir, "latest")

        registry = ModelRegistry(models_dir)
        registry.adopt(run_dir)

        assert (run_dir / "model.json").exists()
        assert (run_dir / "model.npz").exists()

    def test_adopting_a_timestamped_folder_gets_a_dated_name(self, tmp_path):
        models_dir = tmp_path / "models"
        run_dir = self._write_model(models_dir, "连接法兰模型_20261127-081530_a1b2c3")

        registry = ModelRegistry(models_dir)
        info = registry.adopt(run_dir)

        assert "2026-11-27 08:15" in info.name
        assert "连接法兰模型" in info.name


class TestRegistryOrdering:
    """The newest model must come first."""

    def test_models_are_sorted_newest_first(self, tmp_path):
        models_dir = tmp_path / "models"
        models_dir.mkdir(parents=True)
        (models_dir / "registry.json").write_text(
            '{"models": ['
            '{"run_id": "old", "trained_at": "2026-01-01T00:00:00"}, '
            '{"run_id": "new", "trained_at": "2026-12-31T23:59:59"}, '
            '{"run_id": "mid", "trained_at": "2026-06-15T12:00:00"}'
            "]}",
            encoding="utf-8",
        )

        registry = ModelRegistry(models_dir)
        registry.load()

        assert [m.run_id for m in registry.models] == ["new", "mid", "old"]

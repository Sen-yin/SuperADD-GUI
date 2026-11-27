"""Tests for the models view."""
from src.core.model_registry import ModelInfo, ModelRegistry


def _info(run_id: str = "abc", name: str = "run-1") -> ModelInfo:
    return ModelInfo(run_id=run_id, name=name, threshold=0.8)


class TestModelsPanel:
    def test_starts_empty(self, qapp):
        from src.ui.views.models import ModelsPanel

        panel = ModelsPanel()
        assert panel.active_id() == ""
        assert panel.current_id() == ""

    def test_lists_the_registry_entries(self, qapp, tmp_path):
        from src.ui.views.models import ModelsPanel

        registry = ModelRegistry(tmp_path / "models")
        registry.add(_info("a", "first"))
        registry.add(_info("b", "second"))

        panel = ModelsPanel()
        panel.set_registry(registry)
        assert panel.model_info("a") is not None
        assert panel.model_info("a").name == "first"

    def test_set_active_records_the_selection(self, qapp, tmp_path):
        from src.ui.views.models import ModelsPanel

        registry = ModelRegistry(tmp_path / "models")
        registry.add(_info("a", "first"))

        panel = ModelsPanel()
        panel.set_registry(registry)
        panel.set_active("a")
        assert panel.active_id() == "a"

    def test_model_dir_is_resolved(self, qapp, tmp_path):
        from src.ui.views.models import ModelsPanel

        registry = ModelRegistry(tmp_path / "models")
        registry.add(_info("a"))

        panel = ModelsPanel()
        panel.set_registry(registry)
        assert panel.model_dir("a") == tmp_path / "models" / "a"

    def test_a_none_registry_is_tolerated(self, qapp):
        from src.ui.views.models import ModelsPanel

        panel = ModelsPanel()
        panel.set_registry(None)
        assert panel.active_id() == ""

    def test_unknown_run_id_returns_none(self, qapp, tmp_path):
        from src.ui.views.models import ModelsPanel

        registry = ModelRegistry(tmp_path / "models")
        registry.add(_info("a"))

        panel = ModelsPanel()
        panel.set_registry(registry)
        assert panel.model_info("missing") is None

    def test_model_dir_is_none_without_a_registry(self, qapp):
        from src.ui.views.models import ModelsPanel

        panel = ModelsPanel()
        assert panel.model_dir("a") is None


class TestUnregisteredModels:
    """A model on disk but missing from the registry can be adopted."""

    def _write_model(self, models_dir, run_id="latest"):
        run_dir = models_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "model.json").write_text(
            '{"trained": {"threshold": 0.9}}', encoding="utf-8",
        )
        (run_dir / "model.npz").write_bytes(b"fake")
        return run_dir

    def test_the_adopt_button_is_hidden_when_nothing_is_unregistered(
        self, qapp, tmp_path
    ):
        from src.ui.views.models import ModelsPanel

        registry = ModelRegistry(tmp_path / "models")
        registry.add(_info("a"))

        panel = ModelsPanel()
        panel.set_registry(registry)
        assert panel._btn_adopt.isHidden() is True

    def test_the_adopt_button_appears_for_an_unregistered_model(
        self, qapp, tmp_path
    ):
        from src.ui.views.models import ModelsPanel

        models_dir = tmp_path / "models"
        self._write_model(models_dir)

        panel = ModelsPanel()
        panel.set_registry(ModelRegistry(models_dir))
        assert panel._btn_adopt.isHidden() is False
        assert "导入" in panel._btn_adopt.text()

    def test_adopting_registers_the_model(self, qapp, tmp_path, monkeypatch):
        from PyQt5.QtWidgets import QMessageBox

        from src.ui.views.models import ModelsPanel

        models_dir = tmp_path / "models"
        self._write_model(models_dir)

        registry = ModelRegistry(models_dir)
        panel = ModelsPanel()
        panel.set_registry(registry)

        monkeypatch.setattr(
            QMessageBox, "question", lambda *a, **k: QMessageBox.Yes
        )
        panel._on_adopt()

        assert [m.run_id for m in registry.models] == ["latest"]
        assert panel.model_info("latest") is not None

    def test_declining_leaves_the_registry_alone(self, qapp, tmp_path, monkeypatch):
        from PyQt5.QtWidgets import QMessageBox

        from src.ui.views.models import ModelsPanel

        models_dir = tmp_path / "models"
        self._write_model(models_dir)

        registry = ModelRegistry(models_dir)
        panel = ModelsPanel()
        panel.set_registry(registry)

        monkeypatch.setattr(
            QMessageBox, "question", lambda *a, **k: QMessageBox.No
        )
        panel._on_adopt()

        assert registry.models == []

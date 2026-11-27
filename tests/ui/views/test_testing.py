"""Tests for the standalone testing page."""
from src.core.model_registry import ModelInfo, ModelRegistry


def _info(run_id: str = "abc", name: str = "run-1", threshold: float = 0.8):
    return ModelInfo(run_id=run_id, name=name, threshold=threshold)


def _registry(tmp_path, info=None):
    """A registry holding one model, or none at all."""
    registry = ModelRegistry(tmp_path / "models")
    if info is not None:
        registry.add(info)
    return registry


class TestTestPanel:
    def test_starts_empty(self, qapp):
        from src.ui.views.testing import TestPanel

        panel = TestPanel()
        assert panel.current_path() == ""
        assert panel.selected_model_id() == ""

    def test_lists_the_registry_entries(self, qapp, tmp_path):
        from src.ui.views.testing import TestPanel

        registry = ModelRegistry(tmp_path / "models")
        registry.add(_info("a", "first"))
        registry.add(_info("b", "second"))

        panel = TestPanel()
        panel.set_registry(registry)

        assert panel.selected_model_id() in {"a", "b"}

    def test_set_selected_model(self, qapp, tmp_path):
        from src.ui.views.testing import TestPanel

        registry = ModelRegistry(tmp_path / "models")
        registry.add(_info("a", "first"))
        registry.add(_info("b", "second"))

        panel = TestPanel()
        panel.set_registry(registry)

        assert panel.set_selected_model("b") is True
        assert panel.selected_model_id() == "b"

    def test_set_selected_model_reports_a_miss(self, qapp, tmp_path):
        from src.ui.views.testing import TestPanel

        registry = ModelRegistry(tmp_path / "models")
        registry.add(_info("a"))

        panel = TestPanel()
        panel.set_registry(registry)

        assert panel.set_selected_model("missing") is False

    def test_a_none_registry_is_tolerated(self, qapp):
        from src.ui.views.testing import TestPanel

        panel = TestPanel()
        panel.set_registry(None)
        assert panel.selected_model_id() == ""

    def test_add_images_skips_duplicates(self, qapp, tmp_path):
        from src.ui.views.testing import TestPanel

        panel = TestPanel()
        panel.add_images([tmp_path / "a.png", tmp_path / "b.png"])
        panel.add_images([tmp_path / "b.png", tmp_path / "c.png"])

        assert panel._list.count() == 3

    def test_clear_images_empties_the_list(self, qapp, tmp_path):
        from src.ui.views.testing import TestPanel

        panel = TestPanel()
        panel.add_images([tmp_path / "a.png"])
        panel.clear_images()

        assert panel._list.count() == 0
        assert panel.current_path() == ""

    def test_selecting_an_image_emits_nothing_by_itself(self, qapp, tmp_path):
        """Selecting an image must not start a test on its own."""
        from src.ui.views.testing import TestPanel

        panel = TestPanel()
        panel.add_images([tmp_path / "a.png"])

        emitted = []
        panel.test_requested.connect(
            lambda path, run_id, threshold: emitted.append(path)
        )

        panel.select_path(str(tmp_path / "a.png"))
        assert emitted == []
        assert panel.current_path() == str(tmp_path / "a.png")

    def test_test_requested_carries_the_model_and_threshold(
        self, qapp, tmp_path
    ):
        from src.ui.views.testing import TestPanel

        registry = ModelRegistry(tmp_path / "models")
        registry.add(_info("a", "first", threshold=0.42))

        panel = TestPanel()
        panel.set_registry(registry)
        panel.set_selected_model("a")
        panel.add_images([tmp_path / "a.png"])
        panel.select_path(str(tmp_path / "a.png"))

        emitted = []
        panel.test_requested.connect(
            lambda path, run_id, threshold: emitted.append((path, run_id, threshold))
        )

        panel._on_test_clicked()

        assert len(emitted) == 1
        path, run_id, threshold = emitted[0]
        assert path == str(tmp_path / "a.png")
        assert run_id == "a"
        # The model's own threshold is used by default.
        assert abs(threshold - 0.42) < 1e-6

    def test_manual_threshold_overrides_the_model_threshold(self, qapp, tmp_path):
        from src.ui.views.testing import TestPanel

        registry = ModelRegistry(tmp_path / "models")
        registry.add(_info("a", "first", threshold=0.42))

        panel = TestPanel()
        panel.set_registry(registry)
        panel.set_selected_model("a")
        panel.add_images([tmp_path / "a.png"])
        panel.select_path(str(tmp_path / "a.png"))

        panel._chk_use_model_threshold.setChecked(False)
        panel._threshold_spin.setValue(0.9)

        assert abs(panel.threshold() - 0.9) < 1e-6

    def test_clear_images_disables_the_test_button(self, qapp, tmp_path):
        from src.ui.views.testing import TestPanel

        panel = TestPanel()
        panel.set_registry(_registry(tmp_path, _info("a")))
        panel.add_images([tmp_path / "a.png"])
        panel.select_path(str(tmp_path / "a.png"))
        assert panel._btn_test.isEnabled() is True

        panel.clear_images()
        assert panel._btn_test.isEnabled() is False

    def test_set_running_toggles_the_button(self, qapp, tmp_path):
        from src.ui.views.testing import TestPanel

        panel = TestPanel()
        panel.set_registry(_registry(tmp_path, _info("a")))
        panel.add_images([tmp_path / "a.png"])
        panel.select_path(str(tmp_path / "a.png"))

        panel.set_running(True)
        assert panel._btn_test.isEnabled() is False

        panel.set_running(False)
        assert panel._btn_test.isEnabled() is True

    def test_without_a_model_the_test_button_stays_disabled(
        self, qapp, tmp_path
    ):
        """An image alone is not enough — a model is required."""
        from src.ui.views.testing import TestPanel

        panel = TestPanel()
        panel.add_images([tmp_path / "a.png"])
        panel.select_path(str(tmp_path / "a.png"))

        assert panel._btn_test.isEnabled() is False

    def test_without_a_model_the_page_explains_itself(self, qapp, tmp_path):
        from src.ui.views.testing import TestPanel

        panel = TestPanel()
        panel.set_registry(_registry(tmp_path, None))

        assert panel._model_combo.isEnabled() is False
        # ``isVisible`` is False for a widget whose window was never shown,
        # so check the explicit hidden flag instead.
        assert panel._empty_hint.isHidden() is False

    def test_a_model_enables_the_test_button(self, qapp, tmp_path):
        from src.ui.views.testing import TestPanel

        panel = TestPanel()
        panel.set_registry(_registry(tmp_path, _info("a")))
        assert panel._model_combo.isEnabled() is True
        assert panel._empty_hint.isHidden() is True

    def test_add_files_signal_is_emitted(self, qapp):
        from src.ui.views.testing import TestPanel

        panel = TestPanel()
        emitted = []
        panel.add_files_requested.connect(lambda: emitted.append(True))

        panel._btn_add_files.click()
        assert emitted == [True]

    def test_add_folder_signal_is_emitted(self, qapp):
        from src.ui.views.testing import TestPanel

        panel = TestPanel()
        emitted = []
        panel.add_folder_requested.connect(lambda: emitted.append(True))

        panel._btn_add_folder.click()
        assert emitted == [True]

    def test_result_is_rendered(self, qapp, tmp_path, make_image):
        from src.core.types import AnomalyRegion, DetectionResult
        from src.ui.views.testing import TestPanel

        image = make_image(tmp_path / "a.png", size=(64, 64))

        panel = TestPanel()
        panel.add_images([image])
        panel.select_path(str(image))

        result = DetectionResult(
            image_path=str(image),
            image_size=(64, 64),
            max_score=0.87,
            threshold=0.5,
            is_anomalous=True,
            regions=[
                AnomalyRegion(x=10, y=10, width=20, height=20, score=0.87, area=100)
            ],
            map_shape=(16, 16),
        )
        panel.set_result(result)

        assert panel._info_score.text() == "0.8700"
        assert panel._info_status.text() == "异常"
        assert panel._info_regions.text() == "1 处"

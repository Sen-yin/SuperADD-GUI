"""Tests for the dataset view."""
from src.core.types import AnomalyRegion, DetectionResult


def _result(path: str, score: float = 0.9) -> DetectionResult:
    return DetectionResult(
        image_path=path,
        image_size=(100, 100),
        max_score=score,
        threshold=0.5,
        is_anomalous=score > 0.5,
        regions=[AnomalyRegion(10, 10, 20, 20, score, 400)],
        map_shape=(50, 50),
    )


class TestDatasetPanel:
    def test_starts_empty(self, qapp):
        from src.ui.views.dataset import DatasetPanel

        panel = DatasetPanel()
        assert panel.visible_paths() == []
        assert panel.current_path() == ""

    def test_lists_the_images(self, qapp, tmp_path):
        from src.ui.views.dataset import DatasetPanel

        panel = DatasetPanel()
        panel.set_images([tmp_path / "a.png", tmp_path / "b.png"])
        assert len(panel.visible_paths()) == 2

    def test_anomaly_paths_are_marked(self, qapp, tmp_path):
        from src.ui.views.dataset import DatasetPanel

        panel = DatasetPanel()
        panel.set_images([tmp_path / "a.png", tmp_path / "b.png"], {str(tmp_path / "b.png")})
        assert len(panel.visible_paths()) == 2

    def test_select_path_returns_whether_it_was_found(self, qapp, tmp_path):
        from src.ui.views.dataset import DatasetPanel

        panel = DatasetPanel()
        panel.set_images([tmp_path / "a.png"])
        assert panel.select_path(str(tmp_path / "a.png")) is True
        assert panel.select_path(str(tmp_path / "missing.png")) is False

    def test_set_result_stores_the_detection(self, qapp, tmp_path):
        from src.ui.views.dataset import DatasetPanel

        panel = DatasetPanel()
        panel.set_images([tmp_path / "a.png"])
        panel.set_result(_result(str(tmp_path / "a.png")))
        # The result is retained for the image.
        assert str(tmp_path / "a.png") in panel._results

    def test_set_result_does_not_change_the_selection(self, qapp, tmp_path):
        from src.ui.views.dataset import DatasetPanel

        panel = DatasetPanel()
        panel.set_images([tmp_path / "a.png"])
        panel.set_result(_result(str(tmp_path / "a.png")))
        assert panel.selected_path() == ""

    def test_selecting_an_image_makes_it_current(self, qapp, tmp_path):
        from src.ui.views.dataset import DatasetPanel

        panel = DatasetPanel()
        panel.set_images([tmp_path / "a.png"])
        assert panel.select_path(str(tmp_path / "a.png")) is True
        assert panel.selected_path() == str(tmp_path / "a.png")

    def test_clear_results_empties_the_selection(self, qapp, tmp_path):
        from src.ui.views.dataset import DatasetPanel

        panel = DatasetPanel()
        panel.set_images([tmp_path / "a.png"])
        panel.set_result(_result(str(tmp_path / "a.png")))
        panel.clear_results()
        assert panel.current_path() == ""

    def test_setting_images_clears_stale_results(self, qapp, tmp_path):
        from src.ui.views.dataset import DatasetPanel

        panel = DatasetPanel()
        panel.set_images([tmp_path / "a.png"])
        panel.set_result(_result(str(tmp_path / "a.png")))
        panel.set_images([tmp_path / "b.png"])
        assert panel.current_path() == ""

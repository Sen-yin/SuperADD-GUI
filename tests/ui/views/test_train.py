"""Tests for the training view."""
from src.engine.trainer import TrainConfig


class TestTrainPanel:
    def test_config_is_valid_by_default(self, qapp):
        from src.ui.views.train import TrainPanel

        panel = TrainPanel()
        config = panel.get_config()
        assert isinstance(config, TrainConfig)

    def test_defaults_match_the_engine(self, qapp):
        from src.ui.views.train import TrainPanel

        config = TrainPanel().get_config()
        assert config.patch_size == 640
        assert config.patch_overlap == 128
        assert config.layers == [7, 15, 23, 31]

    def test_set_dataset_updates_the_description(self, qapp, tmp_path):
        from src.ui.views.train import TrainPanel

        panel = TrainPanel()
        panel.set_dataset("3 张正常样本", "细节", tmp_path / "out")
        assert panel.output_dir() == tmp_path / "out"

    def test_set_output_dir(self, qapp, tmp_path):
        from src.ui.views.train import TrainPanel

        panel = TrainPanel()
        panel.set_output_dir(tmp_path / "custom")
        assert panel.output_dir() == tmp_path / "custom"

    def test_running_state_toggles(self, qapp):
        from src.ui.views.train import TrainPanel

        panel = TrainPanel()
        panel.set_running(True)
        panel.set_running(False)  # must not raise

    def test_log_accumulates(self, qapp):
        from src.ui.views.train import TrainPanel

        panel = TrainPanel()
        panel.append_log("第一行")
        panel.append_log("第二行")  # must not raise

    def test_progress_resets(self, qapp):
        from src.ui.views.train import TrainPanel

        panel = TrainPanel()
        panel.set_progress(50)
        panel.reset_progress()

    def test_stage_update_is_accepted(self, qapp):
        from src.ui.views.train import TrainPanel

        panel = TrainPanel()
        panel.update_stage("prototype", 1, 10)
        panel.update_stage("threshold", 1, 1)

    def test_a_metric_updates_the_curves(self, qapp):
        from src.core.train_report import StageMetrics
        from src.ui.views.train import TrainPanel

        panel = TrainPanel()
        panel.update_metric(
            StageMetrics(stage="threshold", index=1, total=2, value=0.5)
        )
        panel.update_metric(
            StageMetrics(stage="threshold", index=2, total=2, value=0.8)
        )
        # Must not raise, and the history must have grown.
        assert len(panel._history.entries) == 2

    def test_the_charts_appear_as_the_run_progresses(self, qapp):
        """A metric that carries a number puts a chart on screen."""
        from src.core.train_report import StageMetrics
        from src.ui.views.train import TrainPanel

        panel = TrainPanel()
        assert panel.chart_names() == []

        panel.update_metric(
            StageMetrics(stage="threshold", index=1, total=3, value=0.5,
                         extra={"estimate": 0.11})
        )
        panel.update_metric(
            StageMetrics(stage="threshold", index=2, total=3, value=0.8,
                         extra={"estimate": 0.12})
        )
        assert "threshold" in panel.chart_names()
        assert "peak" in panel.chart_names()

    def test_the_per_layer_chart_appears_for_the_memory_bank(self, qapp):
        from src.core.train_report import StageMetrics
        from src.ui.views.train import TrainPanel

        panel = TrainPanel()
        for i, layer in enumerate((7, 15, 23, 31)):
            panel.update_metric(
                StageMetrics(stage="subsample", index=i + 1, total=4,
                             value=1000.0, label=f"层 {layer} 的记忆库大小",
                             extra={"layer": layer, "saturated": False})
            )
        assert "layers" in panel.chart_names()

    def test_resetting_clears_the_charts(self, qapp):
        from src.core.train_report import StageMetrics
        from src.ui.views.train import TrainPanel

        panel = TrainPanel()
        panel.update_metric(
            StageMetrics(stage="threshold", index=1, total=3, value=0.5,
                         extra={"estimate": 0.11})
        )
        panel.update_metric(
            StageMetrics(stage="threshold", index=2, total=3, value=0.8,
                         extra={"estimate": 0.12})
        )
        panel.reset_progress()
        assert panel.chart_names() == []
        assert panel._history.entries == []

    def test_the_report_button_starts_disabled(self, qapp):
        from src.ui.views.train import TrainPanel

        panel = TrainPanel()
        assert panel._btn_report.isEnabled() is False

    def test_setting_a_report_enables_the_button(self, qapp):
        from src.core.train_report import build_report
        from src.ui.views.train import TrainPanel

        panel = TrainPanel()
        panel.set_report(
            build_report(
                run_id="r", name="n", dataset_dir="d", threshold=0.5, params={},
            )
        )
        assert panel._btn_report.isEnabled() is True

    def test_clearing_the_report_disables_the_button(self, qapp):
        from src.ui.views.train import TrainPanel

        panel = TrainPanel()
        panel.set_report(None)
        assert panel._btn_report.isEnabled() is False


class TestBackboneSelection:
    """The backbone and the feature layers have to agree."""

    def test_every_offered_backbone_exists(self, qapp):
        import dinov3.hub.backbones as bb

        from src.ui.views.train import TrainPanel

        panel = TrainPanel()
        for index in range(panel._backbone_combo.count()):
            key = panel._backbone_combo.itemData(index)
            assert hasattr(bb, key), f"{key} is not installed"

    def test_the_layers_fit_the_backbone(self, qapp):
        from src.core.backbones import get_backbone
        from src.ui.views.train import TrainPanel

        panel = TrainPanel()
        for index in range(panel._backbone_combo.count()):
            key = panel._backbone_combo.itemData(index)
            panel._backbone_combo.setCurrentIndex(index)
            spec = get_backbone(key)
            for layer in panel.get_config().layers:
                assert 0 <= layer < spec.blocks

    def test_switching_the_backbone_changes_the_layers(self, qapp):
        from src.ui.views.train import TrainPanel

        panel = TrainPanel()
        panel._backbone_combo.setCurrentIndex(0)
        big = list(panel.get_config().layers)
        panel._backbone_combo.setCurrentIndex(2)
        small = list(panel.get_config().layers)
        assert big != small
        assert max(small) < max(big)

    def test_the_default_backbone_is_the_biggest(self, qapp):
        from src.core.backbones import DEFAULT_BACKBONE
        from src.ui.views.train import TrainPanel

        panel = TrainPanel()
        assert panel._backbone_combo.currentData() == DEFAULT_BACKBONE

    def test_the_default_layers_are_the_original_selection(self, qapp):
        from src.ui.views.train import TrainPanel

        panel = TrainPanel()
        assert panel.get_config().layers == [7, 15, 23, 31]

    def test_the_status_line_is_filled_in(self, qapp):
        from src.ui.views.train import TrainPanel

        panel = TrainPanel()
        assert panel._backbone_status.text() != "—"

    def test_the_status_says_a_missing_weight_will_be_downloaded(
        self, qapp, tmp_path, monkeypatch,
    ):
        from src.core.backbones import get_backbone
        from src.ui.views.train import TrainPanel

        monkeypatch.setattr(
            "src.ui.views.train._weights_dir", lambda: tmp_path,
        )

        panel = TrainPanel()
        for index in range(panel._backbone_combo.count()):
            key = panel._backbone_combo.itemData(index)
            panel._backbone_combo.setCurrentIndex(index)
            spec = get_backbone(key)
            text = panel._backbone_status.text()

            if spec.auto_downloadable:
                assert "自动下载" in text, f"{key}: {text}"
            else:
                # No mirror means no automatic download — the user has to
                # be told that rather than left waiting for one.
                assert "手动下载" in text, f"{key}: {text}"

    def test_the_status_says_when_the_weights_are_ready(
        self, qapp, tmp_path, monkeypatch,
    ):
        from src.core.backbones import get_backbone
        from src.ui.views.train import TrainPanel

        monkeypatch.setattr(
            "src.ui.views.train._weights_dir", lambda: tmp_path,
        )

        spec = get_backbone("dinov3_vitb16")
        (tmp_path / spec.weights_file).write_bytes(b"x")

        panel = TrainPanel()
        index = panel._backbone_combo.findData("dinov3_vitb16")
        panel._backbone_combo.setCurrentIndex(index)
        assert "已就绪" in panel._backbone_status.text()

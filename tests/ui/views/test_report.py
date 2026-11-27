"""Tests for the training report dialog."""

from src.core.train_report import StageMetrics, build_report


def _report(**overrides):
    payload = {
        "run_id": "run123",
        "name": "连接法兰模型 (50 张)",
        "dataset_dir": "C:/data/连接法兰模型",
        "threshold": 0.7321,
        "params": {"patch_size": 640},
        "metrics": {
            "auroc": 0.9812,
            "tpr": 88.9,
            "fpr": 4.2,
            "normal_count": 8,
            "abnormal_count": 5,
        },
        "history": [
            StageMetrics(stage="prototype", index=1, total=3, value=1024.0,
                         label="已提取的特征块数"),
        ],
        "train_image_count": 50,
        "val_image_count": 8,
        "anomaly_image_count": 5,
        "dataset_summary": "split | 训练 50 张 | 验证 8 张 | 异常 5 张",
        "duration": 123.4,
        "device": "cuda",
    }
    payload.update(overrides)
    return build_report(**payload)


class TestTrainingReportDialog:
    def test_it_opens(self, qapp):
        from src.ui.views.report import TrainingReportDialog

        dialog = TrainingReportDialog(_report())
        assert dialog.windowTitle().startswith("训练报告")

    def test_it_shows_the_metric_table(self, qapp):
        from src.ui.views.report import TrainingReportDialog

        dialog = TrainingReportDialog(_report())
        table = dialog.metric_table()
        assert table.rowCount() >= 4

    def test_the_metrics_are_labelled_friendly(self, qapp):
        from src.ui.views.report import TrainingReportDialog

        dialog = TrainingReportDialog(_report())
        table = dialog.metric_table()
        labels = [table.item(row, 0).text() for row in range(table.rowCount())]
        assert "AUROC" in labels

    def test_an_unknown_metric_is_still_shown(self, qapp):
        from src.ui.views.report import TrainingReportDialog

        report = _report(metrics={"auroc": 0.9, "custom_score": 0.5})
        dialog = TrainingReportDialog(report)
        table = dialog.metric_table()
        labels = [table.item(row, 0).text() for row in range(table.rowCount())]
        assert "custom_score" in labels

    def test_a_report_without_metrics_has_an_empty_table(self, qapp):
        from src.ui.views.report import TrainingReportDialog

        dialog = TrainingReportDialog(_report(metrics={}))
        assert dialog.metric_table().rowCount() == 0

    def test_the_history_is_listed(self, qapp):
        from src.ui.views.report import TrainingReportDialog

        dialog = TrainingReportDialog(_report())
        table = dialog.history_table()
        assert table.rowCount() == 1
        assert table.item(0, 0).text() == "prototype"

    def test_it_opens_with_a_model_folder(self, qapp, tmp_path):
        from src.ui.views.report import TrainingReportDialog

        dialog = TrainingReportDialog(_report(), str(tmp_path))
        assert dialog is not None

    def test_a_report_with_scores_does_not_crash(self, qapp):
        from src.ui.views.report import TrainingReportDialog

        report = _report()
        report.normal_scores = [0.1, 0.2, 0.3]
        report.abnormal_scores = [0.8, 0.9]
        dialog = TrainingReportDialog(report)
        assert dialog is not None

    def test_a_report_with_no_history_does_not_crash(self, qapp):
        from src.ui.views.report import TrainingReportDialog

        dialog = TrainingReportDialog(_report(history=[]))
        assert dialog.history_table().rowCount() == 0

    def test_an_undefined_auroc_row_is_hidden(self, qapp):
        from src.ui.views.report import TrainingReportDialog

        report = _report(
            metrics={"auroc": 0.0, "auroc_defined": 0.0, "tpr": 100.0}
        )
        dialog = TrainingReportDialog(report)
        table = dialog.metric_table()
        labels = [table.item(row, 0).text() for row in range(table.rowCount())]
        assert "AUROC" not in labels
        assert "检出率 (TPR)" in labels


class TestReportCharts:
    """The report draws the same charts the training page does."""

    def test_the_charts_are_built_from_the_history(self, qapp):
        from src.core.train_charts import build_charts
        from src.core.train_report import MetricHistory
        from src.ui.views.report import TrainingReportDialog

        history = [
            StageMetrics(stage="threshold", index=1, total=3, value=0.5,
                         label="当前峰值分数", extra={"estimate": 0.11}),
            StageMetrics(stage="threshold", index=2, total=3, value=0.8,
                         label="当前峰值分数", extra={"estimate": 0.12}),
            StageMetrics(stage="threshold", index=3, total=3, value=0.7321,
                         label="自动阈值",
                         extra={"final": True, "estimate": 0.7321}),
        ]

        dialog = TrainingReportDialog(_report(history=history))
        assert dialog is not None

        # The same derivation the panel uses has to produce the charts.
        mh = MetricHistory()
        mh.entries = list(history)
        names = [c.name for c in build_charts(mh, threshold=0.7321)]
        assert "threshold" in names
        assert "peak" in names

    def test_a_report_without_charts_does_not_crash(self, qapp):
        from src.ui.views.report import TrainingReportDialog

        dialog = TrainingReportDialog(_report(history=[]))
        assert dialog is not None

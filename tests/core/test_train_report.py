"""Tests for the training report layer."""
import json

import pytest

from src.core.train_report import (
    REPORT_JSON,
    REPORT_MARKDOWN,
    MetricHistory,
    StageMetrics,
    TrainReport,
    build_report,
    load_report,
    render_markdown,
    write_report,
)


def _sample_report() -> TrainReport:
    return build_report(
        run_id="run123",
        name="连接法兰模型 (50 张)",
        dataset_dir="C:/data/连接法兰模型",
        threshold=0.7321,
        params={"patch_size": 640, "layers": [7, 15, 23]},
        metrics={"auroc": 0.9812, "tpr": 88.9, "fpr": 4.2},
        history=[
            StageMetrics(stage="prototype", index=1, total=3, value=1024.0,
                         label="已提取的特征块数"),
            StageMetrics(stage="threshold", index=1, total=2, value=0.61,
                         label="当前峰值分数"),
        ],
        train_image_count=50,
        val_image_count=8,
        anomaly_image_count=5,
        dataset_summary="split | 训练 50 张 | 验证 8 张 | 异常 5 张",
        duration=123.4,
        started_at="2026-11-26T10:00:00",
        device="cuda",
        model_size=2 * 1024 * 1024,
    )


class TestStageMetrics:
    def test_roundtrip(self):
        entry = StageMetrics(stage="prototype", index=2, total=10,
                             value=1.5, label="x")
        assert StageMetrics.from_dict(entry.to_dict()) == entry

    def test_a_non_numeric_value_becomes_none(self):
        entry = StageMetrics.from_dict({"stage": "x", "value": "abc"})
        assert entry.value is None

    def test_from_dict_drops_unknown_keys(self):
        entry = StageMetrics.from_dict({"stage": "x", "bogus": 1})
        assert entry.stage == "x"

    def test_the_extras_survive_a_roundtrip(self):
        """The charts read their stage-specific numbers from ``extra``."""
        entry = StageMetrics(
            stage="subsample", index=1, total=4, value=1000.0,
            label="层 7 的记忆库大小",
            extra={"layer": 7, "saturated": True, "cap": 100000},
        )
        restored = StageMetrics.from_dict(entry.to_dict())
        assert restored.extra == entry.extra

    def test_a_non_dict_extra_becomes_an_empty_dict(self):
        entry = StageMetrics.from_dict({"stage": "x", "extra": "nope"})
        assert entry.extra == {}

    def test_extra_defaults_to_an_empty_dict(self):
        assert StageMetrics().extra == {}


class TestTrainReport:
    def test_roundtrip(self):
        report = _sample_report()
        restored = TrainReport.from_dict(report.to_dict())
        assert restored.run_id == report.run_id
        assert restored.metrics == report.metrics
        assert restored.history == report.history
        assert restored.normal_scores == report.normal_scores

    def test_from_dict_sanitizes_dict_fields(self):
        restored = TrainReport.from_dict({"params": "no", "metrics": 3})
        assert restored.params == {}
        assert restored.metrics == {}

    def test_from_dict_keeps_the_score_lists(self):
        restored = TrainReport.from_dict(
            {"normal_scores": [1.0, 2.0], "abnormal_scores": [3.0]}
        )
        assert restored.normal_scores == [1.0, 2.0]
        assert restored.abnormal_scores == [3.0]


class TestMetricHistory:
    def test_starts_empty(self):
        assert MetricHistory().entries == []

    def test_add_appends(self):
        history = MetricHistory()
        history.add(StageMetrics(stage="prototype", index=1, total=2))
        assert len(history.entries) == 1

    def test_clear_resets(self):
        history = MetricHistory()
        history.add(StageMetrics(stage="prototype"))
        history.clear()
        assert history.entries == []

    def test_stage_names_are_unique_and_ordered(self):
        history = MetricHistory()
        history.add(StageMetrics(stage="prototype"))
        history.add(StageMetrics(stage="subsample"))
        history.add(StageMetrics(stage="prototype"))
        assert history.stage_names() == ["prototype", "subsample"]

    def test_values_for_skips_missing_values(self):
        history = MetricHistory()
        history.add(StageMetrics(stage="threshold", value=1.0))
        history.add(StageMetrics(stage="threshold", value=None))
        history.add(StageMetrics(stage="threshold", value=3.0))
        assert history.values_for("threshold") == [1.0, 3.0]

    def test_progress_series_runs_from_zero_towards_one(self):
        history = MetricHistory()
        history.add(StageMetrics(stage="prototype", index=0, total=2))
        history.add(StageMetrics(stage="prototype", index=1, total=2))
        history.add(StageMetrics(stage="subsample", index=1, total=1))
        steps, fractions = history.progress_series()
        assert steps == [1, 2, 3]
        assert fractions[0] == 0.0
        # The prototype stage is only half done, so the run is 2/3 through.
        assert fractions[-1] == pytest.approx(2 / 3)

    def test_progress_series_reaches_one_when_every_stage_finishes(self):
        history = MetricHistory()
        history.add(StageMetrics(stage="prototype", index=2, total=2))
        history.add(StageMetrics(stage="subsample", index=1, total=1))
        _, fractions = history.progress_series()
        assert fractions[-1] == 1.0

    def test_a_stage_is_not_counted_twice(self):
        history = MetricHistory()
        history.add(StageMetrics(stage="prototype", index=1, total=2))
        history.add(StageMetrics(stage="prototype", index=1, total=2))
        history.add(StageMetrics(stage="prototype", index=2, total=2))
        _, fractions = history.progress_series()
        assert fractions[-1] == 1.0

    def test_progress_series_is_empty_without_entries(self):
        assert MetricHistory().progress_series() == ([], [])

    def test_add_stamps_the_elapsed_time(self):
        """Every entry carries a timestamp from the same clock."""
        history = MetricHistory()
        history.add(StageMetrics(stage="prototype", index=1, total=2))
        assert history.entries[0].elapsed > 0

    def test_the_stage_durations_are_the_span_of_each_stage(self):
        history = MetricHistory()
        history.add(StageMetrics(stage="prototype", index=1, total=2, elapsed=1.0))
        history.add(StageMetrics(stage="prototype", index=2, total=2, elapsed=4.0))
        history.add(StageMetrics(stage="threshold", index=1, total=1, elapsed=9.0))

        durations = history.stage_durations()
        assert durations["prototype"] == pytest.approx(3.0)
        assert durations["threshold"] == pytest.approx(0.0)

    def test_the_memory_samples_do_not_count_as_progress(self):
        """The telemetry stream must not make the progress series jump."""
        history = MetricHistory()
        history.add(StageMetrics(stage="prototype", index=1, total=2))
        before = history.progress_series()[1]

        for i in range(10):
            history.add(StageMetrics(stage="memory", index=i + 1, total=0,
                                     value=100.0))

        after = history.progress_series()[1]
        assert after[:len(before)] == before


class TestWriteReport:
    def test_writes_both_files(self, tmp_path):
        write_report(_sample_report(), tmp_path)
        assert (tmp_path / REPORT_JSON).exists()
        assert (tmp_path / REPORT_MARKDOWN).exists()

    def test_the_json_holds_the_whole_report(self, tmp_path):
        write_report(_sample_report(), tmp_path)
        data = json.loads((tmp_path / REPORT_JSON).read_text(encoding="utf-8"))
        assert data["run_id"] == "run123"
        assert data["threshold"] == pytest.approx(0.7321)
        assert data["metrics"]["auroc"] == pytest.approx(0.9812)
        assert len(data["history"]) == 2

    def test_the_markdown_names_the_model_and_the_metrics(self, tmp_path):
        write_report(_sample_report(), tmp_path)
        text = (tmp_path / REPORT_MARKDOWN).read_text(encoding="utf-8")
        assert "连接法兰模型" in text
        assert "AUROC" in text
        assert "0.7321" in text

    def test_it_creates_the_folder(self, tmp_path):
        target = tmp_path / "run" / "nested"
        write_report(_sample_report(), target)
        assert (target / REPORT_JSON).exists()

    def test_a_dict_history_is_written_without_crashing(self, tmp_path):
        # The training worker hands the history over as plain dicts. The
        # report has to accept that shape — it used to raise AttributeError.
        report = build_report(
            run_id="r", name="n", dataset_dir="d", threshold=0.1, params={},
            history=[{"stage": "特征提取", "index": 1, "total": 2, "value": 0.5}],
        )
        write_report(report, tmp_path)
        data = json.loads((tmp_path / REPORT_JSON).read_text(encoding="utf-8"))
        assert data["history"][0]["stage"] == "特征提取"

    def test_a_report_without_metrics_still_renders(self, tmp_path):
        report = build_report(
            run_id="r", name="n", dataset_dir="d", threshold=0.1, params={},
        )
        text = render_markdown(report)
        assert "没有可用的评估指标" in text

    def test_an_undefined_auroc_is_not_shown_as_zero(self):
        report = build_report(
            run_id="r", name="n", dataset_dir="d", threshold=0.1, params={},
            metrics={"auroc": 0.0, "auroc_defined": 0.0, "tpr": 100.0},
        )
        text = render_markdown(report)
        # The row must be gone — a zero would read as "the model scored zero".
        assert "| AUROC |" not in text
        assert "因此不显示该指标" in text

    def test_a_defined_auroc_is_shown(self):
        report = build_report(
            run_id="r", name="n", dataset_dir="d", threshold=0.1, params={},
            metrics={"auroc": 0.98, "auroc_defined": 1.0},
        )
        text = render_markdown(report)
        assert "| AUROC | 0.9800 |" in text

    def test_the_stage_durations_are_listed(self):
        report = build_report(
            run_id="r", name="n", dataset_dir="d", threshold=0.1, params={},
            history=[
                StageMetrics(stage="prototype", index=1, total=3, value=1.0,
                             label="x", elapsed=1.0),
                StageMetrics(stage="prototype", index=2, total=3, value=2.0,
                             label="x", elapsed=5.0),
            ],
        )
        text = render_markdown(report)
        assert "各阶段耗时" in text
        assert "| 特征提取 | 4.0 |" in text

    def test_the_peak_gpu_memory_is_reported(self):
        report = build_report(
            run_id="r", name="n", dataset_dir="d", threshold=0.1, params={},
            history=[
                StageMetrics(stage="memory", index=1, total=0, value=3200.0,
                             label="已分配显存 (MB)", extra={"peak": 3600.0}),
                StageMetrics(stage="memory", index=21, total=0, value=4800.0,
                             label="已分配显存 (MB)", extra={"peak": 5200.0}),
            ],
        )
        text = render_markdown(report)
        assert "峰值显存占用" in text
        assert "5200 MB" in text

    def test_the_memory_samples_are_not_in_the_stage_table(self):
        """The telemetry stream would bury the real stages."""
        report = build_report(
            run_id="r", name="n", dataset_dir="d", threshold=0.1, params={},
            history=[
                StageMetrics(stage="prototype", index=1, total=3, value=1.0,
                             label="x", elapsed=1.0),
                StageMetrics(stage="memory", index=1, total=0, value=3200.0,
                             label="已分配显存 (MB)", elapsed=1.5,
                             extra={"peak": 3600.0}),
            ],
        )
        text = render_markdown(report)
        table = text.split("**各阶段耗时**")[0]
        assert "| memory |" not in table
        assert "| prototype |" in table


class TestLoadReport:
    def test_reads_back_what_was_written(self, tmp_path):
        write_report(_sample_report(), tmp_path)
        loaded = load_report(tmp_path)
        assert loaded is not None
        assert loaded.run_id == "run123"
        assert loaded.metrics["auroc"] == pytest.approx(0.9812)
        assert len(loaded.history) == 2

    def test_returns_none_when_there_is_no_report(self, tmp_path):
        assert load_report(tmp_path) is None

    def test_returns_none_for_a_corrupt_report(self, tmp_path):
        (tmp_path / REPORT_JSON).write_text("{not json", encoding="utf-8")
        assert load_report(tmp_path) is None

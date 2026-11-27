"""Tests for the chart series derived from a training run.

The chart derivation is Qt-free on purpose: the numbers a chart shows
must be verifiable without a QApplication.
"""
import pytest

from src.core.train_charts import (
    CHART_ORDER,
    STAGE_TITLES,
    build_charts,
    durations_chart,
    extract_chart,
    layers_chart,
    memory_chart,
    peak_chart,
    progress_chart,
    threshold_chart,
)
from src.core.train_report import MetricHistory, StageMetrics


def _history() -> MetricHistory:
    """A history that looks like a finished run."""
    history = MetricHistory()

    history.add(StageMetrics(stage="prototype", index=1, total=6, value=120.0,
                             label="已提取的特征块数",
                             extra={"per_layer": {"2": 30, "5": 30}}))
    history.add(StageMetrics(stage="prototype", index=6, total=6, value=720.0,
                             label="已提取的特征块数",
                             extra={"per_layer": {"2": 90, "5": 90}}))

    for i, layer in enumerate((2, 5, 8, 11)):
        history.add(StageMetrics(stage="subsample", index=i + 1, total=4,
                                 value=100000.0,
                                 label=f"层 {layer} 的记忆库大小",
                                 extra={"layer": layer, "saturated": True,
                                        "cap": 100000}))

    for i, (peak, estimate) in enumerate(
        [(0.09, 0.11), (0.13, 0.12), (0.11, 0.125), (0.15, 0.128)]
    ):
        history.add(StageMetrics(stage="threshold", index=i + 1, total=4,
                                 value=peak, label="当前峰值分数",
                                 extra={"estimate": estimate}))

    history.add(StageMetrics(stage="threshold", index=4, total=4,
                             value=0.128, label="自动阈值",
                             extra={"final": True, "estimate": 0.128}))

    return history


class TestProgressChart:
    def test_it_needs_more_than_one_event(self):
        history = MetricHistory()
        history.add(StageMetrics(stage="prototype", index=1, total=2))
        assert progress_chart(history) is None

    def test_it_runs_from_zero_to_one(self):
        chart = progress_chart(_history())
        assert chart is not None
        assert chart.kind == "line"
        ys = chart.series[0].ys
        assert ys[0] < 0.5
        assert ys[-1] <= 1.0

    def test_the_memory_samples_do_not_count_as_progress(self):
        """The telemetry stream must not make the bar jump around."""
        history = _history()
        before = progress_chart(history).series[0].ys

        for i in range(50):
            history.add(StageMetrics(stage="memory", index=i + 1, total=0,
                                     value=100.0))

        after = progress_chart(history).series[0].ys
        assert after[:len(before)] == before


class TestThresholdChart:
    def test_it_is_absent_without_estimates(self):
        history = MetricHistory()
        history.add(StageMetrics(stage="threshold", index=1, total=2, value=0.5))
        assert threshold_chart(history) is None

    def test_it_plots_the_running_estimate(self):
        chart = threshold_chart(_history())
        assert chart is not None
        assert chart.series[0].ys == [0.11, 0.12, 0.125, 0.128]

    def test_the_final_threshold_is_the_marker(self):
        chart = threshold_chart(_history())
        assert chart.reference == pytest.approx(0.128)
        assert chart.reference_label == "最终阈值"

    def test_an_explicit_threshold_wins(self):
        chart = threshold_chart(_history(), threshold=0.5)
        assert chart.reference == pytest.approx(0.5)


class TestPeakChart:
    def test_it_needs_two_samples(self):
        history = MetricHistory()
        history.add(StageMetrics(stage="threshold", index=1, total=2, value=0.5))
        assert peak_chart(history) is None

    def test_the_final_entry_is_not_a_sample(self):
        """The final threshold is not a peak score — it must not be plotted."""
        chart = peak_chart(_history())
        assert chart is not None
        # The four calibration samples, but not the final threshold entry.
        assert len(chart.series[0].ys) == 4
        # The peaks are the samples' own scores, not the threshold.
        assert chart.series[0].ys == [0.09, 0.13, 0.11, 0.15]


class TestExtractChart:
    def test_it_is_absent_without_per_layer_data(self):
        history = MetricHistory()
        history.add(StageMetrics(stage="prototype", index=1, total=2, value=1.0))
        assert extract_chart(history) is None

    def test_it_plots_one_series_per_layer(self):
        chart = extract_chart(_history())
        assert chart is not None
        assert chart.kind == "line"
        assert len(chart.series) == 2
        assert [s.name for s in chart.series] == ["层 2", "层 5"]
        # The cumulative counts grow with the processed images.
        assert chart.series[0].ys == [30.0, 90.0]

    def test_the_layers_are_ordered_numerically(self):
        """Layer 11 must come after layer 5, not after layer 2."""
        history = MetricHistory()
        history.add(StageMetrics(stage="prototype", index=1, total=1,
                                 extra={"per_layer": {"11": 1, "2": 2, "5": 3}}))
        chart = extract_chart(history)
        assert chart is not None
        assert chart.categories == ["2", "5", "11"]


class TestMemoryChart:
    def test_it_is_absent_without_samples(self):
        assert memory_chart(_history()) is None

    def test_it_plots_the_allocation(self):
        history = MetricHistory()
        for i, mb in enumerate((3200.0, 4800.0, 6100.0)):
            history.add(StageMetrics(stage="memory", index=i + 1, total=0,
                                     value=mb, extra={"peak": mb + 400}))
        chart = memory_chart(history)
        assert chart is not None
        assert chart.series[0].ys == [3200.0, 4800.0, 6100.0]
        # The marker shows the peak, not the last sample.
        assert chart.reference == pytest.approx(6500.0)


class TestLayersChart:
    def test_it_is_a_bar_chart_over_the_layers(self):
        chart = layers_chart(_history())
        assert chart is not None
        assert chart.kind == "bar"
        assert chart.categories == ["2", "5", "8", "11"]
        assert chart.series[0].ys == [100000.0] * 4

    def test_it_is_absent_without_subsample_entries(self):
        history = MetricHistory()
        history.add(StageMetrics(stage="prototype", index=1, total=1, value=1.0))
        assert layers_chart(history) is None

    def test_it_marks_the_capacity_ceiling(self):
        """A bar that reaches the cap cannot grow any further."""
        chart = layers_chart(_history())
        assert chart is not None
        assert chart.reference == pytest.approx(100000.0)
        assert chart.reference_label == "容量上限"


class TestDurationsChart:
    def test_it_measures_each_stage(self):
        history = MetricHistory()
        history.add(StageMetrics(stage="prototype", index=1, total=2, elapsed=1.0))
        history.add(StageMetrics(stage="prototype", index=2, total=2, elapsed=4.0))
        history.add(StageMetrics(stage="threshold", index=1, total=1, elapsed=9.0))

        chart = durations_chart(history)
        assert chart is not None
        assert chart.categories == ["特征提取", "阈值标定"]
        assert chart.series[0].ys == [pytest.approx(3.0), pytest.approx(0.0)]


class TestBuildCharts:
    def test_it_returns_the_charts_in_layout_order(self):
        charts = build_charts(_history())
        names = [c.name for c in charts]
        ranks = [CHART_ORDER.index(n) for n in names]
        assert ranks == sorted(ranks)

    def test_an_empty_history_produces_no_charts(self):
        assert build_charts(MetricHistory()) == []

    def test_the_titles_are_readable(self):
        for chart in build_charts(_history()):
            assert chart.title
            assert chart.title in chart.title  # sanity
        assert STAGE_TITLES["prototype"] == "特征提取"

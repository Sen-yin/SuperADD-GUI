"""Tests for the scrollable chart grid.

The chart area has to be scrollable: a finished run has seven charts and
the page they sit on does not have room for all of them. Without a
scrollbar the bottom charts would be silently unreachable.
"""
import pytest

from src.core.train_charts import Chart, ChartSeries
from src.ui.charts import ChartGrid


def _chart(name: str) -> Chart:
    """A simple line chart."""
    return Chart(
        name=name,
        title=name,
        x_label="x",
        y_label="y",
        kind="line",
        series=[ChartSeries("s", [0.0, 1.0], [0.0, 1.0])],
    )


class TestChartGrid:
    def test_it_holds_the_charts_it_was_given(self, qapp):
        grid = ChartGrid(columns=2)
        grid.set_charts([_chart("a"), _chart("b")])
        assert grid.chart_names() == ["a", "b"]

    def test_it_scrolls_when_the_charts_do_not_fit(self, qapp):
        """The charts are taller than the viewport, so the area scrolls."""
        grid = ChartGrid(columns=2)
        # Many charts stacked in one column is far taller than any
        # viewport the page can offer.
        grid.set_charts([_chart(f"c{i}") for i in range(10)])
        grid.show()
        grid.resize(600, 200)
        qapp.processEvents()

        scroll = grid._scroll
        assert scroll.widget().height() > scroll.viewport().height()
        assert scroll.verticalScrollBar().maximum() > 0

    def test_the_scrolled_content_reaches_the_bottom(self, qapp):
        """Scrolling to the end must bring the last chart into view."""
        grid = ChartGrid(columns=2)
        grid.set_charts([_chart(f"c{i}") for i in range(10)])
        grid.show()
        grid.resize(600, 200)
        qapp.processEvents()

        bar = grid._scroll.verticalScrollBar()
        bar.setValue(bar.maximum())
        qapp.processEvents()

        last = grid._widgets["c9"]
        viewport = grid._scroll.viewport()
        bottom = last.mapTo(viewport, last.rect().bottomLeft())
        assert bottom.y() <= viewport.height()

    def test_it_removes_the_charts_that_are_gone(self, qapp):
        grid = ChartGrid(columns=2)
        grid.set_charts([_chart("a"), _chart("b")])
        grid.set_charts([_chart("a")])
        assert grid.chart_names() == ["a"]

    def test_the_charts_keep_their_order(self, qapp):
        """Reordering the charts must reorder the grid."""
        grid = ChartGrid(columns=2)
        grid.set_charts([_chart("a"), _chart("b"), _chart("c")])
        grid.set_charts([_chart("c"), _chart("a"), _chart("b")])
        assert grid.chart_names() == ["c", "a", "b"]

    def test_it_can_be_emptied(self, qapp):
        grid = ChartGrid(columns=2)
        grid.set_charts([_chart("a")])
        grid.set_charts([])
        assert grid.chart_names() == []


class TestRenderChart:
    def test_a_missing_pyqtgraph_does_not_break_the_grid(self, qapp, monkeypatch):
        """A chart that cannot be drawn must not take the page down."""
        import builtins

        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "pyqtgraph":
                raise ImportError("no pyqtgraph")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)

        grid = ChartGrid(columns=2)
        grid.set_charts([_chart("a")])
        # The chart was skipped, but the grid is still alive.
        assert grid.chart_names() == []


@pytest.mark.parametrize("kind", ["line", "bar"])
def test_both_chart_kinds_render(qapp, kind):
    from src.ui.charts import render_chart

    chart = Chart(
        name="x",
        title="t",
        kind=kind,
        series=[ChartSeries("s", [0.0, 1.0], [1.0, 2.0])],
        categories=["a", "b"],
    )
    widget = render_chart(chart)
    assert widget is not None

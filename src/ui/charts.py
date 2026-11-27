"""Chart rendering — turns a :class:`~src.core.train_charts.Chart` into a widget.

Both the training panel and the report dialog draw charts, and they have
to look the same: the live chart and the saved report are two views of
one run, and a difference between them would be a bug the user cannot
see the cause of.

So the rendering lives here, and the numbers come from
:mod:`src.core.train_charts`, which is Qt-free and unit-testable.

The grid scrolls. A finished run has seven charts, and neither the
training page nor the report dialog has room for all of them at once —
without a scrollbar the bottom charts would be silently unreachable.
"""

from __future__ import annotations

import logging

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QFrame,
    QGridLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from src.core.train_charts import Chart, ChartSeries
from src.ui.theme import PALETTE, text_style

logger = logging.getLogger(__name__)


def render_chart(chart: Chart) -> QWidget | None:
    """Render one chart.

    Returns ``None`` when pyqtgraph is unavailable — a missing chart must
    never break the page it sits on.
    """
    try:
        import pyqtgraph as pg
    except ImportError:
        logger.info("pyqtgraph not available; skipping the %s chart", chart.name)
        return None

    widget = pg.PlotWidget(title=chart.title)
    widget.showGrid(x=True, y=True, alpha=0.2)
    widget.setMinimumHeight(140)
    if chart.x_label:
        widget.setLabel("bottom", chart.x_label)
    if chart.y_label:
        widget.setLabel("left", chart.y_label)

    if chart.kind == "bar":
        _draw_bars(pg, widget, chart)
    else:
        _draw_lines(pg, widget, chart)

    _draw_reference(pg, widget, chart)

    if len(chart.series) > 1:
        widget.addLegend(offset=(-10, 10))

    return widget


def _draw_lines(pg, widget, chart: Chart) -> None:
    """Draw the chart's series as lines."""
    for series in chart.series:
        if not series.ys:
            continue
        widget.plot(
            series.xs, series.ys,
            pen=pg.mkPen(_color(series.color), width=2),
            name=series.name,
        )


def _draw_bars(pg, widget, chart: Chart) -> None:
    """Draw the chart's series as bars.

    The bars are labelled with the category names, which is what makes a
    per-layer or per-stage bar chart readable — the x-axis numbers alone
    would not say which layer a bar belongs to.
    """
    for series in chart.series:
        if not series.ys:
            continue
        bars = pg.BarGraphItem(
            x=list(range(len(series.ys))),
            height=list(series.ys),
            width=0.6,
            brush=_brush(series.color),
            pen=pg.mkPen(_color(series.color), width=1),
        )
        widget.addItem(bars)

        for index, (x, y) in enumerate(zip(series.xs, series.ys)):
            label = (
                chart.categories[index]
                if index < len(chart.categories) else str(x)
            )
            text = pg.TextItem(str(label), color=PALETTE["text_muted"], anchor=(0.5, 1.2))
            text.setPos(x, 0)
            widget.addItem(text)

    # The categories are written below the bars, so the axis itself only
    # needs to show the range.
    widget.getAxis("bottom").setTicks([])


def _draw_reference(pg, widget, chart: Chart) -> None:
    """Draw the horizontal marker line, e.g. the final threshold."""
    if chart.reference is None:
        return

    # The dash style comes from Qt, not from pyqtgraph — pyqtgraph has no
    # dash constants of its own.
    from PyQt5.QtCore import Qt

    pen = pg.mkPen(PALETTE["danger"], width=2)
    pen.setStyle(Qt.DashLine)
    line = pg.InfiniteLine(pos=chart.reference, angle=0, pen=pen)
    widget.addItem(line)

    if chart.reference_label:
        # ``InfiniteLine`` has no label support in every pyqtgraph
        # version, so the label is drawn as a separate text item.
        label = pg.TextItem(
            chart.reference_label, color=PALETTE["danger"], anchor=(0, 1)
        )
        label.setPos(chart.reference, 0)
        widget.addItem(label)


def _color(key: str) -> str:
    """The palette colour for a series."""
    return PALETTE.get(key, PALETTE["primary"])


def _brush(key: str):
    """A translucent fill for a bar series."""
    import pyqtgraph as pg

    return pg.mkBrush(_color(key), alpha=170)


class ChartGrid(QWidget):
    """A scrollable grid of charts.

    The charts are laid out in rows of two. A chart that appears mid-run
    (the GPU-memory chart only exists on a GPU) takes the next free slot
    rather than reshuffling the ones already on screen.

    The grid scrolls: a finished run has seven charts, and the page they
    sit on simply does not have room for all of them at once. Without a
    scrollbar the bottom charts would be silently unreachable — the user
    would never know they existed.
    """

    def __init__(self, columns: int = 2, parent=None):
        super().__init__(parent)
        self._columns = max(1, columns)

        #: The rendered widgets, keyed by the chart name.
        self._widgets: dict[str, QWidget] = {}

        #: The chart names in layout order.
        self._order: list[str] = []

        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.NoFrame)
        # The charts have to be free to be taller than the viewport — that
        # is what makes the scrollbar appear.
        self._scroll.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        # A scroll area's minimum size normally follows its content, which
        # would make the pane as tall as all the charts stacked up. The
        # whole point of the scroll area is that it can be shorter than
        # its content, so the minimum is pinned down here.
        self._scroll.setMinimumHeight(120)

        self._content = QWidget()
        self._layout = QGridLayout(self._content)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(8)
        self._layout.setAlignment(Qt.AlignTop)

        self._scroll.setWidget(self._content)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self._scroll)

    def set_charts(self, charts: list[Chart]) -> None:
        """Show the given charts, creating or updating their widgets.

        Widgets for charts that are no longer present are removed, so the
        grid never shows a stale curve.
        """
        wanted = {c.name for c in charts}

        for name in list(self._widgets):
            if name not in wanted:
                self._remove(name)

        for index, chart in enumerate(charts):
            widget = self._widgets.get(chart.name)
            if widget is None:
                widget = render_chart(chart)
                if widget is None:
                    continue
                self._widgets[chart.name] = widget
            else:
                _redraw(widget, chart)

        # Keep the widgets in the layout order the charts come in. The
        # items are taken out first rather than moved one by one, because
        # a grid layout has no "remove row" and re-adding a widget that
        # is already in the grid leaves the old cell behind.
        while self._layout.takeAt(0) is not None:
            pass
        for index, chart in enumerate(charts):
            widget = self._widgets.get(chart.name)
            if widget is None:
                continue
            self._layout.addWidget(widget, index // self._columns, index % self._columns)

        #: The names in layout order, so the grid can report what the user
        #: actually sees rather than the order the widgets were created in.
        self._order = [c.name for c in charts if c.name in self._widgets]

    def chart_names(self) -> list[str]:
        """The names of the charts currently on screen, in layout order."""
        return list(self._order)

    def _remove(self, name: str) -> None:
        """Take a chart off the grid."""
        widget = self._widgets.pop(name, None)
        if widget is None:
            return
        if name in self._order:
            self._order.remove(name)
        self._layout.removeWidget(widget)
        widget.setParent(None)
        widget.deleteLater()


def _redraw(widget: QWidget, chart: Chart) -> None:
    """Update an existing chart widget with new data."""
    try:
        import pyqtgraph as pg
    except ImportError:
        return

    if not isinstance(widget, pg.PlotWidget):
        return

    # Clear the old items and redraw from scratch. Rebuilding the data is
    # cheap next to the training it describes, and it keeps the drawing
    # code in one place.
    widget.clear()
    if chart.x_label:
        widget.setLabel("bottom", chart.x_label)
    if chart.y_label:
        widget.setLabel("left", chart.y_label)

    if chart.kind == "bar":
        _draw_bars(pg, widget, chart)
    else:
        _draw_lines(pg, widget, chart)

    _draw_reference(pg, widget, chart)

    if len(chart.series) > 1:
        widget.addLegend(offset=(-10, 10))


def empty_notice(text: str) -> QWidget:
    """A placeholder shown when there is nothing to chart yet."""
    holder = QWidget()
    layout = QVBoxLayout(holder)
    layout.setContentsMargins(0, 0, 0, 0)
    label = QLabel(text)
    label.setStyleSheet(text_style("hint"))
    label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
    layout.addWidget(label)
    return holder


__all__ = ["Chart", "ChartGrid", "ChartSeries", "empty_notice", "render_chart"]

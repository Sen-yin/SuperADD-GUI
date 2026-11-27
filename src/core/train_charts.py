"""Chart series derived from a training run — Qt-free.

The training panel draws live charts while a run is in progress and the
report dialog draws the same charts once the run is over. Both views read
their numbers from here, so the live chart and the saved report can never
tell different stories — and the derivation is testable without a
QApplication.

The charts answer the questions a user actually has while a SuperADD run
is going on:

* **总体进度** — how far along the whole run is, across all stages.
* **阈值收敛** — how the auto-detected threshold settles. The final value
  is the ``threshold_percentile`` of *every* anomaly-map pixel, so the
  running estimate has to accumulate pixels too.
* **标定样本峰值分数** — how the per-image peak scores spread across the
  calibration set.
* **显存占用** — how much GPU memory the backbone and the memory bank
  actually need.
* **各层记忆库大小** — whether the memory bank saturated at
  ``max_database_size`` for every feature layer.
* **各阶段耗时** — where the wall-clock time went.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from src.core.train_report import MEMORY_STAGE, STAGE_TITLES, MetricHistory

logger = logging.getLogger(__name__)

#: Re-exported so the views can import the titles from either module.
__all__ = [
    "CHART_ORDER",
    "MEMORY_STAGE",
    "STAGE_TITLES",
    "Chart",
    "ChartSeries",
    "build_charts",
    "durations_chart",
    "extract_chart",
    "layers_chart",
    "memory_chart",
    "peak_chart",
    "progress_chart",
    "threshold_chart",
]

#: The order the charts are laid out in, so a chart never moves when a
#: new one appears mid-run.
CHART_ORDER: tuple[str, ...] = (
    "progress",
    "threshold",
    "peak",
    "extract",
    "memory",
    "layers",
    "durations",
)

#: The colours used for the per-layer series, cycled through when there
#: are more layers than colours.
_LAYER_COLORS: tuple[str, ...] = (
    "primary",
    "teal",
    "warning",
    "violet",
    "success",
    "danger",
)


@dataclass
class ChartSeries:
    """One named sequence of points inside a chart.

    Attributes:
        name: The series name, shown in the legend.
        xs: The x values.
        ys: The y values.
        color: A key into the theme's palette.
    """

    name: str
    xs: list[float] = field(default_factory=list)
    ys: list[float] = field(default_factory=list)
    color: str = "primary"


@dataclass
class Chart:
    """A chart ready to be rendered.

    Attributes:
        name: A stable identifier, so the view can keep the widget alive
            across updates.
        title: The chart title.
        x_label: The bottom axis label.
        y_label: The left axis label.
        kind: ``"line"`` or ``"bar"``.
        series: The data series.
        categories: The x-axis labels, for bar charts.
        reference: A horizontal marker line, e.g. the final threshold.
        reference_label: What the marker line means.
    """

    name: str
    title: str
    x_label: str = ""
    y_label: str = ""
    kind: str = "line"
    series: list[ChartSeries] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    reference: float | None = None
    reference_label: str = ""


# ── Individual charts ──────────────────────────────────────────────────────


def progress_chart(history: MetricHistory) -> Chart | None:
    """The overall completion of the run, from 0 to 1.

    The progress bar cannot use this — the run's total step count is only
    known once every stage has reported at least once — but the chart can,
    and it is the honest picture of "how far along are we".
    """
    steps, fractions = history.progress_series()
    if len(steps) < 2:
        return None
    return Chart(
        name="progress",
        title="总体进度",
        x_label="进度事件",
        y_label="完成比例",
        kind="line",
        series=[ChartSeries("完成比例", list(steps), list(fractions), "primary")],
    )


def threshold_chart(
    history: MetricHistory, threshold: float | None = None
) -> Chart | None:
    """How the auto-detected threshold converges.

    The running estimate is the ``threshold_percentile`` of every anomaly
    pixel seen so far, scaled by the safety factor — the same formula the
    final threshold uses, applied to the pixels collected so far.

    The run's *final* entry is left out: it repeats the last calibration
    sample's estimate at the same x position, and plotting it would put
    two points on top of each other.
    """
    entries = [
        e for e in history.entries
        if e.stage == "threshold" and not e.extra.get("final")
    ]
    points = [
        (float(e.index), e.extra["estimate"])
        for e in entries
        if e.extra.get("estimate") is not None
    ]
    if not points:
        return None

    reference = _final_threshold(history, threshold)
    return Chart(
        name="threshold",
        title="阈值收敛",
        x_label="标定样本",
        y_label="分数",
        kind="line",
        series=[ChartSeries("阈值估计", [p[0] for p in points], [p[1] for p in points], "warning")],
        reference=reference,
        reference_label="最终阈值",
    )


def peak_chart(history: MetricHistory) -> Chart | None:
    """The peak anomaly score of every calibration image.

    A wide spread means the calibration set is not homogeneous, which is
    exactly what the running threshold has to cope with.
    """
    entries = [
        e for e in history.entries
        if e.stage == "threshold" and e.value is not None and not e.extra.get("final")
    ]
    if len(entries) < 2:
        return None
    return Chart(
        name="peak",
        title="标定样本峰值分数",
        x_label="标定样本",
        y_label="峰值分数",
        kind="line",
        series=[
            ChartSeries(
                "峰值分数",
                [float(e.index) for e in entries],
                [float(e.value) for e in entries],
                "danger",
            )
        ],
    )


def extract_chart(history: MetricHistory) -> Chart | None:
    """The per-layer feature-patch counts as they accumulate.

    The trainer records how many patches each feature layer has produced
    so far. Which layers actually contribute to the memory bank — and how
    unevenly they contribute — is worth seeing: a layer that contributes
    almost nothing is a layer the user is paying to compute for nothing.
    """
    entries = [
        e for e in history.entries
        if e.stage == "prototype" and isinstance(e.extra.get("per_layer"), dict)
    ]
    if not entries:
        return None

    # The last entry holds the cumulative counts for every layer, so the
    # per-layer totals need only be read once.
    per_layer = entries[-1].extra["per_layer"]
    if not per_layer:
        return None

    categories = sorted(per_layer, key=lambda k: int(k))

    # How many patches each layer has produced over time, so the growth
    # of the layers can be compared.
    series: list[ChartSeries] = []
    for layer in categories:
        xs: list[float] = []
        ys: list[float] = []
        for entry in entries:
            counts = entry.extra["per_layer"]
            if layer not in counts:
                continue
            xs.append(float(entry.index))
            ys.append(float(counts[layer]))
        if xs:
            series.append(ChartSeries(f"层 {layer}", xs, ys, _LAYER_COLORS[len(series) % len(_LAYER_COLORS)]))

    if not series:
        return None

    return Chart(
        name="extract",
        title="各层特征提取量",
        x_label="已处理图像数",
        y_label="特征块数",
        kind="line",
        series=series,
        categories=categories,
    )


def memory_chart(history: MetricHistory) -> Chart | None:
    """The GPU memory the run needs.

    Only meaningful on a GPU — a CPU run has no memory samples at all, so
    the chart simply does not appear.
    """
    entries = [
        e for e in history.entries
        if e.stage == MEMORY_STAGE and e.value is not None
    ]
    if len(entries) < 2:
        return None

    peak = max(
        float(e.extra.get("peak", e.value)) for e in entries
    )
    return Chart(
        name="memory",
        title="显存占用",
        x_label="采样点",
        y_label="MB",
        kind="line",
        series=[
            ChartSeries(
                "已分配显存",
                [float(e.index) for e in entries],
                [float(e.value) for e in entries],
                "violet",
            )
        ],
        reference=peak,
        reference_label="峰值",
    )


def layers_chart(history: MetricHistory) -> Chart | None:
    """The memory-bank size of every feature layer.

    When a layer hits ``max_database_size`` the bank is saturated, and a
    larger one would not help — the chart makes that visible.
    """
    entries = [
        e for e in history.entries
        if e.stage == "subsample" and e.value is not None
    ]
    if not entries:
        return None

    categories: list[str] = []
    values: list[float] = []
    cap: float | None = None
    for entry in entries:
        layer = entry.extra.get("layer")
        categories.append(str(int(layer)) if layer is not None else str(entry.index))
        values.append(float(entry.value))
        if cap is None and entry.extra.get("cap") is not None:
            cap = float(entry.extra["cap"])

    return Chart(
        name="layers",
        title="各层记忆库大小",
        x_label="特征层",
        y_label="向量数",
        kind="bar",
        series=[ChartSeries("记忆库大小", list(range(len(values))), values, "teal")],
        categories=categories,
        # The cap is the line a saturated bar reaches — a bar that touches
        # it cannot grow any further, no matter how large the bank is set.
        reference=cap,
        reference_label="容量上限",
    )


def durations_chart(history: MetricHistory) -> Chart | None:
    """How long each stage took.

    The entries carry the elapsed time since the run started, so a stage's
    duration is the span between its first and its last entry.
    """
    spans: dict[str, list[float]] = {}
    for entry in history.entries:
        if entry.stage == MEMORY_STAGE:
            continue
        spans.setdefault(entry.stage, []).append(entry.elapsed)

    stages: list[str] = []
    seconds: list[float] = []
    for stage in ("prototype", "subsample", "threshold"):
        stamps = spans.get(stage)
        if not stamps:
            continue
        stages.append(stage)
        seconds.append(max(stamps) - min(stamps))

    if not stages:
        return None

    return Chart(
        name="durations",
        title="各阶段耗时",
        x_label="阶段",
        y_label="秒",
        kind="bar",
        series=[ChartSeries("耗时", list(range(len(seconds))), seconds, "success")],
        categories=[STAGE_TITLES.get(s, s) for s in stages],
    )


# ── The public entry point ─────────────────────────────────────────────────


def build_charts(
    history: MetricHistory, threshold: float | None = None
) -> list[Chart]:
    """Every chart that can be drawn for a run, in layout order.

    Args:
        history: The run's metric history.
        threshold: The final threshold, when the caller knows it. It is
            used as the marker line on the convergence chart.

    Returns:
        The charts that have enough data to be drawn.
    """
    builders = (
        progress_chart,
        threshold_chart,
        peak_chart,
        extract_chart,
        memory_chart,
        layers_chart,
        durations_chart,
    )

    charts: list[Chart] = []
    for builder in builders:
        try:
            if builder is threshold_chart:
                chart = builder(history, threshold)
            else:
                chart = builder(history)
        except Exception as exc:  # noqa: BLE001 - a broken chart must not break the UI
            logger.warning("Could not build the %s chart: %s", builder.__name__, exc)
            continue
        if chart is None:
            continue
        charts.append(chart)

    charts.sort(key=lambda c: _chart_rank(c.name))
    return charts


def _chart_rank(name: str) -> int:
    """Where a chart belongs in the layout order."""
    try:
        return CHART_ORDER.index(name)
    except ValueError:
        return len(CHART_ORDER)


def _final_threshold(
    history: MetricHistory, override: float | None = None
) -> float | None:
    """The run's final threshold, from the history or the caller."""
    if override is not None:
        return float(override)
    for entry in reversed(history.entries):
        if entry.stage == "threshold" and entry.extra.get("final"):
            return float(entry.value) if entry.value is not None else None
    return None

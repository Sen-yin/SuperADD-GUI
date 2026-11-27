"""Training report dialog — shows what a finished training run produced.

Mirrors the ``autolabel-dock`` project's model-detail experience, but for
anomaly detection: the headline metrics (AUROC, TPR, FPR), the score
distribution of the hold-out set, the training curves and the parameters
the run used.

The dialog is read-only — it is a *report*, not an editor. The buttons
let the user open the artifact folder or the Markdown file.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from src.core.train_report import TrainReport
from src.ui.charts import empty_notice
from src.ui.icons import icon
from src.ui.theme import PALETTE, set_button_role, text_style

logger = logging.getLogger(__name__)

#: The metric keys shown in the headline table, in display order.
METRIC_ROWS: tuple[tuple[str, str, str], ...] = (
    ("auroc", "AUROC", "{:.4f}"),
    ("tpr", "检出率 (TPR)", "{:.1f}%"),
    ("fpr", "误报率 (FPR)", "{:.1f}%"),
    ("threshold", "检测阈值", "{:.4f}"),
    ("normal_count", "正常样本数", "{:.0f}"),
    ("abnormal_count", "异常样本数", "{:.0f}"),
)


class TrainingReportDialog(QDialog):
    """Shows the report of one training run.

    Args:
        report: The report to display.
        model_dir: The model's artifact folder, used by the "open" buttons.
        parent: Optional Qt parent.
    """

    def __init__(self, report: TrainReport, model_dir: str = "", parent=None):
        super().__init__(parent)
        self._report = report
        self._model_dir = Path(model_dir) if model_dir else Path()

        self.setWindowTitle(f"训练报告 · {report.name or report.run_id}")
        self.resize(900, 700)
        self._init_ui()

    # ── Public API ───────────────────────────────────────────────────────
    def metric_table(self) -> QTableWidget:
        """The table holding the headline metrics."""
        return self._metric_table_widget

    def history_table(self) -> QTableWidget:
        """The table holding the per-stage history."""
        return self._history_table_widget

    # ── UI ───────────────────────────────────────────────────────────────
    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        layout.addWidget(self._build_summary())

        # Three resizable panes: the headline metrics, the per-stage
        # table and the charts. The charts need room of their own — they
        # are the summary of the run, and a table with a few dozen rows
        # would otherwise squeeze them out of the window.
        splitter = QSplitter(Qt.Vertical)
        splitter.addWidget(self._build_metrics())
        splitter.addWidget(self._build_history())
        splitter.addWidget(self._build_charts_box())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 2)
        splitter.setSizes([180, 150, 420])
        layout.addWidget(splitter, 1)

        layout.addWidget(self._build_footer())

    def _build_summary(self) -> QWidget:
        """The headline block: name, dataset, threshold and timing."""
        box = QGroupBox("训练概要")
        form = QFormLayout(box)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)

        report = self._report

        name = QLabel(report.name or report.run_id or "—")
        name.setStyleSheet(text_style("body"))

        dataset = QLabel(report.dataset_dir or "—")
        dataset.setStyleSheet(text_style("mono"))
        dataset.setWordWrap(True)
        dataset.setTextInteractionFlags(Qt.TextSelectableByMouse)

        summary = QLabel(report.dataset_summary or "—")
        summary.setStyleSheet(text_style("hint"))
        summary.setWordWrap(True)

        threshold = QLabel(f"{report.threshold:.4f}")
        threshold.setStyleSheet(text_style("body"))

        samples = QLabel(
            f"训练 {report.train_image_count} 张 / 留出 {report.val_image_count} 张 / "
            f"异常 {report.anomaly_image_count} 张"
        )
        samples.setStyleSheet(text_style("body"))
        samples.setWordWrap(True)

        timing = QLabel(
            f"{report.duration:.1f} 秒"
            + (f" · {report.device}" if report.device else "")
            + (f" · {report.model_size / (1024 * 1024):.1f} MB"
               if report.model_size else "")
        )
        timing.setStyleSheet(text_style("body"))

        form.addRow("模型", name)
        form.addRow("数据集", dataset)
        form.addRow("数据集结构", summary)
        form.addRow("自动阈值", threshold)
        form.addRow("样本数量", samples)
        form.addRow("耗时 / 设备", timing)
        return box

    def _build_metrics(self) -> QWidget:
        """The metric table plus a score-distribution plot."""
        box = QGroupBox("评估指标")
        layout = QVBoxLayout(box)

        metrics = self._report.metrics or {}
        table = QTableWidget(0, 2)
        self._metric_table_widget = table
        table.setHorizontalHeaderLabels(["指标", "数值"])
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        table.setSelectionMode(QTableWidget.NoSelection)
        table.setMaximumHeight(150)
        table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        auroc_defined = metrics.get("auroc_defined", 1.0)

        rows = [
            (label, fmt.format(metrics[key]))
            for key, label, fmt in METRIC_ROWS
            if key in metrics and not (key == "auroc" and not auroc_defined)
        ]
        # Any metric the run recorded but the table does not know about is
        # still shown — a report should never silently drop a number.
        known = {key for key, _, _ in METRIC_ROWS}
        for key, value in metrics.items():
            if key not in known and key != "auroc_defined":
                rows.append((key, f"{value:.4f}"))

        table.setRowCount(len(rows))
        for row, (label, value) in enumerate(rows):
            name_item = QTableWidgetItem(label)
            value_item = QTableWidgetItem(value)
            value_item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            table.setItem(row, 0, name_item)
            table.setItem(row, 1, value_item)

        layout.addWidget(table)

        if metrics and not auroc_defined:
            hint = QLabel(
                "AUROC 需要同时有正常样本和缺陷样本才能计算，"
                "本次评估只有其中一类，因此不显示该指标。"
            )
            hint.setStyleSheet(text_style("hint"))
            hint.setWordWrap(True)
            layout.addWidget(hint)

        if not metrics:
            hint = QLabel(
                "本次训练没有评估指标：数据集中没有留出集或已知缺陷样本，"
                "因此无法计算检出率与误报率。"
            )
            hint.setStyleSheet(text_style("hint"))
            hint.setWordWrap(True)
            layout.addWidget(hint)

        plot = self._build_score_plot()
        if plot is not None:
            layout.addWidget(plot, 1)

        return box

    def _build_score_plot(self) -> QWidget | None:
        """A histogram of the hold-out scores, split by normal/abnormal.

        Returns ``None`` when pyqtgraph is unavailable or there is nothing
        to plot — a missing chart must not break the report.
        """
        try:
            import pyqtgraph as pg
        except ImportError:
            logger.info("pyqtgraph not available; skipping the score plot")
            return None

        normal = self._report.normal_scores or []
        abnormal = self._report.abnormal_scores or []
        if not normal and not abnormal:
            return None

        widget = pg.PlotWidget(title="留出集分数分布")
        widget.setLabel("bottom", "峰值异常分数")
        widget.setLabel("left", "图像数量")
        widget.showGrid(x=True, y=True, alpha=0.2)

        # The histogram needs explicit bin edges, otherwise pyqtgraph cannot
        # line the normal and abnormal series up on a shared axis.
        all_scores = list(normal) + list(abnormal)
        if all_scores:
            low, high = min(all_scores), max(all_scores)
            if high <= low:
                high = low + 1e-6
            bins = 20
            edges = [low + (high - low) * i / bins for i in range(bins + 1)]

            if normal:
                counts, _ = np.histogram(normal, bins=edges)
                widget.plot(
                    edges, counts, stepMode="center",
                    pen=pg.mkPen(PALETTE["primary"], width=2),
                    brush=pg.mkBrush(PALETTE["primary"], alpha=90),
                    fillLevel=0,
                    name="正常",
                )
            if abnormal:
                counts, _ = np.histogram(abnormal, bins=edges)
                widget.plot(
                    edges, counts, stepMode="center",
                    pen=pg.mkPen(PALETTE["danger"], width=2),
                    brush=pg.mkBrush(PALETTE["danger"], alpha=90),
                    fillLevel=0,
                    name="异常",
                )

        threshold = self._report.threshold
        if threshold:
            line = pg.InfiniteLine(
                pos=threshold, angle=0, pen=pg.mkPen(PALETTE["warning"], width=2)
            )
            # ``InfiniteLine`` has no label support in every pyqtgraph
            # version, so the label is drawn as a separate text item.
            label = pg.TextItem("阈值", color=PALETTE["warning"], anchor=(0, 1))
            label.setPos(threshold, 0)
            widget.addItem(line)
            widget.addItem(label)

        widget.addLegend(offset=(-10, 10))
        return widget

    def _build_history(self) -> QWidget:
        """The per-stage history table and the training curves."""
        box = QGroupBox("训练过程")
        layout = QVBoxLayout(box)

        history = self._report.history or []
        table = QTableWidget(0, 5)
        self._history_table_widget = table
        table.setHorizontalHeaderLabels(["阶段", "步骤", "数值", "说明", "耗时(s)"])
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        table.setAlternatingRowColors(True)

        table.setRowCount(len(history))
        for row, entry in enumerate(history):
            value = "—" if entry.value is None else f"{entry.value:.4f}"
            cells = [
                entry.stage,
                f"{entry.index}/{entry.total}",
                value,
                entry.label,
                f"{entry.elapsed:.1f}",
            ]
            for col, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if col == 2:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                table.setItem(row, col, item)

        # The table scrolls on its own, so a long run does not push the
        # charts out of the window.
        layout.addWidget(table, 1)

        return box

    def _build_charts_box(self) -> QWidget:
        """The pane that holds the training charts.

        It is a pane of its own rather than a part of the history box, so
        the user can drag it to whatever size the charts need.
        """
        box = QGroupBox("训练图表")

        curves = self._build_curves()
        if curves is None:
            layout = QVBoxLayout(box)
            layout.addWidget(empty_notice("这次运行没有可用的图表数据。"))
        else:
            layout = QVBoxLayout(box)
            layout.addWidget(curves)
        return box

    def _build_curves(self) -> QWidget | None:
        """The training charts, one grid for the whole run.

        The same renderer draws these as the live charts on the training
        page, so the report and the live view can never disagree.
        """
        from src.core.train_charts import build_charts
        from src.core.train_report import MetricHistory
        from src.ui.charts import ChartGrid

        history = MetricHistory()
        history.entries = list(self._report.history or [])

        charts = build_charts(history, threshold=self._report.threshold)
        if not charts:
            return None

        grid = ChartGrid(columns=2)
        grid.set_charts(charts)
        return grid

    def _build_footer(self) -> QWidget:
        """The button row."""
        row = QHBoxLayout()

        info = QLabel(
            f"报告已保存到：{self._model_dir}" if str(self._model_dir) else ""
        )
        info.setStyleSheet(text_style("hint"))
        info.setWordWrap(True)
        row.addWidget(info, 1)

        btn_open = QPushButton(icon("folder"), "打开模型目录")
        set_button_role(btn_open, "ghost")
        btn_open.clicked.connect(self._open_model_dir)
        row.addWidget(btn_open)

        btn_md = QPushButton("查看 Markdown 报告")
        set_button_role(btn_md, "ghost")
        btn_md.clicked.connect(self._open_markdown)
        row.addWidget(btn_md)

        btn_close = QPushButton("关闭")
        set_button_role(btn_close, "primary")
        btn_close.clicked.connect(self.accept)
        row.addWidget(btn_close)
        return _wrap(row)

    # ── Actions ──────────────────────────────────────────────────────────
    def _open_model_dir(self) -> None:
        """Open the model's artifact folder in the file manager."""
        if not self._model_dir.exists():
            return
        try:
            if sys.platform.startswith("win"):
                os.startfile(str(self._model_dir))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(self._model_dir)])
            else:
                subprocess.Popen(["xdg-open", str(self._model_dir)])
        except OSError as exc:
            logger.warning("Failed to open the model folder: %s", exc)

    def _open_markdown(self) -> None:
        """Show the Markdown report in a read-only browser."""
        path = self._model_dir / "report.md"
        if not path.exists():
            return

        browser = QTextBrowser()
        browser.setReadOnly(True)
        browser.setOpenExternalLinks(True)
        try:
            browser.setMarkdown(path.read_text(encoding="utf-8"))
        except OSError as exc:
            logger.warning("Failed to read the Markdown report: %s", exc)
            return

        dialog = QDialog(self)
        dialog.setWindowTitle("训练报告 (Markdown)")
        dialog.resize(760, 640)
        layout = QVBoxLayout(dialog)
        layout.addWidget(browser)
        dialog.exec_()


def _stage_title(stage: str) -> str:
    """A human-readable title for a training stage."""
    from src.core.train_report import STAGE_TITLES

    return STAGE_TITLES.get(stage, stage)


def _wrap(layout) -> QWidget:
    """Wrap a layout in a plain widget."""
    widget = QWidget()
    widget.setLayout(layout)
    return widget

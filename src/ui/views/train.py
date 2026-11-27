"""Training panel — hyper-parameters, progress and logs.

The panel is a pure view: it collects the user's parameters into a
:class:`TrainConfig` and emits intent signals. The controller owns the
worker lifecycle.
"""

from __future__ import annotations

import logging
from pathlib import Path

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from src.core.backbones import (
    BACKBONES,
    DEFAULT_BACKBONE,
    LAYER_PRESETS,
    get_backbone,
    layers_for_preset,
    preset_label,
)
from src.core.train_charts import build_charts
from src.core.train_report import MetricHistory, StageMetrics, TrainReport
from src.engine.trainer import TrainConfig
from src.ui.charts import ChartGrid
from src.ui.icons import icon
from src.ui.theme import set_button_role, text_style

logger = logging.getLogger(__name__)

#: The feature layers used when the user has not touched the dropdown.
#:
#: The real presets come from :mod:`src.core.backbones` — they depend on
#: how many blocks the selected backbone has, so they cannot be a fixed
#: list here.
AVAILABLE_LAYERS = [7, 15, 23, 31]


def _weights_dir() -> Path | None:
    """Where the DINOv3 weight files live, or ``None`` if unknown.

    The location comes from the project's ``config.json``, so the panel
    shows the same folder the loader will actually read.
    """
    try:
        from industrial.paths import get_dir

        return Path(get_dir("dino_weights_dir"))
    except Exception:  # noqa: BLE001 - the panel must not break over this
        return None


class TrainPanel(QWidget):
    """Collects training parameters and shows training progress.

    Signals:
        start_requested(object): The user asked to start training; carries
            a :class:`TrainConfig`.
        cancel_requested(): The user asked to stop training.
        browse_output_requested(): The user asked to pick an output folder.
    """

    start_requested = pyqtSignal(object)
    cancel_requested = pyqtSignal()
    browse_output_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._init_ui()

    # ── UI construction ──────────────────────────────────────────────────
    def _init_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        splitter = QSplitter(Qt.Horizontal)

        # ── Left: parameter form ─────────────────────────────────────────
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        form_holder = QWidget()
        form_layout = QVBoxLayout(form_holder)
        form_layout.setContentsMargins(4, 4, 8, 4)
        form_layout.setSpacing(10)

        # ── Backbone ─────────────────────────────────────────────────────
        backbone_box = QGroupBox("骨干网络")
        backbone_form = QFormLayout(backbone_box)
        backbone_form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        backbone_form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)

        self._backbone_combo = QComboBox()
        for spec in BACKBONES:
            self._backbone_combo.addItem(
                f"{spec.label}  ({spec.summary})", spec.key,
            )
            self._backbone_combo.setItemData(
                self._backbone_combo.count() - 1, spec.note, Qt.ToolTipRole,
            )
        backbone_form.addRow("模型", self._backbone_combo)

        self._backbone_status = QLabel("—")
        self._backbone_status.setWordWrap(True)
        backbone_form.addRow("", self._backbone_status)

        self._layers_combo = QComboBox()
        self._backbone_combo.currentIndexChanged.connect(self._on_backbone_changed)
        self._refresh_layer_presets()
        self._refresh_backbone_status()
        backbone_form.addRow("特征层", self._layers_combo)

        self._device_combo = QComboBox()
        self._device_combo.addItem("GPU (cuda)", "cuda")
        self._device_combo.addItem("CPU", "cpu")
        backbone_form.addRow("运行设备", self._device_combo)
        form_layout.addWidget(backbone_box)

        # ── Patch extraction ─────────────────────────────────────────────
        patch_box = QGroupBox("切图参数")
        patch_form = QFormLayout(patch_box)
        patch_form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        patch_form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)

        self._patch_size = QSpinBox()
        self._patch_size.setRange(256, 2048)
        self._patch_size.setSingleStep(64)
        self._patch_size.setValue(640)
        patch_form.addRow("切图尺寸", self._patch_size)

        self._patch_overlap = QSpinBox()
        self._patch_overlap.setRange(16, 512)
        self._patch_overlap.setSingleStep(16)
        self._patch_overlap.setValue(128)
        patch_form.addRow("重叠宽度", self._patch_overlap)

        self._max_db = QSpinBox()
        self._max_db.setRange(1000, 1000000)
        self._max_db.setSingleStep(10000)
        self._max_db.setValue(100000)
        patch_form.addRow("记忆库容量", self._max_db)
        form_layout.addWidget(patch_box)

        # ── Threshold ────────────────────────────────────────────────────
        threshold_box = QGroupBox("阈值自动标定")
        threshold_form = QFormLayout(threshold_box)
        threshold_form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        threshold_form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)

        self._threshold_fraction = QSpinBox()
        self._threshold_fraction.setRange(1, 64)
        self._threshold_fraction.setValue(8)
        threshold_form.addRow("标定抽样比例", self._threshold_fraction)

        self._threshold_percentile = QDoubleSpinBox()
        self._threshold_percentile.setRange(1.0, 100.0)
        self._threshold_percentile.setDecimals(1)
        self._threshold_percentile.setValue(95.0)
        threshold_form.addRow("分位数 (%)", self._threshold_percentile)

        self._threshold_factor = QDoubleSpinBox()
        self._threshold_factor.setRange(0.1, 20.0)
        self._threshold_factor.setSingleStep(0.05)
        self._threshold_factor.setDecimals(3)
        self._threshold_factor.setValue(1.421)
        threshold_form.addRow("安全系数", self._threshold_factor)
        form_layout.addWidget(threshold_box)

        # ── Augmentation / output ────────────────────────────────────────
        adv_box = QGroupBox("增强与后处理")
        adv_form = QFormLayout(adv_box)
        adv_form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        adv_form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)

        self._bright_min = QDoubleSpinBox()
        self._bright_min.setRange(0.1, 2.0)
        self._bright_min.setSingleStep(0.05)
        self._bright_min.setDecimals(2)
        self._bright_min.setValue(0.8)
        adv_form.addRow("亮度下限", self._bright_min)

        self._bright_max = QDoubleSpinBox()
        self._bright_max.setRange(0.1, 2.0)
        self._bright_max.setSingleStep(0.05)
        self._bright_max.setDecimals(2)
        self._bright_max.setValue(1.2)
        adv_form.addRow("亮度上限", self._bright_max)

        self._closing_radius = QSpinBox()
        self._closing_radius.setRange(0, 128)
        self._closing_radius.setValue(26)
        adv_form.addRow("闭运算半径", self._closing_radius)

        self._closing_angles = QSpinBox()
        self._closing_angles.setRange(1, 64)
        self._closing_angles.setValue(16)
        adv_form.addRow("闭运算角度数", self._closing_angles)

        self._binary_erosion = QSpinBox()
        self._binary_erosion.setRange(0, 10)
        self._binary_erosion.setValue(1)
        adv_form.addRow("腐蚀迭代次数", self._binary_erosion)

        self._evaluation_downscale = QSpinBox()
        self._evaluation_downscale.setRange(1, 16)
        self._evaluation_downscale.setValue(4)
        adv_form.addRow("输出降采样倍率", self._evaluation_downscale)
        form_layout.addWidget(adv_box)

        form_layout.addStretch(1)
        scroll.setWidget(form_holder)
        splitter.addWidget(scroll)

        # ── Right: progress + log ────────────────────────────────────────
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(8)

        # Dataset summary
        self._dataset_label = QLabel("未选择数据集")
        self._dataset_label.setStyleSheet(text_style("title"))
        self._dataset_label.setWordWrap(True)
        right_layout.addWidget(self._dataset_label)

        self._dataset_detail = QLabel("")
        self._dataset_detail.setStyleSheet(text_style("hint"))
        self._dataset_detail.setWordWrap(True)
        right_layout.addWidget(self._dataset_detail)

        # Output folder
        out_row = QHBoxLayout()
        out_row.setSpacing(6)
        out_label = QLabel("输出目录")
        out_label.setStyleSheet(text_style("hint"))
        out_row.addWidget(out_label)
        self._output_edit = QLabel("—")
        self._output_edit.setStyleSheet(text_style("mono"))
        self._output_edit.setWordWrap(True)
        out_row.addWidget(self._output_edit, 1)
        self._btn_browse = QPushButton(icon("folder"), "浏览")
        set_button_role(self._btn_browse, "ghost")
        out_row.addWidget(self._btn_browse)
        right_layout.addLayout(out_row)

        # Progress
        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setFormat("%p%")
        right_layout.addWidget(self._progress)

        self._status_label = QLabel("就绪")
        self._status_label.setStyleSheet(text_style("body"))
        right_layout.addWidget(self._status_label)

        # Buttons
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self._btn_start = QPushButton(icon("play"), "开始训练")
        set_button_role(self._btn_start, "primary")
        self._btn_start.setMinimumHeight(34)
        self._btn_cancel = QPushButton(icon("stop"), "停止")
        set_button_role(self._btn_cancel, "danger")
        self._btn_cancel.setEnabled(False)
        btn_row.addWidget(self._btn_start)
        btn_row.addWidget(self._btn_cancel)
        btn_row.addStretch(1)
        right_layout.addLayout(btn_row)

        # Log
        log_label = QLabel("训练日志")
        log_label.setStyleSheet(text_style("section"))
        right_layout.addWidget(log_label)

        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        self._log.setMaximumBlockCount(2000)
        self._log.setFont(_mono_font())
        # The log gets one share of the space and the charts get two: the
        # charts are the point of the page, and the log is a reference
        # the user consults when something looks wrong.
        right_layout.addWidget(self._log, 1)

        # ── Training charts ─────────────────────────────────────────────
        # Mirrors the sibling `autolabel-dock` project: live plots of what
        # the run is doing, so the user can see the training converge
        # instead of staring at a progress bar.
        curve_label = QLabel("训练图表")
        curve_label.setStyleSheet(text_style("section"))
        right_layout.addWidget(curve_label)

        self._chart_grid = ChartGrid(columns=2)
        self._chart_grid.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        right_layout.addWidget(self._chart_grid, 2)

        # ── Report ──────────────────────────────────────────────────────
        self._btn_report = QPushButton(icon("info"), "查看训练报告")
        set_button_role(self._btn_report, "ghost")
        self._btn_report.setEnabled(False)
        self._btn_report.clicked.connect(self._on_show_report)
        report_row = QHBoxLayout()
        report_row.addWidget(self._btn_report)
        report_row.addStretch(1)
        right_layout.addLayout(report_row)

        self._report: TrainReport | None = None

        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([380, 720])
        layout.addWidget(splitter)

        # ── Signals ──────────────────────────────────────────────────────
        self._btn_start.clicked.connect(self._on_start)
        self._btn_cancel.clicked.connect(self.cancel_requested.emit)
        self._btn_browse.clicked.connect(self.browse_output_requested.emit)

    # ── Public API ───────────────────────────────────────────────────────
    def set_dataset(self, description: str, detail: str, output_dir: Path | None) -> None:
        """Show the dataset summary and the resolved output directory."""
        self._dataset_label.setText(description)
        self._dataset_detail.setText(detail)
        if output_dir is not None:
            self._output_edit.setText(str(output_dir))

    def set_output_dir(self, output_dir: Path | str) -> None:
        """Override the output directory shown for the next training run."""
        self._output_edit.setText(str(output_dir))

    def output_dir(self) -> Path:
        """The output directory currently shown to the user."""
        text = self._output_edit.text().strip()
        return Path(text) if text else Path.cwd()

    def _refresh_layer_presets(self) -> None:
        """Rebuild the feature-layer dropdown for the selected backbone.

        The layer indices have to fall inside the backbone's block count —
        a 12-block model has no layer 31. So the presets are recomputed
        whenever the backbone changes.
        """
        spec = get_backbone(self._backbone_combo.currentData() or DEFAULT_BACKBONE)
        blocks = spec.blocks if spec else 32

        previous = self._layers_combo.currentData()

        self._layers_combo.blockSignals(True)
        self._layers_combo.clear()
        for index, (name, _) in enumerate(LAYER_PRESETS):
            layers = layers_for_preset(index, blocks)
            self._layers_combo.addItem(
                f"{name}：{preset_label(index, blocks)}", layers,
            )
            self._layers_combo.setItemData(
                self._layers_combo.count() - 1,
                f"共 {blocks} 层，选取第 {preset_label(index, blocks)} 层",
                Qt.ToolTipRole,
            )
        self._layers_combo.blockSignals(False)

        # Keep the user's choice when the new backbone can still honour it.
        if previous:
            for index in range(self._layers_combo.count()):
                if self._layers_combo.itemData(index) == previous:
                    self._layers_combo.setCurrentIndex(index)
                    break

    def _on_backbone_changed(self) -> None:
        """The user picked a different backbone."""
        self._refresh_layer_presets()
        self._refresh_backbone_status()

    def _refresh_backbone_status(self) -> None:
        """Tell the user whether the chosen backbone's weights are on disk.

        A missing weight file used to surface as an obscure error deep
        inside the training run, after the user had already waited. Now
        the status line says whether the weights are ready, or whether
        they will be fetched when training starts.
        """
        spec = get_backbone(self._backbone_combo.currentData() or DEFAULT_BACKBONE)
        if spec is None:
            self._backbone_status.setText("未知的骨干网络")
            self._backbone_status.setStyleSheet("color: #e06c6c;")
            return

        folder = _weights_dir()
        if folder is None:
            self._backbone_status.setText(
                f"{spec.label} · {spec.weights_mb} MB 权重需另行下载")
            self._backbone_status.setStyleSheet("color: #d9b45a;")
            return

        found = any(folder.glob(f"{spec.key}_pretrain_*.pth"))
        if found:
            self._backbone_status.setText(f"{spec.label} · 权重已就绪")
            self._backbone_status.setStyleSheet("color: #7fb069;")
        elif spec.auto_downloadable:
            self._backbone_status.setText(
                f"{spec.label} · 缺少权重（{spec.weights_mb} MB，"
                f"开始训练时自动下载）")
            self._backbone_status.setStyleSheet("color: #d9b45a;")
        else:
            self._backbone_status.setText(
                f"{spec.label} · 缺少权重 {spec.weights_file}"
                f"（该模型没有可自动下载的镜像，需手动下载）")
            self._backbone_status.setStyleSheet("color: #e06c6c;")

    def get_config(self) -> TrainConfig:
        """Build a :class:`TrainConfig` from the current form values."""
        layers = self._layers_combo.currentData() or AVAILABLE_LAYERS
        return TrainConfig(
            backbone=self._backbone_combo.currentData(),
            layers=list(layers),
            patch_size=self._patch_size.value(),
            patch_overlap=self._patch_overlap.value(),
            max_database_size=self._max_db.value(),
            threshold_fraction=self._threshold_fraction.value(),
            threshold_percentile=self._threshold_percentile.value(),
            threshold_factor=self._threshold_factor.value(),
            evaluation_downscale=self._evaluation_downscale.value(),
            closing_radius=self._closing_radius.value(),
            closing_angles=self._closing_angles.value(),
            closing_lower_threshold=0.8,
            binary_erosion=self._binary_erosion.value(),
            brightness_augmentation_min=self._bright_min.value(),
            brightness_augmentation_max=self._bright_max.value(),
            device=self._device_combo.currentData(),
        )

    def set_running(self, running: bool) -> None:
        """Enable/disable the controls for the running state."""
        self._btn_start.setEnabled(not running)
        self._btn_cancel.setEnabled(running)
        for widget in (
            self._backbone_combo, self._layers_combo, self._device_combo,
            self._patch_size, self._patch_overlap, self._max_db,
            self._threshold_fraction, self._threshold_percentile,
            self._threshold_factor, self._bright_min, self._bright_max,
            self._closing_radius, self._closing_angles, self._binary_erosion,
            self._evaluation_downscale,
        ):
            widget.setEnabled(not running)

    def append_log(self, text: str) -> None:
        """Append a line to the training log."""
        self._log.appendPlainText(text)

    def set_status(self, text: str) -> None:
        """Update the status line."""
        self._status_label.setText(text)

    def set_progress(self, value: int) -> None:
        """Set the progress bar value (0-100)."""
        self._progress.setValue(max(0, min(100, value)))

    def update_stage(self, phase: str, current: int, total: int) -> None:
        """Update the progress bar from a training stage callback."""
        if total <= 0:
            return
        # The phases have different weights: feature extraction dominates.
        weights = {
            "init": 2.0,
            "prototype": 65.0,
            "subsample": 13.0,
            "threshold": 20.0,
            "done": 100.0,
            # Downloading the backbone weights happens before everything
            # else, so it gets its own slice of the bar.
            "download": 2.0,
        }
        weight = weights.get(phase, 10.0)
        base = sum(
            weights[p] for p in ("init", "prototype", "subsample", "threshold")
            if p in weights and self._stage_order(p) < self._stage_order(phase)
        )
        fraction = (current / total) if total else 0.0
        self.set_progress(int(base + weight * fraction))

    def reset_progress(self) -> None:
        """Reset the progress bar and status."""
        self.set_progress(0)
        self.set_status("就绪")
        self._reset_charts()

    # ── Charts ───────────────────────────────────────────────────────────
    def _reset_charts(self) -> None:
        """Clear the charts before a new run."""
        self._history = MetricHistory()
        self._chart_grid.set_charts([])

    def update_metric(self, metrics: StageMetrics) -> None:
        """Record one stage's metrics and refresh the charts.

        The charts are rebuilt from the whole history rather than appended
        to, because a stage's headline value does not always increase
        monotonically — the threshold stage's peak score rises and falls
        as the samples are scored.
        """
        if not hasattr(self, "_history"):
            self._history = MetricHistory()
        self._history.add(metrics)

        self._refresh_charts()

    def _refresh_charts(self) -> None:
        """Redraw the charts from the history so far."""
        charts = build_charts(self._history)
        self._chart_grid.set_charts(charts)

    def chart_names(self) -> list[str]:
        """The names of the charts currently on screen."""
        return self._chart_grid.chart_names()

    def set_report(self, report: TrainReport | None) -> None:
        """Attach the finished run's report and enable the report button."""
        self._report = report
        self._btn_report.setEnabled(report is not None)

    def _on_show_report(self) -> None:
        """Open the report dialog for the last run."""
        if self._report is None:
            return
        from src.ui.views.report import TrainingReportDialog

        dialog = TrainingReportDialog(self._report, parent=self)
        dialog.exec_()

    # ── Internals ────────────────────────────────────────────────────────
    @staticmethod
    def _stage_order(phase: str) -> int:
        """Ordinal position of a training phase."""
        order = ["download", "init", "prototype", "subsample", "threshold", "done"]
        return order.index(phase) if phase in order else 0

    def _on_start(self) -> None:
        """Validate the form and emit the start intent."""
        config = self.get_config()
        problems = config.validate()
        if problems:
            self.append_log("参数校验未通过：")
            for p in problems:
                self.append_log(f"  • {p}")
            self.set_status("参数有误，请修正后重试")
            return
        self.start_requested.emit(config)


def _mono_font():
    """Build a monospace font for the log view."""
    from PyQt5.QtGui import QFont

    font = QFont()
    font.setStyleHint(QFont.Monospace)
    font.setFamilies(["Cascadia Mono", "JetBrains Mono", "Consolas", "Courier New"])
    font.setPointSize(9)
    return font

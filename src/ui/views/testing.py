"""Test panel — the standalone single-image testing page.

This page exists for one job: pick an image, pick a model, run the detector
and look at the answer. It is deliberately independent of the dataset
browser:

* the image list is built from whatever the user adds (a folder, or
  individual files), not from the project's dataset layout;
* the model is chosen from the registry, independently of the model that is
  "active" in the other tabs;
* the threshold can be typed directly, and the model can auto-fill it.

That makes it the right place to answer "is my model good enough for *this*
picture?" without disturbing anything else.
"""

from __future__ import annotations

import logging
from pathlib import Path

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from src.core.model_registry import ModelInfo, ModelRegistry
from src.core.types import DetectionResult
from src.ui.canvas import AnomalyCanvas, numpy_to_qpixmap
from src.ui.icons import icon
from src.ui.theme import PALETTE, set_button_role, set_surface, text_style

logger = logging.getLogger(__name__)

#: Role used for the image list items.
_ROLE_IMAGE = "image"


class TestPanel(QWidget):
    """Standalone single-image testing page.

    Signals:
        test_requested(str, str, float): The user asked to test an image.
            Arguments: ``(image_path, run_id, threshold)``. ``run_id`` is an
            empty string when the model's own threshold should be used.
        add_files_requested(): The user asked to add individual image files.
        add_folder_requested(): The user asked to add a whole folder.
        threshold_changed(float): The threshold spin box was edited.
        save_requested(): The user asked to save the session's results.
    """

    test_requested = pyqtSignal(str, str, float)
    add_files_requested = pyqtSignal()
    add_folder_requested = pyqtSignal()
    threshold_changed = pyqtSignal(float)
    save_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._images: list[Path] = []
        self._registry: ModelRegistry | None = None
        self._models: list[ModelInfo] = []
        self._current_path: str = ""
        self._result: DetectionResult | None = None
        #: Results produced in this session, keyed by image path.
        self._results: dict[str, DetectionResult] = {}
        self._updating = False

        self._init_ui()

    # ── UI construction ──────────────────────────────────────────────────
    def _init_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        splitter = QSplitter(Qt.Horizontal)

        # ── Left: images + controls ─────────────────────────────────────
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(8)

        header = QHBoxLayout()
        header.setSpacing(6)
        title = QLabel("测试图片")
        title.setStyleSheet(text_style("section"))
        header.addWidget(title)
        header.addStretch(1)

        self._btn_add_files = QPushButton(icon("image"), "添加图片")
        set_button_role(self._btn_add_files, "ghost")
        header.addWidget(self._btn_add_files)

        self._btn_add_folder = QPushButton(icon("folder"), "添加文件夹")
        set_button_role(self._btn_add_folder, "ghost")
        header.addWidget(self._btn_add_folder)

        self._btn_remove = QPushButton(icon("trash"), "移除")
        set_button_role(self._btn_remove, "ghost")
        header.addWidget(self._btn_remove)

        self._btn_clear = QPushButton(icon("refresh"), "清空")
        set_button_role(self._btn_clear, "ghost")
        header.addWidget(self._btn_clear)
        left_layout.addLayout(header)
        self._list = QListWidget()
        self._list.setAlternatingRowColors(True)
        self._list.currentItemChanged.connect(self._on_item_changed)
        self._list.itemDoubleClicked.connect(self._on_double_click)
        left_layout.addWidget(self._list, 1)

        self._count_label = QLabel("")
        self._count_label.setStyleSheet(text_style("hint"))
        left_layout.addWidget(self._count_label)

        # ── Test settings ────────────────────────────────────────────────
        settings_box = QGroupBox("测试设置")
        settings_form = QFormLayout(settings_box)
        settings_form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        settings_form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)

        self._model_combo = QComboBox()
        self._model_combo.currentIndexChanged.connect(self._on_model_changed)
        settings_form.addRow("模型", self._model_combo)

        self._threshold_spin = QDoubleSpinBox()
        self._threshold_spin.setRange(0.0, 1000.0)
        self._threshold_spin.setDecimals(4)
        self._threshold_spin.setSingleStep(0.05)
        self._threshold_spin.setValue(1.0)
        self._threshold_spin.valueChanged.connect(self._on_threshold_changed)
        settings_form.addRow("阈值", self._threshold_spin)

        self._chk_use_model_threshold = QCheckBox("使用模型自带阈值")
        self._chk_use_model_threshold.setChecked(True)
        self._chk_use_model_threshold.toggled.connect(
            self._on_use_model_threshold_toggled
        )
        settings_form.addRow("", self._chk_use_model_threshold)

        self._btn_test = QPushButton(icon("play"), "开始测试")
        set_button_role(self._btn_test, "primary")
        self._btn_test.setEnabled(False)
        settings_form.addRow("", self._btn_test)

        # Writes the session's results into the project's results folder.
        self._btn_save = QPushButton(icon("save"), "保存结果")
        set_button_role(self._btn_save, "ghost")
        self._btn_save.setEnabled(False)
        self._btn_save.setToolTip(
            "把本次测试的结果（标注图 + 数值）保存到项目的 results 文件夹"
        )
        settings_form.addRow("", self._btn_save)

        # Shown when the registry holds no models at all — without it the
        # empty dropdown looks like a broken app rather than a missing step.
        self._empty_hint = QLabel(
            "还没有已训练的模型。\n请先切到「训练」页训练一个模型。"
        )
        self._empty_hint.setStyleSheet(text_style("hint"))
        self._empty_hint.setWordWrap(True)
        self._empty_hint.setVisible(False)
        settings_form.addRow("", self._empty_hint)

        left_layout.addWidget(settings_box)

        splitter.addWidget(left)

        # ── Right: preview ───────────────────────────────────────────────
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(8)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)

        self._btn_zoom_in = QPushButton(icon("zoom_in"), "放大")
        self._btn_zoom_out = QPushButton(icon("zoom_out"), "缩小")
        self._btn_fit = QPushButton(icon("fit"), "适应")
        for btn in (self._btn_zoom_in, self._btn_zoom_out, self._btn_fit):
            set_button_role(btn, "ghost")
            toolbar.addWidget(btn)
        toolbar.addStretch(1)

        self._chk_heatmap = QCheckBox("热力图")
        self._chk_heatmap.setChecked(True)
        self._chk_heatmap.toggled.connect(self._on_overlay_option_changed)
        self._chk_regions = QCheckBox("区域")
        self._chk_regions.setChecked(True)
        self._chk_regions.toggled.connect(self._on_overlay_option_changed)
        self._chk_boxes = QCheckBox("方框")
        self._chk_boxes.setChecked(True)
        self._chk_boxes.toggled.connect(self._on_overlay_option_changed)
        for chk in (self._chk_heatmap, self._chk_regions, self._chk_boxes):
            toolbar.addWidget(chk)
        right_layout.addLayout(toolbar)

        canvas_holder = QWidget()
        set_surface(canvas_holder, "panel")
        canvas_layout = QVBoxLayout(canvas_holder)
        canvas_layout.setContentsMargins(1, 1, 1, 1)
        self._canvas = AnomalyCanvas()
        canvas_layout.addWidget(self._canvas)
        right_layout.addWidget(canvas_holder, 1)

        # ── Result info ──────────────────────────────────────────────────
        info_box = QGroupBox("测试结果")
        info_form = QFormLayout(info_box)
        info_form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        info_form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)

        self._info_path = QLabel("—")
        self._info_path.setWordWrap(True)
        self._info_path.setStyleSheet(text_style("hint"))
        self._info_model = QLabel("—")
        self._info_score = QLabel("—")
        self._info_threshold = QLabel("—")
        self._info_status = QLabel("—")
        self._info_regions = QLabel("—")

        info_form.addRow("文件", self._info_path)
        info_form.addRow("模型", self._info_model)
        info_form.addRow("峰值分数", self._info_score)
        info_form.addRow("判定阈值", self._info_threshold)
        info_form.addRow("判定", self._info_status)
        info_form.addRow("异常区域", self._info_regions)
        right_layout.addWidget(info_box)

        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([320, 900])
        layout.addWidget(splitter)

        # ── Signals ──────────────────────────────────────────────────────
        self._btn_zoom_in.clicked.connect(self._canvas.zoom_in)
        self._btn_zoom_out.clicked.connect(self._canvas.zoom_out)
        self._btn_fit.clicked.connect(self._canvas.zoom_fit)
        self._btn_test.clicked.connect(self._on_test_clicked)
        self._btn_clear.clicked.connect(self.clear_images)
        self._btn_remove.clicked.connect(self._on_remove_clicked)
        self._btn_add_files.clicked.connect(self.add_files_requested.emit)
        self._btn_add_folder.clicked.connect(self.add_folder_requested.emit)
        self._btn_save.clicked.connect(self.save_requested.emit)

    # ── Public API ───────────────────────────────────────────────────────
    def set_registry(self, registry: ModelRegistry | None) -> None:
        """Attach a registry and refresh the model dropdown."""
        self._registry = registry
        self._reload_models()

    def set_images(self, images: list[Path]) -> None:
        """Replace the image list."""
        self._images = list(images)
        self._rebuild_list()

    def add_images(self, images: list[Path]) -> None:
        """Append images to the list, skipping duplicates."""
        known = {str(p) for p in self._images}
        for path in images:
            key = str(path)
            if key not in known:
                known.add(key)
                self._images.append(Path(path))
        self._rebuild_list()

    def clear_images(self) -> None:
        """Remove every image from the list."""
        self._images = []
        self._current_path = ""
        self._result = None
        self._rebuild_list()
        self._canvas.set_image(None)
        self._canvas.clear_detection()
        self._clear_info()

    def selected_model_id(self) -> str:
        """The ``run_id`` of the model chosen in the dropdown."""
        index = self._model_combo.currentIndex()
        if index < 0:
            return ""
        return self._model_combo.itemData(index) or ""

    def set_selected_model(self, run_id: str) -> bool:
        """Select a model in the dropdown. Returns whether it was found."""
        index = self._model_combo.findData(run_id)
        if index < 0:
            return False
        self._model_combo.setCurrentIndex(index)
        return True

    def threshold(self) -> float:
        """The threshold to test with."""
        if self._chk_use_model_threshold.isChecked():
            return self._model_threshold()
        return float(self._threshold_spin.value())

    def set_result(self, result: DetectionResult) -> None:
        """Show a detection result for the current image."""
        self._result = result
        self._results[result.image_path] = result
        self._render_current()
        self._btn_save.setEnabled(True)

    def results(self) -> list[DetectionResult]:
        """Every result produced in this session, in insertion order."""
        return list(self._results.values())

    def clear_results(self) -> None:
        """Forget the session's results."""
        self._results.clear()
        self._btn_save.setEnabled(False)

    def current_path(self) -> str:
        return self._current_path

    def select_path(self, path: str) -> bool:
        """Select an image by path. Returns whether it was found."""
        for i in range(self._list.count()):
            item = self._list.item(i)
            if item.data(Qt.UserRole) == path:
                self._list.setCurrentItem(item)
                return True
        return False

    def set_running(self, running: bool) -> None:
        """Reflect a running test in the UI."""
        self._btn_test.setEnabled(
            not running and self._current_path != "" and bool(self._models)
        )
        self._btn_test.setText("测试中…" if running else "开始测试")

    # ── Internals ────────────────────────────────────────────────────────
    def _reload_models(self) -> None:
        """Rebuild the model dropdown from the registry."""
        self._updating = True
        previous = self.selected_model_id()

        self._model_combo.clear()
        if self._registry is None:
            self._models = []
        else:
            self._models = self._registry.models

        for info in self._models:
            label = info.display_name
            self._model_combo.addItem(
                f"{label}（阈值 {info.threshold:.4f}）", info.run_id
            )

        if not self._models:
            # An empty dropdown looks like a bug. Say what to do instead.
            self._model_combo.addItem("（尚无模型，请先在「训练」页训练）", "")
            self._model_combo.setEnabled(False)
            self._btn_test.setEnabled(False)
            self._empty_hint.setVisible(True)
        else:
            self._model_combo.setEnabled(True)
            self._empty_hint.setVisible(False)

        # Restore the previous selection when possible.
        if previous:
            index = self._model_combo.findData(previous)
            if index >= 0:
                self._model_combo.setCurrentIndex(index)

        self._updating = False
        self._on_model_changed()

    def _model_threshold(self) -> float:
        """The auto-detected threshold of the selected model."""
        run_id = self.selected_model_id()
        for info in self._models:
            if info.run_id == run_id:
                return float(info.threshold)
        return float(self._threshold_spin.value())

    def _rebuild_list(self) -> None:
        """Rebuild the image list widget."""
        self._updating = True
        self._list.clear()

        for path in self._images:
            item = QListWidgetItem(path.name)
            item.setData(Qt.UserRole, str(path))
            item.setToolTip(str(path))
            self._list.addItem(item)

        self._updating = False
        self._count_label.setText(f"共 {self._list.count()} 张")

        # Keep the current selection if it survived the rebuild.
        if self._current_path:
            self.select_path(self._current_path)
        else:
            self._btn_test.setEnabled(False)

    def _on_model_changed(self) -> None:
        """Fill in the model's threshold when the selection changes."""
        if self._updating:
            return
        run_id = self.selected_model_id()
        if not run_id:
            return

        threshold = self._model_threshold()
        self._threshold_spin.blockSignals(True)
        self._threshold_spin.setValue(threshold)
        self._threshold_spin.blockSignals(False)

        self._chk_use_model_threshold.setChecked(True)
        self._info_model.setText(self._selected_model_label())

    def _selected_model_label(self) -> str:
        """The display name of the selected model."""
        run_id = self.selected_model_id()
        for info in self._models:
            if info.run_id == run_id:
                return info.name or info.run_id
        return "—"

    def _on_use_model_threshold_toggled(self, checked: bool) -> None:
        """Enable or disable manual threshold entry."""
        self._threshold_spin.setEnabled(not checked)
        if not checked:
            self._threshold_spin.setValue(self._model_threshold())
        self.threshold_changed.emit(self.threshold())

    def _on_threshold_changed(self, value: float) -> None:
        """React to a manual threshold edit."""
        if not self._chk_use_model_threshold.isChecked():
            self.threshold_changed.emit(float(value))

    def _on_item_changed(self, current: QListWidgetItem | None, _previous) -> None:
        """Handle the user selecting a different image."""
        if self._updating or current is None:
            return
        self._current_path = current.data(Qt.UserRole)
        self._result = None
        self._render_current()
        # Only offer the test button when there is a model to test with.
        self._btn_test.setEnabled(bool(self._models))

    def _on_double_click(self, item: QListWidgetItem) -> None:
        """Double-clicking an image runs the test on it."""
        path = item.data(Qt.UserRole)
        if path:
            self._current_path = path
            self._on_test_clicked()

    def _on_test_clicked(self) -> None:
        """Request a test run for the current image."""
        path = self._current_path
        if not path:
            return
        self.test_requested.emit(path, self.selected_model_id(), self.threshold())

    def _on_remove_clicked(self) -> None:
        """Remove the selected image from the list."""
        path = self._current_path
        if not path:
            return
        self._images = [p for p in self._images if str(p) != path]
        self._current_path = ""
        self._result = None
        self._rebuild_list()
        self._canvas.set_image(None)
        self._canvas.clear_detection()
        self._clear_info()

    def _on_overlay_option_changed(self) -> None:
        """Re-render when a display toggle changes."""
        self._render_current()

    def _render_current(self) -> None:
        """Draw the current image and its detection overlay."""
        path = self._current_path
        if not path:
            self._canvas.set_image(None)
            self._canvas.clear_detection()
            self._clear_info()
            return

        p = Path(path)
        try:
            import numpy as np
            from PIL import Image

            with Image.open(p) as img:
                rgb = np.array(img.convert("RGB"))
            self._canvas.set_image(numpy_to_qpixmap(rgb))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to load %s: %s", p, exc)
            self._canvas.set_image(None)
            self._clear_info()
            return

        self._info_path.setText(p.name)
        self._info_model.setText(self._selected_model_label())

        result = self._result
        if result is None:
            self._canvas.clear_detection()
            self._info_score.setText("—")
            self._info_threshold.setText("—")
            self._info_status.setText("未测试")
            self._info_status.setStyleSheet(text_style("body"))
            self._info_regions.setText("—")
            return

        self._canvas.set_detection(
            result.regions,
            result.map_shape,
            result.max_score,
            result.threshold,
            result.is_anomalous,
        )

        self._info_score.setText(f"{result.max_score:.4f}")
        self._info_threshold.setText(f"{result.threshold:.4f}")
        self._info_status.setText("异常" if result.is_anomalous else "正常")
        color = PALETTE["danger"] if result.is_anomalous else PALETTE["success"]
        self._info_status.setStyleSheet(f"color: {color}; font-weight: 700;")
        self._info_regions.setText(f"{len(result.regions)} 处")

    def _clear_info(self) -> None:
        """Reset the info fields."""
        self._info_path.setText("—")
        self._info_score.setText("—")
        self._info_threshold.setText("—")
        self._info_status.setText("—")
        self._info_status.setStyleSheet(text_style("body"))
        self._info_regions.setText("—")

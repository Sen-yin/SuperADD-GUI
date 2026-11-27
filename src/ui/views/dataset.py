"""Dataset browser panel — the view for choosing and inspecting images.

Shows the images found in the project dataset, split into "normal" and
"abnormal" groups, with a live preview of the selected image and its
detection result.
"""

from __future__ import annotations

import logging
from pathlib import Path

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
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

from src.core.types import DetectionResult
from src.ui.canvas import AnomalyCanvas, numpy_to_qpixmap
from src.ui.icons import icon
from src.ui.theme import PALETTE, set_button_role, set_surface, text_style

logger = logging.getLogger(__name__)

#: Role used for the list items.
_ROLE_NORMAL = "normal"
_ROLE_ABNORMAL = "abnormal"


class DatasetPanel(QWidget):
    """Browses the dataset images and shows the detection overlay.

    Signals:
        image_selected(str): The path of the newly selected image.
        test_requested(str): The user asked to test this image on the
            standalone test bench.
    """

    image_selected = pyqtSignal(str)
    test_requested = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._images: list[Path] = []
        self._results: dict[str, DetectionResult] = {}
        self._current_path: str = ""
        self._updating = False

        self._init_ui()

    # ── UI construction ──────────────────────────────────────────────────
    def _init_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        splitter = QSplitter(Qt.Horizontal)

        # ── Left: image list ─────────────────────────────────────────────
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(8)

        header = QHBoxLayout()
        header.setSpacing(6)
        self._filter_label = QLabel("全部")
        self._filter_label.setStyleSheet(text_style("section"))
        header.addWidget(self._filter_label)
        header.addStretch(1)

        self._count_label = QLabel("")
        self._count_label.setStyleSheet(text_style("hint"))
        header.addWidget(self._count_label)
        left_layout.addLayout(header)

        self._filter_combo = QComboBox()
        self._filter_combo.addItems(["全部", "仅正常", "仅异常"])
        self._filter_combo.currentIndexChanged.connect(self._apply_filter)
        left_layout.addWidget(self._filter_combo)

        self._list = QListWidget()
        self._list.setAlternatingRowColors(True)
        self._list.currentItemChanged.connect(self._on_item_changed)
        self._list.itemDoubleClicked.connect(self._on_double_click)
        left_layout.addWidget(self._list, 1)

        # ── Thumbnail legend ─────────────────────────────────────────────
        legend = QHBoxLayout()
        legend.setSpacing(14)
        self._legend_normal = QLabel("● 正常样本")
        self._legend_normal.setStyleSheet(f"color: {PALETTE['success']};")
        self._legend_abnormal = QLabel("● 已知异常样本")
        self._legend_abnormal.setStyleSheet(f"color: {PALETTE['danger']};")
        legend.addWidget(self._legend_normal)
        legend.addWidget(self._legend_abnormal)
        legend.addStretch(1)
        left_layout.addLayout(legend)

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

        # ── Info panel ───────────────────────────────────────────────────
        info = QGroupBox("检测信息")
        info_layout = QFormLayout(info)
        info_layout.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        info_layout.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)

        self._info_path = QLabel("—")
        self._info_path.setWordWrap(True)
        self._info_path.setStyleSheet(text_style("hint"))
        self._info_score = QLabel("—")
        self._info_score.setStyleSheet(text_style("body"))
        self._info_threshold = QLabel("—")
        self._info_threshold.setStyleSheet(text_style("body"))
        self._info_status = QLabel("—")
        self._info_regions = QLabel("—")
        self._info_regions.setStyleSheet(text_style("body"))

        info_layout.addRow("文件", self._info_path)
        info_layout.addRow("峰值分数", self._info_score)
        info_layout.addRow("阈值", self._info_threshold)
        info_layout.addRow("判定", self._info_status)
        info_layout.addRow("异常区域", self._info_regions)
        right_layout.addWidget(info)

        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([300, 900])
        layout.addWidget(splitter)

        # ── Signals ──────────────────────────────────────────────────────
        self._btn_zoom_in.clicked.connect(self._canvas.zoom_in)
        self._btn_zoom_out.clicked.connect(self._canvas.zoom_out)
        self._btn_fit.clicked.connect(self._canvas.zoom_fit)

    # ── Public API ───────────────────────────────────────────────────────
    def set_images(
        self,
        images: list[Path],
        anomaly_paths: set[str] | None = None,
    ) -> None:
        """Populate the image list.

        Args:
            images: All images to show.
            anomaly_paths: Paths known to be defective (highlighted in red).
        """
        self._images = list(images)
        self._anomaly_paths = anomaly_paths or set()
        self._rebuild_list()

    def set_result(self, result: DetectionResult) -> None:
        """Store a detection result and refresh the view if it is current."""
        self._results[result.image_path] = result
        if result.image_path == self._current_path:
            self._render_current()

    def clear_results(self) -> None:
        """Forget all detection results."""
        self._results.clear()
        self._render_current()

    def current_path(self) -> str:
        return self._current_path

    def selected_path(self) -> str:
        item = self._list.currentItem()
        return item.data(Qt.UserRole) if item is not None else ""

    def select_path(self, path: str) -> bool:
        """Select an image by path. Returns whether it was found."""
        for i in range(self._list.count()):
            item = self._list.item(i)
            if item.data(Qt.UserRole) == path:
                self._list.setCurrentItem(item)
                return True
        return False

    def visible_paths(self) -> list[str]:
        """Paths currently visible under the active filter."""
        return [
            self._list.item(i).data(Qt.UserRole)
            for i in range(self._list.count())
        ]

    # ── Internals ────────────────────────────────────────────────────────
    def _rebuild_list(self) -> None:
        """Rebuild the list widget from the current image set and filter."""
        self._updating = True
        self._list.clear()

        mode = self._filter_combo.currentText()
        normal_count = 0
        abnormal_count = 0

        for path in self._images:
            key = str(path)
            is_anomaly = key in self._anomaly_paths

            if mode == "仅正常" and is_anomaly:
                continue
            if mode == "仅异常" and not is_anomaly:
                continue

            result = self._results.get(key)
            if result is not None:
                if result.is_anomalous:
                    abnormal_count += 1
                else:
                    normal_count += 1
            elif is_anomaly:
                abnormal_count += 1
            else:
                normal_count += 1

            item = QListWidgetItem(path.name)
            item.setData(Qt.UserRole, key)
            item.setToolTip(key)
            if is_anomaly:
                item.setForeground(Qt.red)
            self._list.addItem(item)

        self._updating = False
        self._count_label.setText(
            f"共 {self._list.count()} 张 · 正常 {normal_count} · 异常 {abnormal_count}"
        )

    def _apply_filter(self) -> None:
        """Rebuild the list after the filter changed."""
        if self._updating:
            return
        self._rebuild_list()

    def _on_item_changed(self, current: QListWidgetItem | None, _previous) -> None:
        """Handle the user selecting a different image."""
        if self._updating or current is None:
            return
        self._current_path = current.data(Qt.UserRole)
        self._render_current()
        self.image_selected.emit(self._current_path)

    def _on_double_click(self, item: QListWidgetItem) -> None:
        """Handle a double-click — hand the image to the test bench.

        The dataset browser no longer runs detection itself; testing lives
        on its own page. Double-clicking therefore forwards the image to
        the test bench, which is where detection now happens.
        """
        path = item.data(Qt.UserRole)
        if path:
            self.test_requested.emit(path)

    def _on_overlay_option_changed(self) -> None:
        """Re-render when a display toggle changes."""
        self._render_current()

    def _render_current(self) -> None:
        """Draw the currently selected image and its detection overlay."""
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

        result = self._results.get(path)
        if result is None:
            self._canvas.clear_detection()
            self._info_path.setText(p.name)
            self._info_score.setText("—")
            self._info_threshold.setText("—")
            self._info_status.setText("未检测")
            self._info_regions.setText("—")
            return

        self._canvas.set_detection(
            result.regions,
            result.map_shape,
            result.max_score,
            result.threshold,
            result.is_anomalous,
        )

        self._info_path.setText(p.name)
        self._info_score.setText(f"{result.max_score:.4f}")
        self._info_threshold.setText(f"{result.threshold:.4f}")
        self._info_status.setText("异常" if result.is_anomalous else "正常")
        color = PALETTE["danger"] if result.is_anomalous else PALETTE["success"]
        self._info_status.setStyleSheet(f"color: {color}; font-weight: 700;")
        self._info_regions.setText(f"{len(result.regions)} 处")
        self._rebuild_list()

    def _clear_info(self) -> None:
        """Reset the info fields."""
        self._info_path.setText("—")
        self._info_score.setText("—")
        self._info_threshold.setText("—")
        self._info_status.setText("—")
        self._info_status.setStyleSheet(text_style("body"))
        self._info_regions.setText("—")

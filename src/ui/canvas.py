"""Anomaly visualization canvas — QPainter-based.

Displays a source image together with the model's anomaly heatmap and the
detected anomaly regions. Unlike the annotation canvas in the reference
project, this one is *read-only*: SuperADD is unsupervised, so there is
nothing for the user to draw. The user's interaction is limited to inspecting
results and tuning the threshold.

Design notes:
* The base image and the heatmap overlay are both ``QPixmap``s composited
  with ``drawPixmap`` into the same destination rect, then the region boxes
  and labels are drawn on top with ``QPainter`` primitives.
* Zoom/pan is supported so small defects on high-resolution images can be
  inspected.
"""

from __future__ import annotations

import logging

import numpy as np
from PyQt5.QtCore import QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import QWidget

from src.core.types import AnomalyRegion
from src.ui.theme import PALETTE

logger = logging.getLogger(__name__)

MIN_SCALE = 0.05
MAX_SCALE = 12.0
ZOOM_FACTOR = 1.2
LABEL_FONT_SIZE = 12
LABEL_PADDING = 4


def numpy_to_qpixmap(array: np.ndarray) -> QPixmap:
    """Convert an RGB or grayscale numpy array to a ``QPixmap``.

    The array must be contiguous; the conversion copies the buffer, so the
    caller's array is not retained.
    """
    if array.ndim == 2:
        h, w = array.shape
        image = QImage(array.data, w, h, w, QImage.Format_Grayscale8)
    else:
        h, w = array.shape[:2]
        # Ensure 3 channels (RGB) and byte dtype.
        if array.shape[2] == 4:
            image = QImage(array.data, w, h, w * 4, QImage.Format_RGBA8888)
        else:
            image = QImage(array.data, w, h, w * 3, QImage.Format_RGB888)
    # copy() detaches the buffer from the numpy array's memory.
    return QPixmap.fromImage(image.copy())


class AnomalyCanvas(QWidget):
    """Canvas showing a source image with anomaly detections overlaid.

    Signals:
        zoom_changed(float): Emitted when the zoom factor changes.
        region_clicked(object): Emitted with the :class:`AnomalyRegion` under
            the cursor when the user clicks a detected region.
    """

    zoom_changed = pyqtSignal(float)
    region_clicked = pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(320, 240)

        # Image state
        self._image: QPixmap | None = None
        self._image_w = 0
        self._image_h = 0

        # View transform
        self._scale = 1.0
        self._offset_x = 0.0
        self._offset_y = 0.0

        # Detection state
        self._regions: list[AnomalyRegion] = []
        self._map_shape: tuple[int, int] = (0, 0)
        self._max_score = 0.0
        self._threshold = 0.0
        self._is_anomalous = False

        # Interaction state
        self._panning = False
        self._pan_start = (0, 0)
        self._hover_region: AnomalyRegion | None = None

    # ── Content ──────────────────────────────────────────────────────────
    def set_image(self, pixmap: QPixmap | None) -> None:
        """Set the base image and refit it to the widget."""
        self._image = pixmap
        if pixmap is None:
            self._image_w = 0
            self._image_h = 0
        else:
            self._image_w = pixmap.width()
            self._image_h = pixmap.height()
        self._fit_to_window()
        self.update()

    def set_detection(
        self,
        regions: list[AnomalyRegion],
        map_shape: tuple[int, int],
        max_score: float,
        threshold: float,
        is_anomalous: bool,
    ) -> None:
        """Update the detection overlay."""
        self._regions = list(regions)
        self._map_shape = map_shape
        self._max_score = max_score
        self._threshold = threshold
        self._is_anomalous = is_anomalous
        self.update()

    def clear_detection(self) -> None:
        """Remove the detection overlay."""
        self._regions = []
        self._map_shape = (0, 0)
        self._max_score = 0.0
        self._is_anomalous = False
        self.update()

    def has_image(self) -> bool:
        return self._image is not None

    # ── Coordinate transforms ────────────────────────────────────────────
    def _region_to_image_rect(self, region: AnomalyRegion) -> QRectF | None:
        """Convert a region (anomaly-map coordinates) to source-image pixels."""
        if self._image_w == 0 or self._image_h == 0:
            return None
        map_h, map_w = self._map_shape if self._map_shape else (1, 1)
        scale_x = self._image_w / map_w
        scale_y = self._image_h / map_h
        return QRectF(
            region.x * scale_x,
            region.y * scale_y,
            region.width * scale_x,
            region.height * scale_y,
        )

    def _widget_to_image(self, px: float, py: float) -> tuple[float, float]:
        """Convert widget pixels to source-image pixels."""
        if self._image_w == 0 or self._scale == 0:
            return 0.0, 0.0
        return (
            (px - self._offset_x) / (self._image_w * self._scale),
            (py - self._offset_y) / (self._image_h * self._scale),
        )

    def _image_to_widget(self, ix: float, iy: float) -> tuple[float, float]:
        """Convert source-image pixels to widget pixels."""
        return (
            ix * self._image_w * self._scale + self._offset_x,
            iy * self._image_h * self._scale + self._offset_y,
        )

    # ── Zoom / fit ───────────────────────────────────────────────────────
    def _fit_to_window(self) -> None:
        """Scale and offset so the image fits the widget."""
        if self._image_w == 0 or self._image_h == 0:
            return
        ww, wh = self.width(), self.height()
        if ww <= 0 or wh <= 0:
            return
        self._scale = min(ww / self._image_w, wh / self._image_h)
        self._offset_x = (ww - self._image_w * self._scale) / 2
        self._offset_y = (wh - self._image_h * self._scale) / 2
        self.zoom_changed.emit(self._scale)

    def zoom_fit(self) -> None:
        """Fit the image to the widget."""
        self._fit_to_window()
        self.update()

    def zoom_in(self) -> None:
        self._apply_zoom(self.width() / 2, self.height() / 2, ZOOM_FACTOR)

    def zoom_out(self) -> None:
        self._apply_zoom(self.width() / 2, self.height() / 2, 1 / ZOOM_FACTOR)

    def _apply_zoom(self, center_x: float, center_y: float, factor: float) -> None:
        """Zoom around a widget-space anchor point."""
        if self._image_w == 0:
            return
        new_scale = max(MIN_SCALE, min(MAX_SCALE, self._scale * factor))
        if new_scale == self._scale:
            return

        # Keep the anchor point stationary.
        img_x = (center_x - self._offset_x) / (self._image_w * self._scale)
        img_y = (center_y - self._offset_y) / (self._image_h * self._scale)
        self._scale = new_scale
        self._offset_x = center_x - img_x * self._image_w * self._scale
        self._offset_y = center_y - img_y * self._image_h * self._scale

        self.zoom_changed.emit(self._scale)
        self.update()

    def wheelEvent(self, event) -> None:
        if self._image is None:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = ZOOM_FACTOR if delta > 0 else 1 / ZOOM_FACTOR
        self._apply_zoom(event.x(), event.y(), factor)
        event.accept()

    # ── Mouse ────────────────────────────────────────────────────────────
    def mousePressEvent(self, event) -> None:
        if event.button() in (Qt.MiddleButton,) or (
            event.button() == Qt.LeftButton and event.modifiers() & Qt.ControlModifier
        ):
            self._panning = True
            self._pan_start = (event.x(), event.y())
            self.setCursor(Qt.ClosedHandCursor)
            return

        if event.button() == Qt.LeftButton:
            region = self._region_at(event.x(), event.y())
            if region is not None:
                self.region_clicked.emit(region)

    def mouseMoveEvent(self, event) -> None:
        if self._panning:
            dx = event.x() - self._pan_start[0]
            dy = event.y() - self._pan_start[1]
            self._offset_x += dx
            self._offset_y += dy
            self._pan_start = (event.x(), event.y())
            self.update()
            return

        # Hover highlight.
        region = self._region_at(event.x(), event.y())
        if region is not self._hover_region:
            self._hover_region = region
            self.setCursor(Qt.PointingHandCursor if region else Qt.ArrowCursor)
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._panning:
            self._panning = False
            self.setCursor(Qt.ArrowCursor)

    def mouseDoubleClickEvent(self, event) -> None:
        self.zoom_fit()

    def _region_at(self, px: float, py: float) -> AnomalyRegion | None:
        """Find the region under a widget-space point."""
        if self._image is None or not self._regions:
            return None
        img_x, img_y = self._widget_to_image(px, py)
        # Search from the highest score down so the strongest region wins.
        for region in sorted(self._regions, key=lambda r: r.score, reverse=True):
            rect = self._region_to_image_rect(region)
            if rect is not None and rect.contains(img_x, img_y):
                return region
        return None

    # ── Painting ─────────────────────────────────────────────────────────
    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)

        painter.fillRect(self.rect(), QColor(PALETTE["canvas"]))

        if self._image is None:
            painter.setPen(QColor(PALETTE["text_subtle"]))
            painter.drawText(self.rect(), Qt.AlignCenter, "未加载图片")
            painter.end()
            return

        dest = QRectF(
            self._offset_x,
            self._offset_y,
            self._image_w * self._scale,
            self._image_h * self._scale,
        )
        painter.drawPixmap(dest.toRect(), self._image)

        # ── Regions ───────────────────────────────────────────────────────
        if self._regions:
            for region in self._regions:
                rect = self._region_to_image_rect(region)
                if rect is None:
                    continue

                # Convert to widget coordinates first: the viewport is in
                # widget pixels, so the culling test has to happen there
                # too. Comparing the image-space rect against the widget
                # viewport would cull regions that are actually visible.
                widget_rect = QRectF(
                    self._offset_x + rect.x() * self._scale,
                    self._offset_y + rect.y() * self._scale,
                    rect.width() * self._scale,
                    rect.height() * self._scale,
                )

                # Cull regions entirely outside the viewport. `QRectF` is
                # used on both sides because `QRect.intersects()` only
                # accepts a `QRect`, not a `QRectF`.
                viewport = QRectF(self.rect())
                if not viewport.intersects(widget_rect):
                    continue

                hovered = region is self._hover_region
                color = QColor(PALETTE["success"] if hovered else PALETTE["danger"])
                color.setAlpha(230 if hovered else 190)

                pen = QPen(color)
                pen.setWidth(3 if hovered else 2)
                painter.setPen(pen)
                painter.setBrush(Qt.NoBrush)

                painter.drawRect(widget_rect)

                if hovered:
                    painter.setBrush(QColor(PALETTE["danger_soft"]))
                    painter.drawRect(widget_rect)

                # Score label.
                if self._scale >= 0.25:
                    self._paint_label(painter, widget_rect, f"{region.score:.3f}", color)

        # ── HUD ───────────────────────────────────────────────────────────
        self._paint_hud(painter)

        painter.end()

    def _paint_label(self, painter: QPainter, rect: QRectF, text: str, color: QColor) -> None:
        """Draw a small filled label above a region box."""
        font = QFont()
        font.setPixelSize(LABEL_FONT_SIZE)
        font.setBold(True)
        painter.setFont(font)

        metrics = painter.fontMetrics()
        text_w = metrics.horizontalAdvance(text)
        text_h = metrics.height()

        x = rect.left()
        y = rect.top() - text_h - LABEL_PADDING
        if y < 0:
            # Not enough room above — draw inside the box instead.
            y = rect.top() + 2

        bg = QRectF(x, y, text_w + LABEL_PADDING * 2, text_h + 2)
        painter.fillRect(bg, QColor(PALETTE["ink"]))
        painter.setPen(color)
        painter.drawText(bg, Qt.AlignCenter, text)

    def _paint_hud(self, painter: QPainter) -> None:
        """Draw the status overlay in the bottom-left corner."""
        font = QFont()
        font.setPixelSize(11)
        painter.setFont(font)

        if self._is_anomalous:
            status = f"异常  峰值 {self._max_score:.4f}  阈值 {self._threshold:.4f}"
            color = QColor(PALETTE["danger"])
        else:
            status = f"正常  峰值 {self._max_score:.4f}  阈值 {self._threshold:.4f}"
            color = QColor(PALETTE["success"])

        metrics = painter.fontMetrics()
        text_w = metrics.horizontalAdvance(status)
        box = QRectF(8, self.height() - 30, text_w + 16, 22)

        painter.fillRect(box, QColor(PALETTE["bg_deep"]))
        painter.setPen(color)
        painter.drawText(box, Qt.AlignCenter, status)

        # Zoom indicator, bottom-right.
        zoom_text = f"{int(self._scale * 100)}%"
        zw = metrics.horizontalAdvance(zoom_text)
        zbox = QRectF(self.width() - zw - 20, self.height() - 30, zw + 14, 22)
        painter.fillRect(zbox, QColor(PALETTE["bg_deep"]))
        painter.setPen(QColor(PALETTE["text_subtle"]))
        painter.drawText(zbox, Qt.AlignCenter, zoom_text)

"""Tests for the shared UI chrome (theme, icons, canvas)."""
import numpy as np
from PyQt5.QtGui import QPaintEvent, QPixmap

from src.core.types import AnomalyRegion
from src.ui.canvas import AnomalyCanvas, numpy_to_qpixmap


def _paint(canvas: AnomalyCanvas) -> None:
    """Run ``paintEvent`` directly so exceptions are not swallowed.

    PyQt5 catches exceptions raised inside a paint event, prints them to
    stderr and carries on. Calling ``paintEvent`` ourselves surfaces the
    exception normally, which is what makes a regression test possible.
    """
    canvas.paintEvent(QPaintEvent(canvas.rect()))


class TestTheme:
    def test_palette_has_the_expected_keys(self):
        from src.ui.theme import PALETTE

        for key in ("bg", "panel", "line", "text", "text_muted", "primary", "danger"):
            assert key in PALETTE

    def test_text_style_returns_a_stylesheet(self):
        from src.ui.theme import text_style

        for kind in ("display", "section", "body", "hint", "muted"):
            assert text_style(kind)

    def test_set_button_role_sets_a_property(self, qapp):
        from PyQt5.QtWidgets import QPushButton

        from src.ui.theme import set_button_role

        button = QPushButton("x")
        set_button_role(button, "primary")
        assert button.property("role") == "primary"

    def test_set_surface_sets_a_property(self, qapp):
        from PyQt5.QtWidgets import QWidget

        from src.ui.theme import set_surface

        widget = QWidget()
        set_surface(widget, "panel")
        assert widget.property("surface") == "panel"


class TestIcons:
    def test_known_icons_render(self):
        from PyQt5.QtGui import QIcon

        from src.ui.icons import icon

        for name in ("new_project", "open_project", "train", "model", "results", "detect"):
            assert isinstance(icon(name), QIcon), f"icon '{name}' did not render"

    def test_unknown_icon_falls_back_without_crashing(self):
        from PyQt5.QtGui import QIcon

        from src.ui.icons import icon

        assert isinstance(icon("definitely_not_an_icon"), QIcon)


class TestNumpyToPixmap:
    def test_converts_an_rgb_array(self):
        array = np.zeros((20, 30, 3), dtype=np.uint8)
        pixmap = numpy_to_qpixmap(array)
        assert not pixmap.isNull()
        assert pixmap.width() == 30
        assert pixmap.height() == 20

    def test_handles_a_grayscale_array(self):
        array = np.zeros((20, 30), dtype=np.uint8)
        pixmap = numpy_to_qpixmap(array)
        assert not pixmap.isNull()


class TestAnomalyCanvas:
    def test_starts_without_an_image(self, qapp):
        canvas = AnomalyCanvas()
        assert canvas.has_image() is False

    def test_accepts_an_image(self, qapp):
        canvas = AnomalyCanvas()
        canvas.set_image(QPixmap(100, 100))
        assert canvas.has_image() is True

    def test_clear_detection_is_safe(self, qapp):
        canvas = AnomalyCanvas()
        canvas.set_image(QPixmap(100, 100))
        canvas.clear_detection()

    def test_set_detection_is_accepted(self, qapp):
        canvas = AnomalyCanvas()
        canvas.set_image(QPixmap(100, 100))
        canvas.set_detection(
            regions=[AnomalyRegion(5, 5, 10, 10, 0.9, 100)],
            map_shape=(50, 50),
            max_score=0.9,
            threshold=0.5,
            is_anomalous=True,
        )

    def test_zoom_controls_do_not_crash(self, qapp):
        canvas = AnomalyCanvas()
        canvas.set_image(QPixmap(100, 100))
        canvas.zoom_in()
        canvas.zoom_out()
        canvas.zoom_fit()

    def test_paint_event_with_regions_does_not_raise(self, qapp):
        """Regression: painting a region must not raise.

        The viewport culling test used ``QRect.intersects(QRectF)``, which
        PyQt5 rejects with ``TypeError: argument 1 has unexpected type
        'QRectF'``.

        Because the exception happens inside a Qt paint event, PyQt5
        swallows it and prints a traceback to stderr — the region silently
        never gets drawn and the app shows no error. Calling
        ``paintEvent`` directly surfaces the exception, so the test can
        assert on it.
        """
        canvas = AnomalyCanvas()
        canvas.resize(400, 300)
        canvas.set_image(QPixmap(200, 200))
        canvas.set_detection(
            regions=[AnomalyRegion(10, 10, 30, 30, 0.9, 900)],
            map_shape=(100, 100),
            max_score=0.9,
            threshold=0.5,
            is_anomalous=True,
        )
        _paint(canvas)

    def test_paint_event_with_many_regions_does_not_raise(self, qapp):
        """Many regions exercise the culling branch repeatedly."""
        canvas = AnomalyCanvas()
        canvas.resize(400, 300)
        canvas.set_image(QPixmap(200, 200))
        canvas.set_detection(
            regions=[AnomalyRegion(i * 10, i * 10, 20, 20, 0.5 + i / 100, 400)
                     for i in range(20)],
            map_shape=(100, 100),
            max_score=0.9,
            threshold=0.5,
            is_anomalous=True,
        )
        _paint(canvas)

    def test_paint_event_without_an_image_is_safe(self, qapp):
        canvas = AnomalyCanvas()
        canvas.resize(200, 200)
        _paint(canvas)

    def test_paint_event_with_a_hovered_region_does_not_raise(self, qapp):
        """The hovered branch draws a filled box and a score label."""
        canvas = AnomalyCanvas()
        canvas.resize(400, 300)
        canvas.set_image(QPixmap(200, 200))
        canvas.set_detection(
            regions=[AnomalyRegion(10, 10, 30, 30, 0.9, 900)],
            map_shape=(100, 100),
            max_score=0.9,
            threshold=0.5,
            is_anomalous=True,
        )
        canvas._hover_region = canvas._regions[0]
        _paint(canvas)

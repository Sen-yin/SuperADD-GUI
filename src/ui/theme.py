"""Industrial dark theme and shared style helpers for PyQt5.

Adapted from the sibling ``autolabel-dock`` project's ``src/ui/theme.py``.
The palette and QSS conventions are kept identical so the two applications
feel like the same product family.

Convention: widgets carry a *role* dynamic property (e.g. ``role="primary"``)
or a *surface* dynamic property (e.g. ``surface="panel"``) which the global
QSS targets. This keeps per-widget stylesheets out of the code entirely.
"""

from __future__ import annotations

from PyQt5.QtCore import Qt

FONT_STACK = (
    '"Segoe UI", "Microsoft YaHei UI", "PingFang SC", '
    '"Noto Sans CJK SC", "Source Han Sans SC", "Helvetica Neue", Arial, sans-serif'
)

MONO_STACK = (
    '"Cascadia Mono", "JetBrains Mono", "Consolas", '
    '"Microsoft YaHei Mono", "Courier New", monospace'
)

PALETTE = {
    "bg": "#101418",
    "bg_deep": "#0b0f12",
    "canvas": "#0c1116",
    "panel": "#151b20",
    "panel_alt": "#1b2229",
    "panel_raised": "#202932",
    "line": "#2a343d",
    "line_strong": "#3b4752",
    "text": "#d8dee9",
    "text_muted": "#9aa7b2",
    "text_subtle": "#6f7b86",
    "ink": "#081016",
    "primary": "#38bdf8",
    "primary_hover": "#67d5ff",
    "primary_pressed": "#0ea5e9",
    "primary_soft": "#102836",
    "success": "#7dd3a8",
    "success_soft": "#173527",
    "danger": "#f87171",
    "danger_soft": "#3a1d20",
    "warning": "#fbbf77",
    "warning_soft": "#3a2a18",
    "violet": "#b6a7ff",
    "teal": "#5eead4",
}

STYLESHEET = f"""
QWidget {{
    background: {PALETTE['bg']};
    color: {PALETTE['text']};
    font-family: {FONT_STACK};
    font-size: 13px;
}}

QMainWindow::separator {{
    background: {PALETTE['line']};
    width: 1px;
    height: 1px;
}}

QToolTip {{
    background: {PALETTE['panel_raised']};
    color: {PALETTE['text']};
    border: 1px solid {PALETTE['line_strong']};
    padding: 4px 6px;
}}

/* ── Buttons ───────────────────────────────────────────────────────── */
QPushButton {{
    background: {PALETTE['panel_alt']};
    color: {PALETTE['text']};
    border: 1px solid {PALETTE['line_strong']};
    border-radius: 6px;
    padding: 7px 14px;
    min-height: 18px;
}}
QPushButton:hover {{
    background: {PALETTE['panel_raised']};
    border-color: {PALETTE['primary']};
}}
QPushButton:pressed {{
    background: {PALETTE['primary_soft']};
}}
QPushButton:disabled {{
    background: {PALETTE['panel']};
    color: {PALETTE['text_subtle']};
    border-color: {PALETTE['line']};
}}

QPushButton[role="primary"] {{
    background: {PALETTE['primary']};
    color: {PALETTE['ink']};
    border: 1px solid {PALETTE['primary']};
    font-weight: 600;
}}
QPushButton[role="primary"]:hover {{
    background: {PALETTE['primary_hover']};
    border-color: {PALETTE['primary_hover']};
}}
QPushButton[role="primary"]:pressed {{
    background: {PALETTE['primary_pressed']};
}}
QPushButton[role="primary"]:disabled {{
    background: {PALETTE['panel_alt']};
    color: {PALETTE['text_subtle']};
    border-color: {PALETTE['line']};
}}

QPushButton[role="danger"] {{
    background: {PALETTE['danger_soft']};
    color: {PALETTE['danger']};
    border: 1px solid {PALETTE['danger']};
}}
QPushButton[role="danger"]:hover {{
    background: {PALETTE['danger']};
    color: {PALETTE['ink']};
}}

QPushButton[role="success"] {{
    background: {PALETTE['success_soft']};
    color: {PALETTE['success']};
    border: 1px solid {PALETTE['success']};
}}
QPushButton[role="success"]:hover {{
    background: {PALETTE['success']};
    color: {PALETTE['ink']};
}}

QPushButton[role="ghost"] {{
    background: transparent;
    border: 1px solid transparent;
    color: {PALETTE['text_muted']};
}}
QPushButton[role="ghost"]:hover {{
    background: {PALETTE['panel_alt']};
    color: {PALETTE['text']};
}}

/* ── Inputs ────────────────────────────────────────────────────────── */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {{
    background: {PALETTE['bg_deep']};
    color: {PALETTE['text']};
    border: 1px solid {PALETTE['line_strong']};
    border-radius: 5px;
    padding: 5px 8px;
    selection-background-color: {PALETTE['primary']};
    selection-color: {PALETTE['ink']};
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus,
QComboBox:focus, QPlainTextEdit:focus, QTextEdit:focus {{
    border-color: {PALETTE['primary']};
}}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
    background: {PALETTE['panel']};
    color: {PALETTE['text_subtle']};
}}

QComboBox::drop-down {{
    border: none;
    width: 20px;
}}
QComboBox QAbstractItemView {{
    background: {PALETTE['panel_raised']};
    color: {PALETTE['text']};
    border: 1px solid {PALETTE['line_strong']};
    selection-background-color: {PALETTE['primary_soft']};
    outline: none;
}}

QCheckBox, QRadioButton {{
    spacing: 7px;
}}
QCheckBox::indicator, QRadioButton::indicator {{
    width: 15px;
    height: 15px;
    border: 1px solid {PALETTE['line_strong']};
    background: {PALETTE['bg_deep']};
}}
QCheckBox::indicator {{ border-radius: 3px; }}
QRadioButton::indicator {{ border-radius: 8px; }}
QCheckBox::indicator:checked {{
    background: {PALETTE['primary']};
    border-color: {PALETTE['primary']};
}}
QRadioButton::indicator:checked {{
    background: {PALETTE['primary']};
    border: 5px solid {PALETTE['bg_deep']};
    outline: 1px solid {PALETTE['primary']};
}}

/* ── Sliders ───────────────────────────────────────────────────────── */
QSlider::groove:horizontal {{
    height: 4px;
    background: {PALETTE['line']};
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background: {PALETTE['primary']};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {PALETTE['text']};
    width: 13px;
    margin: -5px 0;
    border-radius: 6px;
}}
QSlider::handle:horizontal:hover {{
    background: {PALETTE['primary_hover']};
}}

/* ── Lists / trees / tables ────────────────────────────────────────── */
QListWidget, QTreeWidget, QTableWidget, QTableView, QTreeView {{
    background: {PALETTE['bg_deep']};
    alternate-background-color: {PALETTE['panel']};
    border: 1px solid {PALETTE['line']};
    border-radius: 6px;
    outline: none;
}}
QListWidget::item, QTreeWidget::item {{
    padding: 5px 4px;
    border-radius: 4px;
}}
QListWidget::item:hover, QTreeWidget::item:hover {{
    background: {PALETTE['panel_alt']};
}}
QListWidget::item:selected, QTreeWidget::item:selected,
QTableWidget::item:selected {{
    background: {PALETTE['primary_soft']};
    color: {PALETTE['text']};
}}
QHeaderView::section {{
    background: {PALETTE['panel_alt']};
    color: {PALETTE['text_muted']};
    border: none;
    border-right: 1px solid {PALETTE['line']};
    border-bottom: 1px solid {PALETTE['line']};
    padding: 6px 8px;
    font-weight: 600;
}}

/* ── Group boxes ───────────────────────────────────────────────────── */
QGroupBox {{
    background: {PALETTE['panel']};
    border: 1px solid {PALETTE['line']};
    border-radius: 8px;
    margin-top: 14px;
    padding: 12px 10px 10px 10px;
    font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 6px;
    color: {PALETTE['primary']};
}}

/* ── Tabs ──────────────────────────────────────────────────────────── */
QTabWidget::pane {{
    border: 1px solid {PALETTE['line']};
    border-radius: 8px;
    background: {PALETTE['panel']};
    top: -1px;
}}
QTabBar::tab {{
    background: transparent;
    color: {PALETTE['text_muted']};
    padding: 8px 18px;
    margin-right: 2px;
    border: 1px solid transparent;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
}}
QTabBar::tab:hover {{
    color: {PALETTE['text']};
    background: {PALETTE['panel_alt']};
}}
QTabBar::tab:selected {{
    background: {PALETTE['panel']};
    color: {PALETTE['primary']};
    border: 1px solid {PALETTE['line']};
    border-bottom-color: {PALETTE['panel']};
}}

/* ── Splitters / scrollbars ────────────────────────────────────────── */
QSplitter::handle {{
    background: {PALETTE['line']};
}}
QSplitter::handle:horizontal {{ width: 3px; }}
QSplitter::handle:vertical {{ height: 3px; }}
QSplitter::handle:hover {{ background: {PALETTE['primary']}; }}

QScrollBar:vertical {{
    background: transparent;
    width: 11px;
    margin: 0;
}}
QScrollBar::handle:vertical {{
    background: {PALETTE['line_strong']};
    border-radius: 5px;
    min-height: 28px;
}}
QScrollBar::handle:vertical:hover {{ background: {PALETTE['primary']}; }}
QScrollBar:horizontal {{
    background: transparent;
    height: 11px;
    margin: 0;
}}
QScrollBar::handle:horizontal {{
    background: {PALETTE['line_strong']};
    border-radius: 5px;
    min-width: 28px;
}}
QScrollBar::handle:horizontal:hover {{ background: {PALETTE['primary']}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

/* ── Progress bar ──────────────────────────────────────────────────── */
QProgressBar {{
    background: {PALETTE['bg_deep']};
    border: 1px solid {PALETTE['line']};
    border-radius: 5px;
    text-align: center;
    height: 17px;
    color: {PALETTE['text']};
}}
QProgressBar::chunk {{
    background: {PALETTE['primary']};
    border-radius: 4px;
}}

/* ── Misc ──────────────────────────────────────────────────────────── */
QStatusBar {{
    background: {PALETTE['bg_deep']};
    border-top: 1px solid {PALETTE['line']};
    color: {PALETTE['text_muted']};
}}
QStatusBar::item {{ border: none; }}

QMenuBar {{
    background: {PALETTE['bg_deep']};
    border-bottom: 1px solid {PALETTE['line']};
}}
QMenuBar::item {{ padding: 6px 11px; background: transparent; }}
QMenuBar::item:selected {{ background: {PALETTE['panel_alt']}; }}

QMenu {{
    background: {PALETTE['panel_raised']};
    border: 1px solid {PALETTE['line_strong']};
    border-radius: 6px;
    padding: 4px;
}}
QMenu::item {{ padding: 6px 24px 6px 20px; border-radius: 4px; }}
QMenu::item:selected {{ background: {PALETTE['primary_soft']}; }}
QMenu::separator {{ height: 1px; background: {PALETTE['line']}; margin: 4px 8px; }}

QMessageBox, QDialog {{ background: {PALETTE['bg']}; }}

QWidget[surface="panel"] {{
    background: {PALETTE['panel']};
    border: 1px solid {PALETTE['line']};
    border-radius: 8px;
}}

QWidget[role="list-item"] {{
    border-radius: 6px;
}}
"""


def apply_theme(app) -> None:
    """Apply the shared industrial dark theme to a QApplication."""
    app.setStyleSheet(STYLESHEET)


def _refresh_style(widget) -> None:
    """Force a widget to re-evaluate its QSS after a dynamic property changed."""
    style = widget.style()
    if style is not None:
        style.unpolish(widget)
        style.polish(widget)
    widget.update()


def set_widget_role(widget, role: str):
    """Attach a QSS role dynamic property and refresh the widget style."""
    widget.setProperty("role", role)
    if hasattr(widget, "setCursor") and role not in {"passive", "list-item"}:
        widget.setCursor(Qt.PointingHandCursor)
    _refresh_style(widget)
    return widget


def set_button_role(button, role: str):
    """Mark a button as a named action role for global QSS styling."""
    return set_widget_role(button, role)


def set_surface(widget, surface: str):
    """Mark a widget as a named surface for global QSS styling."""
    widget.setProperty("surface", surface)
    _refresh_style(widget)
    return widget


def text_style(kind: str = "body") -> str:
    """Return a small inline stylesheet for the given text kind.

    Kinds: ``display``, ``title``, ``section``, ``body``, ``hint``, ``mono``.
    """
    styles = {
        "display": (
            f"font-size: 25px; font-weight: 700; color: {PALETTE['text']}; "
            "letter-spacing: 0.5px;"
        ),
        "title": (
            f"font-size: 16px; font-weight: 600; color: {PALETTE['text']};"
        ),
        "section": (
            f"font-size: 12px; font-weight: 700; color: {PALETTE['primary']}; "
            "letter-spacing: 1.1px; text-transform: uppercase;"
        ),
        "body": f"font-size: 13px; color: {PALETTE['text']};",
        "hint": f"font-size: 12px; color: {PALETTE['text_muted']};",
        "mono": f"font-family: {MONO_STACK}; font-size: 12px; color: {PALETTE['text_muted']};",
    }
    return styles.get(kind, styles["body"])

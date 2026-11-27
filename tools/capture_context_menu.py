"""Capture the welcome page's recent-project context menu."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

# torch must be imported before PyQt5 on Windows — see src/_bootstrap.py.
# The import order here is deliberate; do not let the linter reorder it.
from PyQt5.QtCore import QPoint
from PyQt5.QtWidgets import QApplication, QMenu

import src  # noqa: F401  (eager torch import)
from src.core.config import AppConfig
from src.ui.theme import apply_theme
from src.ui.views.welcome import WelcomePage

OUT = pathlib.Path(".downloads/gui_shots")


def main() -> None:
    app = QApplication([])
    apply_theme(app)

    cfg = AppConfig()
    cfg.recent_projects = [
        r"C:\Users\Admin\Desktop\SuperADD\data\连接法兰模型_项目",
        r"C:\Users\Admin\Desktop\SuperADD\data\示例项目",
    ]

    page = WelcomePage(cfg)
    page.resize(1500, 700)
    page.show()
    app.processEvents()

    # Build the menu without blocking, so it can be photographed.
    button = page.recent_buttons()[0]

    def fake_exec(self, pos):
        self.popup(pos)
        app.processEvents()

    original = QMenu.exec_
    QMenu.exec_ = fake_exec
    try:
        button.customContextMenuRequested.emit(QPoint(20, 20))
        app.processEvents()
    finally:
        QMenu.exec_ = original

    OUT.mkdir(parents=True, exist_ok=True)
    shot = OUT / "08_recent_context_menu.png"
    page.grab().save(str(shot))
    print(f"saved {shot}")


if __name__ == "__main__":
    main()

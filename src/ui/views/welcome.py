"""Welcome page — the startup screen.

Pure view: it renders the intro, the two primary actions (new / open
project) and the recent-projects list. It emits signals; it never touches
the filesystem or the controllers directly.
"""

from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from src.core.config import AppConfig
from src.ui.icons import icon
from src.ui.theme import set_button_role, set_surface, text_style

#: Object name given to the recent-project buttons, so they can be found
#: without matching the other buttons on the page.
RECENT_BUTTON_OBJECT_NAME = "recentProjectButton"


class WelcomePage(QWidget):
    """Startup page with project creation, opening and recent projects.

    Signals:
        open_requested(str): A project directory was chosen — either from the
            "open project" button or by clicking a recent-project entry.
        remove_requested(str): The user asked to drop a recent-project entry.
            Arguments: the project directory. The files on disk are not
            touched — only the bookmark is removed.
    """

    #: Emitted with a project directory when a recent project is clicked.
    open_requested = pyqtSignal(str)

    #: Emitted with a project directory when an entry should be forgotten.
    remove_requested = pyqtSignal(str)

    def __init__(self, app_config: AppConfig, parent=None):
        super().__init__(parent)
        self._app_config = app_config
        self._init_ui()

    # ── UI construction ──────────────────────────────────────────────────
    def _init_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(56, 44, 56, 44)
        layout.setSpacing(36)

        # ── Left: intro + actions ────────────────────────────────────────
        intro = QWidget()
        intro_layout = QVBoxLayout(intro)
        intro_layout.setSpacing(12)

        title = QLabel("SuperADD")
        title.setStyleSheet(text_style("display"))
        intro_layout.addWidget(title)

        subtitle = QLabel("基于 DINOv3 的无监督工业异常检测 · 图形化训练平台")
        subtitle.setStyleSheet(text_style("hint"))
        intro_layout.addWidget(subtitle)

        intro_layout.addSpacing(18)

        self.btn_new = QPushButton(icon("new_project"), "新建项目")
        self.btn_new.setMinimumWidth(150)
        set_button_role(self.btn_new, "primary")
        intro_layout.addWidget(self.btn_new)

        self.btn_open = QPushButton(icon("open_project"), "打开项目")
        self.btn_open.setMinimumWidth(150)
        set_button_role(self.btn_open, "secondary")
        intro_layout.addWidget(self.btn_open)

        intro_layout.addSpacing(24)

        tips_label = QLabel("使用流程")
        tips_label.setStyleSheet(text_style("section"))
        intro_layout.addWidget(tips_label)

        tips = QLabel(
            "1. 新建项目并选择数据集文件夹\n"
            "2. 在「训练」页调整超参数并开始训练\n"
            "3. 在「模型」页选择已训练模型\n"
            "4. 在「数据」页对图片执行检测并查看标注"
        )
        tips.setStyleSheet(text_style("body"))
        intro_layout.addWidget(tips)

        intro_layout.addStretch(1)
        layout.addWidget(intro, 1)

        # ── Right: recent projects ───────────────────────────────────────
        recent_panel = QWidget()
        set_surface(recent_panel, "panel")
        recent_layout = QVBoxLayout(recent_panel)
        recent_layout.setContentsMargins(18, 16, 18, 16)
        recent_layout.setSpacing(8)

        recent_title = QLabel("最近的项目")
        recent_title.setStyleSheet(text_style("section"))
        recent_layout.addWidget(recent_title)

        # The list is not capped any more, so it has to scroll once it
        # outgrows the panel.
        self._recent_scroll = QScrollArea()
        self._recent_scroll.setWidgetResizable(True)
        self._recent_scroll.setFrameShape(QFrame.NoFrame)
        self._recent_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._recent_scroll.setMinimumHeight(160)

        self.recent_list = QWidget()
        self._recent_layout = QVBoxLayout(self.recent_list)
        self._recent_layout.setContentsMargins(0, 0, 0, 0)
        self._recent_layout.setSpacing(4)
        self._recent_layout.setAlignment(Qt.AlignTop)
        self._recent_scroll.setWidget(self.recent_list)

        recent_layout.addWidget(self._recent_scroll, 1)
        recent_layout.addStretch(0)

        layout.addWidget(recent_panel, 1)
        self._rebuild_recent()

    def _rebuild_recent(self) -> None:
        """Rebuild the recent-project buttons."""
        while self._recent_layout.count():
            item = self._recent_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                # Detach from the parent right away — `deleteLater` only
                # schedules the delete, so the widget would otherwise still
                # be found by `findChildren` until the event loop runs.
                widget.setParent(None)
                widget.deleteLater()

        if not self._app_config.recent_projects:
            empty = QLabel("还没有最近的项目")
            empty.setStyleSheet(text_style("hint"))
            self._recent_layout.addWidget(empty)
            return

        for path in self._app_config.recent_projects:
            btn = QPushButton(icon("folder"), Path(path).name or path)
            btn.setObjectName(RECENT_BUTTON_OBJECT_NAME)
            btn.setToolTip(path)
            btn.setStyleSheet(
                "text-align: left; padding-left: 10px; font-size: 12px;"
            )
            btn.clicked.connect(
                lambda _checked=False, p=path: self.open_requested.emit(p)
            )
            # Right-clicking an entry offers to forget it.
            btn.setContextMenuPolicy(Qt.CustomContextMenu)
            btn.customContextMenuRequested.connect(
                lambda pos, b=btn, p=path: self._show_context_menu(b, pos, p)
            )
            if not self._project_exists(path):
                # The folder is gone — the project was moved or deleted
                # outside the app. Say so, so the entry is not mistaken
                # for a working project.
                btn.setText(f"{Path(path).name or path}（文件夹不存在）")
                btn.setToolTip(f"{path}\n（文件夹不存在）")
                btn.setStyleSheet(
                    "text-align: left; padding-left: 10px; font-size: 12px;"
                    "color: #9aa7b2;"
                )
            self._recent_layout.addWidget(btn)

    @staticmethod
    def _project_exists(path: str) -> bool:
        """Whether a recent-project entry still points at a real folder."""
        try:
            return Path(path).is_dir()
        except OSError:
            return False

    def recent_buttons(self) -> list[QPushButton]:
        """The buttons listing the recent projects, in display order."""
        return self.findChildren(QPushButton, RECENT_BUTTON_OBJECT_NAME)

    def _show_context_menu(self, button: QPushButton, pos, path: str) -> None:
        """Show the context menu for a recent-project entry."""
        menu = QMenu(button)

        open_action = menu.addAction(icon("open_project"), "打开项目")
        open_action.triggered.connect(
            lambda: self.open_requested.emit(path)
        )

        menu.addSeparator()

        remove_action = menu.addAction(icon("trash"), "从最近列表移除")
        remove_action.triggered.connect(
            lambda: self.remove_requested.emit(path)
        )

        menu.exec_(button.mapToGlobal(pos))

    def refresh(self) -> None:
        """Rebuild the recent-project list from the current config."""
        self._rebuild_recent()

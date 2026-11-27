"""The "new project" dialog.

Creating a project used to mean two folder pickers in a row, and the second
one demanded an *existing empty* folder — the user had to create the folder
by hand first, and it was easy to pick the wrong one.

This dialog does the work instead:

    数据集:  [C:/data/连接法兰模型        ] [浏览…]
    项目名:  [连接法兰模型                 ]
    位置:    [C:/data                     ] [浏览…]
              → 项目将创建在 C:/data/连接法兰模型

The project folder is *generated* from the name and the location, and the
application then writes the whole structure it needs (``project.json``,
``models/``, ``results/``, …) without the user touching the filesystem.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.core.dataset import discover_dataset
from src.ui.icons import icon
from src.ui.theme import PALETTE, set_button_role, set_surface, text_style

logger = logging.getLogger(__name__)

#: Characters that cannot appear in a folder name on Windows.
_ILLEGAL = re.compile(r'[<>:"/\\|?*\x00-\x1f]')

#: Names Windows refuses to use for a folder.
_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def sanitize_project_name(name: str) -> str:
    """Turn a user-typed name into a usable folder name.

    Strips characters Windows forbids, trims trailing dots and spaces
    (which Windows silently drops), and falls back to a default when
    nothing usable is left.

    Args:
        name: The raw name the user typed.

    Returns:
        A name safe to use as a folder name.
    """
    cleaned = _ILLEGAL.sub("_", name).strip().rstrip(". ")

    # A name made only of underscores carries no information.
    if not cleaned or not cleaned.strip("_"):
        return "项目"

    # A name that is only reserved words (CON, NUL, ...) is not usable.
    if cleaned.upper() in _RESERVED:
        cleaned = f"{cleaned}_项目"

    return cleaned


class NewProjectDialog(QDialog):
    """Collects the dataset folder and the new project's name and location.

    The dialog validates as the user types: an unusable name, an existing
    project or a folder inside the dataset is reported inline rather than
    as an error after the fact.

    Signals:
        None — the dialog returns its result through :meth:`values`.
    """

    def __init__(self, parent=None, last_dataset_dir: str = ""):
        super().__init__(parent)
        self.setWindowTitle("新建项目")
        self.setModal(True)
        self.setMinimumWidth(560)

        self._init_ui(last_dataset_dir)
        self._refresh_preview()

    # ── UI construction ──────────────────────────────────────────────────
    def _init_ui(self, last_dataset_dir: str) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 16)
        layout.setSpacing(14)

        title = QLabel("新建项目")
        title.setStyleSheet(text_style("title"))
        layout.addWidget(title)

        subtitle = QLabel(
            "选择存放图片的数据集文件夹，并给项目起个名字。"
            "项目所需的配置文件会自动生成。"
        )
        subtitle.setStyleSheet(text_style("hint"))
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.setSpacing(10)

        # ── Dataset ─────────────────────────────────────────────────────
        self._dataset_edit = QLineEdit(last_dataset_dir)
        self._dataset_edit.setPlaceholderText("选择包含图片的文件夹…")
        self._dataset_edit.textChanged.connect(self._on_dataset_changed)
        form.addRow("数据集", self._dataset_edit)

        dataset_browse = QPushButton(icon("folder"), "浏览…")
        set_button_role(dataset_browse, "ghost")
        dataset_browse.clicked.connect(self._on_browse_dataset)
        self._dataset_browse = dataset_browse
        form.addRow("", dataset_browse)

        # ── Project name ────────────────────────────────────────────────
        self._name_edit = QLineEdit()
        self._name_edit.setPlaceholderText("项目名称")
        self._name_edit.textChanged.connect(self._on_name_changed)
        form.addRow("项目名", self._name_edit)

        # ── Location ────────────────────────────────────────────────────
        self._location_edit = QLineEdit()
        self._location_edit.setPlaceholderText("项目文件夹的存放位置…")
        self._location_edit.textChanged.connect(self._refresh_preview)
        form.addRow("位置", self._location_edit)

        location_browse = QPushButton(icon("folder"), "浏览…")
        set_button_role(location_browse, "ghost")
        location_browse.clicked.connect(self._on_browse_location)
        self._location_browse = location_browse
        form.addRow("", location_browse)

        layout.addLayout(form)

        # ── Preview ─────────────────────────────────────────────────────
        preview = QWidget()
        set_surface(preview, "panel")
        preview_layout = QVBoxLayout(preview)
        preview_layout.setContentsMargins(12, 10, 12, 10)
        preview_layout.setSpacing(4)

        preview_title = QLabel("将自动生成")
        preview_title.setStyleSheet(text_style("section"))
        preview_layout.addWidget(preview_title)

        self._preview_path = QLabel("")
        self._preview_path.setStyleSheet(text_style("mono"))
        self._preview_path.setWordWrap(True)
        preview_layout.addWidget(self._preview_path)

        self._preview_files = QLabel("")
        self._preview_files.setStyleSheet(text_style("hint"))
        self._preview_files.setWordWrap(True)
        preview_layout.addWidget(self._preview_files)

        layout.addWidget(preview)

        # ── Status line ─────────────────────────────────────────────────
        self._status = QLabel("")
        self._status.setWordWrap(True)
        layout.addWidget(self._status)

        layout.addStretch(1)

        # ── Buttons ─────────────────────────────────────────────────────
        buttons = QHBoxLayout()
        buttons.addStretch(1)

        cancel_btn = QPushButton("取消")
        set_button_role(cancel_btn, "ghost")
        cancel_btn.clicked.connect(self.reject)
        buttons.addWidget(cancel_btn)

        self._create_btn = QPushButton(icon("new_project"), "创建项目")
        set_button_role(self._create_btn, "primary")
        self._create_btn.clicked.connect(self.accept)
        buttons.addWidget(self._create_btn)

        layout.addLayout(buttons)

    # ── Public API ───────────────────────────────────────────────────────
    def values(self) -> tuple[str, str, str]:
        """The chosen values.

        Returns:
            ``(dataset_dir, project_name, project_dir)`` — the raw dataset
            folder, the sanitized project name, and the folder the project
            will be created in.
        """
        dataset = self._dataset_edit.text().strip()
        name = sanitize_project_name(self._name_edit.text().strip())
        location = self._location_edit.text().strip()
        project_dir = str(Path(location) / name) if location else ""
        return dataset, name, project_dir

    def is_valid(self) -> bool:
        """Whether the current input describes a creatable project."""
        return self._create_btn.isEnabled()

    # ── Internals ───────────────────────────────────────────────────────
    def _on_browse_dataset(self) -> None:
        """Pick the dataset folder and pre-fill the project name."""
        start = self._dataset_edit.text().strip() or str(Path.home())
        chosen = QFileDialog.getExistingDirectory(
            self, "选择数据集文件夹（包含图片）", start
        )
        if not chosen:
            return

        self._dataset_edit.setText(chosen)

        # Pre-fill the name from the dataset folder, unless the user
        # already typed something.
        if not self._name_edit.text().strip():
            self._name_edit.setText(Path(chosen).name)

    def _on_browse_location(self) -> None:
        """Pick where the project folder should live."""
        start = self._location_edit.text().strip() or str(Path.home())
        chosen = QFileDialog.getExistingDirectory(
            self, "选择项目的存放位置", start
        )
        if not chosen:
            return
        self._location_edit.setText(chosen)

    def _on_dataset_changed(self) -> None:
        """React to a changed dataset folder."""
        dataset = self._dataset_edit.text().strip()

        # Suggest the dataset's parent as the project's location — the
        # project then sits next to the images, not inside them.
        if dataset and not self._location_edit.text().strip():
            self._location_edit.setText(str(Path(dataset).parent))

        if dataset and not self._name_edit.text().strip():
            self._name_edit.setText(Path(dataset).name)

        self._refresh_preview()

    def _on_name_changed(self) -> None:
        """React to a changed project name."""
        self._refresh_preview()

    def _refresh_preview(self) -> None:
        """Update the preview and the validity of the create button."""
        dataset = self._dataset_edit.text().strip()
        name = self._name_edit.text().strip()
        location = self._location_edit.text().strip()

        problems: list[str] = []

        # ── Dataset checks ──────────────────────────────────────────────
        layout_info = ""
        if not dataset:
            problems.append("请选择数据集文件夹")
        else:
            dataset_path = Path(dataset)
            if not dataset_path.is_dir():
                problems.append(f"数据集文件夹不存在：{dataset}")
            else:
                layout = discover_dataset(dataset_path)
                if layout.total_images == 0:
                    problems.append("数据集文件夹里没有找到图片")
                else:
                    layout_info = layout.summary()

        # ── Name checks ────────────────────────────────────────────────
        safe_name = sanitize_project_name(name)
        if not name.strip():
            problems.append("请填写项目名")
        elif safe_name != name.strip():
            problems.append(f"项目名含有非法字符，将使用「{safe_name}」")

        # ── Location checks ────────────────────────────────────────────
        project_dir = ""
        if not location:
            problems.append("请选择项目的存放位置")
        else:
            location_path = Path(location)
            if not location_path.is_dir():
                problems.append(f"存放位置不存在：{location}")
            else:
                project_path = location_path / safe_name
                project_dir = str(project_path)

                if project_path.exists():
                    if (project_path / "project.json").exists():
                        problems.append("这里已经有一个同名项目了")
                    else:
                        problems.append("同名文件夹已存在，将直接使用它")

                # The project must not live inside the dataset.
                if dataset:
                    try:
                        resolved = Path(project_dir).resolve()
                        dataset_resolved = Path(dataset).resolve()
                        if (
                            resolved == dataset_resolved
                            or dataset_resolved in resolved.parents
                        ):
                            problems.append("项目不能放在数据集文件夹里面")
                    except OSError:
                        pass

        # ── Render ──────────────────────────────────────────────────────
        self._preview_path.setText(project_dir or "—")
        self._preview_files.setText(
            "project.json · models/ · results/\n" + (layout_info or "")
        )

        if problems:
            # A name that will merely be sanitized is a warning, not a
            # blocker — the project is still creatable.
            blocking = [p for p in problems if "将使用" not in p]
            self._status.setText("· " + "\n· ".join(problems))
            self._status.setStyleSheet(f"color: {PALETTE['warning']};")
            self._create_btn.setEnabled(not blocking)
        else:
            self._status.setText("✓ 一切就绪，可以创建项目")
            self._status.setStyleSheet(f"color: {PALETTE['success']};")
            self._create_btn.setEnabled(True)

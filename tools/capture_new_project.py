"""Capture the new-project dialog."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

# torch must be imported before PyQt5 on Windows — see src/_bootstrap.py.
# The import order here is deliberate; do not let the linter reorder it.
from PyQt5.QtWidgets import QApplication

import src  # noqa: F401  (eager torch import)
from src.ui.theme import apply_theme
from src.ui.views.new_project import NewProjectDialog

OUT = pathlib.Path(".downloads/gui_shots")
DATASET = pathlib.Path("data/连接法兰模型").resolve()


def main() -> None:
    app = QApplication([])
    apply_theme(app)

    dialog = NewProjectDialog()
    dialog._dataset_edit.setText(str(DATASET))
    dialog._location_edit.setText(str(DATASET.parent))
    dialog.show()
    app.processEvents()

    OUT.mkdir(parents=True, exist_ok=True)
    shot = OUT / "09_new_project.png"
    dialog.grab().save(str(shot))
    print(f"saved {shot}")

    # And a second shot showing the "not ready" state.
    empty = NewProjectDialog()
    empty.show()
    app.processEvents()
    shot2 = OUT / "10_new_project_empty.png"
    empty.grab().save(str(shot2))
    print(f"saved {shot2}")


if __name__ == "__main__":
    main()

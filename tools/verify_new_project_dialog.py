"""End-to-end check of the new-project dialog flow.

Confirms that a project created through the dialog has every file it
needs, and that nothing lands in the dataset folder.
"""

import pathlib
import shutil
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

# torch must be imported before PyQt5 on Windows — see src/_bootstrap.py.
# The import order here is deliberate; do not let the linter reorder it.
from PyQt5.QtWidgets import QApplication

import src  # noqa: F401  (eager torch import)
from src.app import MainWindow
from src.core.results import results_dir
from src.ui.theme import apply_theme
from src.ui.views.new_project import NewProjectDialog

DATASET = pathlib.Path("data/连接法兰模型").resolve()
SANDBOX = pathlib.Path(".downloads/dialog_project").resolve()


def main() -> None:
    app = QApplication([])
    apply_theme(app)

    # Start from a clean slate.
    if SANDBOX.exists():
        shutil.rmtree(SANDBOX)
    SANDBOX.mkdir(parents=True)

    window = MainWindow(config_path=pathlib.Path(".downloads/verify_cfg.json"))
    try:
        # ── The dialog ──────────────────────────────────────────────────
        dialog = NewProjectDialog(window)
        dialog._dataset_edit.setText(str(DATASET))
        dialog._location_edit.setText(str(SANDBOX))
        app.processEvents()

        dataset_dir, name, project_dir = dialog.values()
        print(f"dataset    : {dataset_dir}")
        print(f"name       : {name}")
        print(f"project dir: {project_dir}")
        print(f"valid      : {dialog.is_valid()}")

        assert dialog.is_valid(), "the dialog rejected a valid setup"

        # ── Create it ────────────────────────────────────────────────────
        window._project_ctrl.create(project_dir, name, dataset_dir)
        window._after_project_changed()

        project = window._project_ctrl.project
        layout = window._project_ctrl.layout

        print(f"\ncreated    : {project.project_dir}")
        print(f"dataset    : {project.config.dataset_dir}")
        print(f"summary    : {project.config.dataset_summary}")
        print(f"train      : {project.config.train_image_count}")
        print(f"val        : {project.config.val_image_count}")
        print(f"results    : {results_dir(project.project_dir)}")

        assert layout is not None, "the dataset was not scanned"
        assert project.config.train_image_count > 0, "the counts were not recorded"

        # ── The generated structure ──────────────────────────────────────
        print("\ngenerated files:")
        for path in sorted(project.project_dir.rglob("*")):
            rel = path.relative_to(project.project_dir)
            if path.is_dir():
                print(f"  {rel}/")
            else:
                print(f"  {rel}  ({path.stat().st_size}b)")

        required = [
            project.project_dir / "project.json",
            project.project_dir / "models" / "registry.json",
            project.project_dir / "results",
            project.project_dir / "results" / "latest",
        ]
        for item in required:
            assert item.exists(), f"missing: {item}"

        # ── Nothing may leak into the dataset ───────────────────────────
        stray = []
        for name in ("models", "results", "project.json"):
            candidate = DATASET / name
            if candidate.exists():
                stray.append(str(candidate))
        print(f"\nstray in dataset: {stray}")
        assert not stray, f"files leaked into the dataset: {stray}"

        print("\nOK — the dialog generates a complete project.")
    finally:
        window.close()


if __name__ == "__main__":
    main()

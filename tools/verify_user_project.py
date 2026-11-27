"""End-to-end check against the user's real project.

Confirms the three reported problems are gone:

1. the project points at the real image folder
2. the trained model lives in the project's models/ folder
3. a tested image is saved into the project's results/ folder
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

# torch must be imported before PyQt5 on Windows — see src/_bootstrap.py.
# The import order here is deliberate; do not let the linter reorder it.
import src  # noqa: F401, I001  (eager torch import)

from PyQt5.QtWidgets import QApplication

from src.app import MainWindow
from src.core.results import results_dir
from src.core.types import DetectionResult
from src.ui.theme import apply_theme

PROJECT = pathlib.Path("data/连接法兰模型_项目")
DATASET = pathlib.Path("data/连接法兰模型")


def main() -> None:
    app = QApplication([])
    apply_theme(app)

    window = MainWindow(config_path=pathlib.Path(".downloads/verify_cfg.json"))
    try:
        window._open_project_path(str(PROJECT))
        layout = window._project_ctrl.layout
        registry = window._project_ctrl.registry

        print(f"project        : {PROJECT}")
        print(f"dataset        : {window._project_ctrl.project.config.dataset_dir}")
        print(f"layout         : {layout.description}")
        print(f"train images   : {len(layout.train_images)}")
        print(f"val images     : {len(layout.val_images)}")
        print(f"models dir     : {window._project_ctrl.project.models_dir}")
        print(f"results dir    : {results_dir(PROJECT)}")

        print(f"\nregistered     : {[m.run_id for m in registry.models]}")
        print(f"combo count    : {window._test_panel._model_combo.count()}")
        print(f"combo items    : {window._test_panel._model_combo.itemText(0)!r}")

        assert len(layout.train_images) == 184, "the dataset was not picked up"
        assert registry.models, "the trained model is not registered"

        # A tested image must be saved into the project's results folder.
        image = layout.val_images[0]
        result = DetectionResult(
            image_path=str(image),
            image_size=(1024, 1024),
            max_score=0.9642,
            threshold=0.8697,
            is_anomalous=True,
        )
        window._on_test_finished_with_overlay(result, b"\x89PNG fake")

        out = results_dir(PROJECT)
        saved = sorted(p.name for p in (out / "images").glob("*"))
        print(f"\nsaved results  : {saved}")
        assert saved, "the test result was not saved"

        # Nothing may leak into the dataset folder.
        stray = []
        for name in ("models", "results"):
            folder = DATASET / name
            if folder.exists() and any(folder.iterdir()):
                stray.append(str(folder))
        print(f"stray in data  : {stray}")
        assert not stray, f"files leaked into the dataset: {stray}"

        print("\nOK — all three issues are fixed.")
    finally:
        window.close()


if __name__ == "__main__":
    main()

"""Capture screenshots of the SuperADD GUI using Qt's own renderer.

Runs the real ``MainWindow``, drives it into a representative state (project
open, model registered, detection run) and saves a PNG of the window via
``QWidget.grab()``. This works headlessly and needs no window-manager
cooperation.

Usage::

    python tools/capture_gui.py
    python tools/capture_gui.py --dataset data/mvtec_ad_2/user_carbon
"""
from __future__ import annotations

import argparse
import io
import shutil
import sys
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: F401  (must precede PyQt5 on Windows)
from PyQt5.QtWidgets import QApplication

from src.app import MainWindow
from src.ui.theme import apply_theme

DEFAULT_OUT = ROOT / ".downloads" / "gui_shots"
DEFAULT_DATASET = ROOT / "data" / "连接法兰模型"
DEFAULT_PROJECT = ROOT / ".downloads" / "gui_demo_project"
DEFAULT_MODEL_SRC = ROOT / ".downloads" / "gui_smoke"


def _shot(app: QApplication, window: MainWindow, out: Path, name: str) -> None:
    """Save a screenshot of the window."""
    app.processEvents()
    path = out / f"{name}.png"
    window.grab().save(str(path))
    print(f"   saved {path.relative_to(ROOT)}")


def _goto(window: MainWindow, label: str) -> bool:
    """Switch to the tab with the given label.

    Tab indices shift whenever a page is added, so the capture script
    addresses tabs by their visible label rather than by number.

    Returns:
        Whether the tab was found.
    """
    for index in range(window.tab_widget.count()):
        if window.tab_widget.tabText(index) == label:
            window.tab_widget.setCurrentIndex(index)
            return True
    print(f"   ! tab {label!r} not found")
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--project", default=str(DEFAULT_PROJECT))
    parser.add_argument("--model-src", default=str(DEFAULT_MODEL_SRC))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    project_dir = Path(args.project)
    model_src = Path(args.model_src)

    app = QApplication([])
    apply_theme(app)

    # The capture script must not touch the real user's settings — it
    # would otherwise overwrite the recent-project list and the window
    # geometry in ~/.superadd/config.json.
    window = MainWindow(config_path=ROOT / ".downloads" / "capture_cfg.json")
    window.resize(1500, 940)
    window.show()
    app.processEvents()

    print("1. Welcome page")
    _shot(app, window, out, "01_welcome")

    print("2. Open project")
    if project_dir.exists():
        shutil.rmtree(project_dir)
    window._project_ctrl.create(project_dir, "碳纤维检测", args.dataset)
    window._app_config.add_recent_project(str(project_dir))
    window._after_project_changed()
    _goto(window, "数据")
    _shot(app, window, out, "02_dataset")

    print("3. Train panel")
    _goto(window, "训练")
    _shot(app, window, out, "03_train")

    print("4. Register the model")
    from src.core.model_registry import ModelInfo, ModelRegistry

    registry = ModelRegistry(project_dir / "models")
    registry.load()

    run_id = "demo0001"
    run_dir = registry.model_dir(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    for name in ("model.json", "model.npz"):
        src = model_src / name
        if src.exists():
            shutil.copy2(src, run_dir / name)

    registry.add(
        ModelInfo(
            run_id=run_id,
            name="碳纤维检测 (24 张)",
            dataset_dir=args.dataset,
            train_image_count=24,
            val_image_count=6,
            threshold=0.9105,
            metrics={"auroc": 1.0, "tpr": 100.0, "fpr": 8.3},
        )
    )
    window._models_panel.set_registry(registry)
    window._test_panel.set_registry(registry)
    _goto(window, "模型")
    _shot(app, window, out, "04_models")

    print("5. Test page — empty state")
    # The test page is the only place detection happens now.
    _goto(window, "测试")
    _shot(app, window, out, "05_test_empty")

    print("6. Test page — with a model and an image")
    from src.core.dataset import ImageDataset
    from src.engine.predictor import DetectionOptions, Detector

    holdout = window._project_ctrl.holdout_images()
    if holdout:
        window._test_panel.add_images(list(holdout[:8]))
        window._test_panel.set_selected_model(run_id)
        window._test_panel.select_path(str(holdout[0]))

        model = window._test_ctrl.load_model(run_id, registry.model_dir(run_id))
        threshold = window._test_panel.threshold()

        detector = Detector(model, DetectionOptions(threshold=threshold))
        tensors = ImageDataset([holdout[0]]).load_all()
        result = detector.detect(tensors[0], str(holdout[0]))
        window._test_panel.set_result(result)

    _goto(window, "测试")
    _shot(app, window, out, "06_test")

    print("7. Dataset browser")
    _goto(window, "数据")
    _shot(app, window, out, "07_dataset")

    window.close()
    print("DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())

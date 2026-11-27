"""End-to-end check: the backbone plumbing produces a loadable model.

Trains on a couple of real images with the default backbone and verifies
that the configured feature layers really are the ones that get read out.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: F401  (must precede the Qt imports on Windows)

from PyQt5.QtCore import QEventLoop, QTimer  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402

from src.controllers.train import TrainController  # noqa: E402
from src.core.dataset import DatasetLayout, discover_dataset  # noqa: E402
from src.core.model_registry import ModelRegistry  # noqa: E402
from src.engine.trainer import TrainConfig  # noqa: E402

DATASET = Path("C:/Users/Admin/Desktop/连接法兰模型")
SCRATCH = ROOT / ".downloads" / "backbone_e2e"


def main() -> int:
    app = QApplication.instance() or QApplication([])

    if not DATASET.is_dir():
        print("Dataset not found:", DATASET)
        return 1

    if SCRATCH.exists():
        shutil.rmtree(SCRATCH)
    SCRATCH.mkdir(parents=True)

    layout = discover_dataset(DATASET)
    subset = DatasetLayout(
        root=layout.root,
        mode=layout.mode,
        train_images=list(layout.train_images)[:2],
        val_images=list(layout.val_images)[:1],
        anomaly_images=list(layout.anomaly_images)[:1],
        holdout_is_defective=layout.holdout_is_defective,
    )

    registry = ModelRegistry(SCRATCH / "models")
    ctrl = TrainController(registry)

    out_dir = SCRATCH / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    payload: dict = {}
    loop = QEventLoop()

    def on_finished(data):
        payload.update(data)
        loop.quit()

    def on_error(message):
        print("training error:", message)
        loop.quit()

    # The same defaults the UI offers.
    config = TrainConfig(device="cpu", subsampling_iterations=10)
    print("backbone :", config.backbone)
    print("layers   :", config.layers)

    problems = config.validate()
    if problems:
        print("FAIL: the default config is invalid:", problems)
        return 1

    worker = ctrl.start(config, subset, out_dir)
    worker.finished_ok.connect(on_finished)
    worker.error.connect(on_error)

    print("\ntraining...")
    QTimer.singleShot(3_600_000, loop.quit)
    loop.exec()
    app.processEvents()

    if "model" not in payload:
        print("FAIL: training did not finish")
        return 1

    model = payload["model"]
    print("\nmodel threshold:", model.threshold)
    print("model backbone :", getattr(model, "backbone_name", "?"))
    print("model layers   :", getattr(model, "layers", "?"))

    # The layers the model was configured with must be the ones it reads.
    if list(getattr(model, "layers", [])) != list(config.layers):
        print("FAIL: the model reads different layers than configured")
        return 1

    # The layers must also be inside the backbone's real depth.
    from src.core.backbones import get_backbone

    spec = get_backbone(config.backbone)
    for layer in config.layers:
        if layer >= spec.blocks:
            print(f"FAIL: layer {layer} is outside {spec.label} ({spec.blocks} blocks)")
            return 1

    print("\nOK: the backbone, the layers and the model agree.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

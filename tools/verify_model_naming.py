"""End-to-end check: train for real and verify the model gets a dated name.

Trains a model on the user's actual dataset, then checks that the model
folder, the registry entry and the report all carry the timestamp — the
whole point of the naming feature. The run happens in a scratch folder so
the real project is untouched.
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
from src.core.model_naming import extract_timestamp, is_timestamped  # noqa: E402
from src.core.model_registry import ModelRegistry  # noqa: E402
from src.engine.trainer import TrainConfig  # noqa: E402

DATASET = Path("C:/Users/Admin/Desktop/连接法兰模型")
SCRATCH = ROOT / ".downloads" / "naming_e2e"


def main() -> int:
    app = QApplication.instance() or QApplication([])

    if not DATASET.is_dir():
        print("Dataset not found:", DATASET)
        return 1

    if SCRATCH.exists():
        shutil.rmtree(SCRATCH)
    SCRATCH.mkdir(parents=True)

    layout = discover_dataset(DATASET)
    print("dataset:", layout.summary())
    print("  train images:", len(layout.train_images))
    print("  holdout     :", len(layout.val_images))
    print("  defective   :", len(layout.anomaly_images))

    # A full CPU run over 182 images takes hours. The naming logic does
    # not depend on the number of images, so a small slice proves it.
    subset = DatasetLayout(
        root=layout.root,
        mode=layout.mode,
        train_images=list(layout.train_images)[:4],
        val_images=list(layout.val_images)[:2],
        anomaly_images=list(layout.anomaly_images)[:2],
        holdout_is_defective=layout.holdout_is_defective,
    )
    print("  using a slice of", len(subset.train_images), "images")

    registry = ModelRegistry(SCRATCH / "models")
    ctrl = TrainController(registry)

    out_dir = SCRATCH / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Mirrors what the MainWindow does: start the worker, wait for the
    # finished signal, then register the model.
    payload: dict = {}
    loop = QEventLoop()

    def on_finished(data):
        payload.update(data)
        loop.quit()

    def on_error(message):
        print("training error:", message)
        loop.quit()

    worker = ctrl.start(
        TrainConfig(device="cpu", subsampling_iterations=10), subset, out_dir,
    )
    worker.finished_ok.connect(on_finished)
    worker.error.connect(on_error)

    print("\ntraining...")
    QTimer.singleShot(3_600_000, loop.quit)
    loop.exec()
    app.processEvents()

    if "model" not in payload:
        print("\nFAIL: training did not finish")
        return 1

    model = payload["model"]
    metrics = ctrl.evaluate_holdout(model)
    info = ctrl.register_result(
        model,
        payload["output_dir"],
        metrics=metrics,
        history=payload.get("history") or [],
        duration=float(payload.get("duration") or 0.0),
    )

    print("\nregistry entries:")
    for m in registry.models:
        print("  run_id :", m.run_id)
        print("  name   :", m.name)
        print("  display:", m.display_name)
        print("  stamp  :", m.timestamp_label())

    if info is None:
        print("\nFAIL: nothing was registered")
        return 1

    problems = []

    if not is_timestamped(info.run_id):
        problems.append("the run id carries no timestamp")
    if not extract_timestamp(info.run_id):
        problems.append("the timestamp could not be read back")
    if info.run_id != info.run_id.strip():
        problems.append("the run id has stray whitespace")
    if not info.name.strip():
        problems.append("the display name is empty")
    if not info.name.startswith(Path(DATASET).name):
        problems.append("the display name does not start with the dataset name")

    # The folder on disk must be named after the run id.
    run_dir = registry.model_dir(info.run_id)
    if not run_dir.is_dir():
        problems.append(f"the model folder {run_dir} does not exist")
    elif run_dir.name != info.run_id:
        problems.append("the folder name does not match the run id")

    # The report must exist and name the same run.
    report = run_dir / "report.json"
    if not report.exists():
        problems.append("no report.json was written")
    else:
        import json

        data = json.loads(report.read_text(encoding="utf-8"))
        if data.get("run_id") != info.run_id:
            problems.append("the report names a different run")

    print("\nfolders on disk:")
    for p in sorted((SCRATCH / "models").iterdir()):
        if p.is_dir():
            print("  ", p.name)

    if problems:
        print("\nFAIL:")
        for p in problems:
            print("  -", p)
        return 1

    print("\nOK: the model is named with its date and time.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""End-to-end check of the training report, using the real trained model.

Runs the hold-out evaluation against the user's actual dataset and writes
a real report, so the whole chain (load -> evaluate -> report -> read
back) is exercised on real data rather than a mock.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.core.dataset import discover_dataset  # noqa: E402
from src.core.train_report import build_report, load_report, write_report  # noqa: E402
from src.engine.evaluation import evaluate_holdout  # noqa: E402
from src.engine.predictor import Detector  # noqa: E402


def main() -> int:
    dataset_dir = Path("C:/Users/Admin/Desktop/连接法兰模型")
    model_dir = ROOT / "data" / "连接法兰模型" / "models" / "latest"

    layout = discover_dataset(dataset_dir)
    print("layout:", layout.summary())
    print("  train:", len(layout.train_images))
    print("  val:  ", len(layout.val_images))
    print("  anom: ", len(layout.anomaly_images))
    for w in layout.warnings:
        print("  warn:", w)

    if not (model_dir / "model.json").exists():
        print("No trained model at", model_dir)
        return 1

    from industrial.model import SuperADD

    model = SuperADD.from_disk(str(model_dir / "model"))
    print("threshold:", model.threshold)

    holdout = list(layout.val_images) + list(layout.anomaly_images)
    if not holdout:
        print("No hold-out images to evaluate.")
        return 1

    detector = Detector(model)
    results = []
    for path in holdout:
        tensor = _load(path)
        if tensor is None:
            continue
        results.append(detector.detect(tensor, str(path)))

    normal_paths = (
        set() if layout.holdout_is_defective
        else {str(p) for p in layout.val_images}
    )
    metrics = evaluate_holdout(results, normal_paths, float(model.threshold))
    print("holdout_is_defective:", layout.holdout_is_defective)
    print("metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")

    report = build_report(
        run_id="smoke",
        name=layout.root.name,
        dataset_dir=str(layout.root),
        threshold=float(model.threshold),
        params={"backbone": "dinov3_vith16plus"},
        metrics={k: v for k, v in metrics.items()
                 if k not in ("normal_scores", "abnormal_scores")},
        train_image_count=len(layout.train_images),
        val_image_count=len(layout.val_images),
        anomaly_image_count=len(layout.anomaly_images),
        dataset_summary=layout.summary(),
        normal_scores=metrics["normal_scores"],
        abnormal_scores=metrics["abnormal_scores"],
    )

    out_dir = ROOT / ".downloads" / "report_smoke"
    write_report(report, out_dir)
    print("wrote:", out_dir / "report.json")

    loaded = load_report(out_dir)
    assert loaded is not None
    assert loaded.run_id == "smoke"
    print("read back OK; auroc =", loaded.metrics.get("auroc"))
    print("normal scores:", loaded.normal_scores)
    print("abnormal scores:", loaded.abnormal_scores)
    return 0


def _load(path: Path):
    import torch
    from PIL import Image
    from torchvision import transforms

    try:
        with Image.open(path) as img:
            return transforms.ToTensor()(img.convert("RGB"))
    except Exception as exc:  # noqa: BLE001
        print("  skip", path.name, exc)
        return None


if __name__ == "__main__":
    raise SystemExit(main())

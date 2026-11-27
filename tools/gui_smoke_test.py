"""End-to-end smoke test of the SuperADD GUI engine layer.

Trains a small model on the user's carbon-fibre dataset, runs detection over
the held-out samples, evaluates the result, and writes an annotated image.
This exercises exactly the code paths the GUI drives.

Run: ``python .downloads/gui_smoke_test.py``
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image

from src.core.dataset import discover_dataset, validate_images
from src.engine.evaluation import evaluate_scores
from src.engine.predictor import DetectionOptions, Detector
from src.engine.trainer import TrainConfig, Trainer

DATASET = Path("data/mvtec_ad_2/user_carbon")
OUTPUT = Path(".downloads/gui_smoke")
#: Use only a subset of images so the smoke test finishes quickly.
TRAIN_LIMIT = 24
VAL_LIMIT = 6


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("1. Discovering dataset")
    print("=" * 60)
    layout = discover_dataset(DATASET)
    print(f"   mode      : {layout.mode}")
    print(f"   train     : {len(layout.train_images)}")
    print(f"   holdout   : {len(layout.val_images)}")
    for w in layout.warnings:
        print(f"   warning   : {w}")

    train_imgs, _train_warnings = validate_images(layout.train_images[:TRAIN_LIMIT])
    val_imgs, _val_warnings = validate_images(layout.val_images[:VAL_LIMIT])
    print(f"   using     : {len(train_imgs)} train / {len(val_imgs)} holdout")

    print()
    print("=" * 60)
    print("2. Training model")
    print("=" * 60)
    config = TrainConfig()
    problems = config.validate()
    if problems:
        print(f"   CONFIG INVALID: {problems}")
        return
    print(f"   backbone  : {config.backbone}")
    print(f"   layers    : {config.layers}")
    print(f"   patch     : {config.patch_size} (overlap {config.patch_overlap})")
    print(f"   device    : {config.device}")

    from src.core.dataset import ImageDataset

    dataset = ImageDataset(train_imgs)
    tensors = dataset.load_all(
        progress=lambda i, t: print(f"\r   loading {i}/{t}", end="", flush=True)
    )
    print(f"\r   loaded {len(tensors)} tensors" + " " * 20)

    trainer = Trainer(config)
    last_phase = [""]

    def on_progress(phase, current, total, message):
        if phase != last_phase[0]:
            print(f"   -- phase: {phase}")
            last_phase[0] = phase
        print(f"\r   {message}", end="", flush=True)

    model = trainer.train(tensors, on_progress=on_progress, should_cancel=None)
    print(f"\r   DONE threshold = {model.threshold:.4f}" + " " * 20)

    print()
    print("=" * 60)
    print("3. Saving model")
    print("=" * 60)
    out_dir = trainer.save(model, OUTPUT)
    print(f"   saved to  : {out_dir}")
    print(f"   files     : {[p.name for p in sorted(out_dir.iterdir())]}")

    print()
    print("=" * 60)
    print("4. Running detection on holdout samples")
    print("=" * 60)
    detector = Detector(model, DetectionOptions())

    val_dataset = ImageDataset(val_imgs)
    val_tensors = val_dataset.load_all()

    results = []
    for path, tensor in zip(val_imgs, val_tensors, strict=False):
        result = detector.detect(tensor, str(path))
        results.append(result)
        flag = "ANOMALY" if result.is_anomalous else "normal"
        print(
            f"   {path.name:12s} score={result.max_score:.4f} "
            f"regions={len(result.regions):2d}  {flag}"
        )

    print()
    print("=" * 60)
    print("5. Evaluating")
    print("=" * 60)
    # The holdout folder holds the defective samples, so all scores are
    # "abnormal" — compare against the training images for a real FPR.
    train_scores = []
    for path, tensor in zip(train_imgs[:12], dataset.load_all()[:12], strict=False):
        train_scores.append(detector.detect(tensor, str(path)).max_score)

    report = evaluate_scores(train_scores, [r.max_score for r in results], model.threshold)
    print(f"   AUROC      : {report.auroc:.4f}")
    print(f"   TPR        : {report.tpr:.1f}%")
    print(f"   FPR        : {report.fpr:.1f}%")
    print(f"   threshold  : {report.threshold:.4f}")

    print()
    print("=" * 60)
    print("6. Interactive re-thresholding (cached raw maps)")
    print("=" * 60)
    first = results[0]
    for threshold in (model.threshold * 0.8, model.threshold, model.threshold * 1.5):
        rt = detector.rethreshold(first.image_path, threshold)
        if rt is not None:
            print(
                f"   threshold={threshold:.4f} -> score={rt.max_score:.4f} "
                f"regions={len(rt.regions)}"
            )

    print()
    print("=" * 60)
    print("7. Rendering annotated output")
    print("=" * 60)
    for result in results:
        path = Path(result.image_path)
        with Image.open(path) as img:
            rgb = np.array(img.convert("RGB"))
        anomaly_map = detector.raw_maps[result.image_path]

        overlay = Detector.build_overlay(
            rgb,
            anomaly_map,
            result.regions,
            result.threshold,
            show_heatmap=True,
            show_regions=True,
            show_boxes=True,
        )
        out_path = OUTPUT / f"marked_{path.stem}.png"
        Image.fromarray(overlay).save(out_path)
        print(f"   wrote {out_path}")

    # Contact sheet so the result can be eyeballed at a glance.
    if results:
        thumbs = []
        for result in results:
            path = Path(result.image_path)
            with Image.open(path) as img:
                thumbs.append(np.array(img.convert("RGB").resize((640, 360))))
        sheet = np.concatenate(thumbs[:3], axis=0)
        Image.fromarray(sheet).save(OUTPUT / "contact_sheet.png")
        print(f"   wrote {OUTPUT / 'contact_sheet.png'}")

    trainer.release()
    print()
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()

"""Dataset discovery and loading — Qt-free.

SuperADD's CLI (``industrial.train``) assumes the strict MVTec-AD-2 layout
(``<root>/<category>/<split>/good/*.png``) and a closed ``Category`` enum.
Real inspection lines do not look like that: the data typically arrives as a
folder of normal images plus a folder of defective ones, with arbitrary
names, extensions and nesting.

This module bridges that gap. It provides:

* :class:`DatasetLayout` — describes how a user folder was interpreted.
* :func:`discover_dataset` — scans a folder and classifies it as
  ``"split"`` (train/val style) or ``"flat"`` (normal/abnormal folders).
* :class:`ImageDataset` — loads images into tensors for the engine, with a
  minimum-size guard because SuperADD's patch execution asserts on inputs
  smaller than the patch size.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from src.utils.fs import iter_images

logger = logging.getLogger(__name__)

#: Minimum short-side length SuperADD can process.
#:
#: SuperADD slices the input into ``patch_size`` squares after resizing by
#: ``patch_size / 1024``. Anything shorter than the patch size trips an
#: ``AssertionError`` deep inside the model, far from the user's intent, so
#: we check sizes up front and report them instead.
#:
#: This lives in the domain layer because it is a *dataset* constraint, not
#: an image-loading detail: it describes what the model can accept.
MIN_SIDE = 640

#: Folder names that mean "these are the defective samples", in any script.
#:
#: The user's data uses Chinese folder names (``正常`` / ``异常``), so the
#: matcher checks both English and Chinese keywords.
ANOMALY_KEYWORDS = (
    "anomaly", "anomalous", "abnormal", "bad", "defect", "defective",
    "fault", "ng", "异常", "缺陷", "不良", "不合格", "有问题",
)

#: Folder names that mean "these are the good/normal samples".
NORMAL_KEYWORDS = (
    "normal", "good", "ok", "pass", "qualified", "fine",
    "正常", "良品", "合格", "好",
)

#: Folder names that mean "these are the *evaluation* samples", i.e. held-out
#: images that must never enter the memory bank.
#:
#: This matters a lot: the MVTec-style layout puts the defective images in
#: ``<category>/test_private/`` with no "bad" subfolder. Treating that folder
#: as normal training data would teach the model that defects are normal.
EVAL_SPLIT_KEYWORDS = (
    "test", "val", "valid", "eval",
    "验证", "测试",
)


def _matches_keywords(name: str, keywords: tuple[str, ...]) -> bool:
    """Check whether a folder name contains any of the keywords.

    Uses substring matching so ``abnormal_091834`` matches ``"abnormal"`` and
    ``正常_091534`` matches ``"正常"``.
    """
    lowered = name.lower()
    return any(keyword in lowered for keyword in keywords)


def _is_eval_split(name: str) -> bool:
    """Whether a folder name denotes a held-out evaluation split."""
    lowered = name.lower()
    return any(lowered == kw or kw in lowered for kw in EVAL_SPLIT_KEYWORDS)


#: Folder names whose contents are the *defective* samples.
#:
#: A "test" split is the evaluation set; in the MVTec-style layout the
#: defects live there while ``train/good/`` holds the good ones. A "val"
#: split, by contrast, is normally more good samples. Scoring a defect
#: split as if it were normal would report a 100% false-positive rate
#: for a model that works perfectly.
DEFECT_SPLIT_KEYWORDS = ("test", "test_private", "测试")


def _is_defect_split(name: str) -> bool:
    """Whether a held-out split holds the known-defective samples."""
    lowered = name.lower()
    return any(lowered == kw or kw in lowered for kw in DEFECT_SPLIT_KEYWORDS)


@dataclass
class DatasetLayout:
    """How a user folder was interpreted.

    Attributes:
        root: The folder that was scanned.
        mode: ``"split"`` when separate train/val folders were found,
            ``"flat"`` when a single "normal" + "abnormal" pair was found.
        train_images: Paths used to build the memory bank.
        val_images: Paths used to calibrate the detection threshold. Empty for
            flat datasets, in which case the engine falls back to a
            hold-out split of the training images.
        anomaly_images: Paths of known-defective samples (optional; used for
            scoring reports, never for training).
        holdout_is_defective: Whether the hold-out images are *defective*
            samples rather than normal ones. The MVTec-style layout puts
            the defects in ``test_private/`` while ``train/good/`` holds
            the good ones — scoring the hold-out as normal would report a
            100% false-positive rate for a model that is working
            perfectly.
        description: Human-readable summary shown in the UI.
        warnings: Non-fatal issues worth surfacing to the user.
    """

    root: Path
    mode: str
    train_images: list[Path] = field(default_factory=list)
    val_images: list[Path] = field(default_factory=list)
    anomaly_images: list[Path] = field(default_factory=list)
    holdout_is_defective: bool = False
    description: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def total_images(self) -> int:
        return len(self.train_images) + len(self.val_images) + len(self.anomaly_images)

    def summary(self) -> str:
        return (
            f"{self.mode} | 训练 {len(self.train_images)} 张 | "
            f"验证 {len(self.val_images)} 张 | 异常 {len(self.anomaly_images)} 张"
        )


def _iter_images(folder: Path) -> list[Path]:
    """Collect image files in a folder (non-recursive, sorted)."""
    return list(iter_images(folder, recursive=False))


def _iter_images_recursive(folder: Path) -> list[Path]:
    """Collect image files in a folder tree (recursive, sorted)."""
    return list(iter_images(folder, recursive=True))


def _classify_children(root: Path) -> tuple[list[Path], list[Path], list[Path]]:
    """Split a folder's immediate subfolders into normal / anomaly / other.

    Returns ``(normal_dirs, anomaly_dirs, other_dirs)``.
    """
    normal: list[Path] = []
    anomaly: list[Path] = []
    other: list[Path] = []

    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        if _matches_keywords(child.name, ANOMALY_KEYWORDS):
            anomaly.append(child)
        elif _matches_keywords(child.name, NORMAL_KEYWORDS):
            normal.append(child)
        else:
            other.append(child)

    return normal, anomaly, other


def discover_dataset(root: Path | str) -> DatasetLayout:
    """Inspect a folder and work out how to use it.

    Layouts are recognised in priority order:

    1. **Split** — a ``train`` folder and a ``val``/``validation`` folder, each
       holding images (or a ``good`` subfolder of images).
    2. **Normal/anomaly** — a folder holding a "normal" and an "abnormal"
       subfolder. The normal images become the training set; the abnormal
       images are recorded for scoring only.
    3. **MVTec-style category** — a folder with ``train/`` (normal images) and
       ``test_private/`` (held-out images, usually the defective ones). The
       test split is *never* used for training, because doing so would teach
       the model that defects are normal.
    4. **Flat** — a folder of images with no subfolders. Everything is
       treated as normal training data.

    Args:
        root: Folder to inspect.

    Returns:
        A :class:`DatasetLayout`. Never raises for a missing folder — the
        problem is reported through ``layout.warnings`` instead so the UI can
        show a friendly message.
    """
    root = Path(root)
    layout = DatasetLayout(root=root, mode="flat")

    if not root.exists():
        layout.warnings.append(f"目录不存在: {root}")
        layout.description = "目录不存在"
        return layout
    if not root.is_dir():
        layout.warnings.append(f"不是目录: {root}")
        layout.description = "不是目录"
        return layout

    # ── Strategy 1: train / val split ────────────────────────────────────
    train_dir = _find_named_child(root, ("train", "training", "正常", "normal", "good"))
    val_dir = _find_named_child(
        root, ("val", "valid", "validation", "验证", "eval")
    )

    if train_dir is not None and val_dir is not None:
        train_images = _collect_images(train_dir)
        val_images = _collect_images(val_dir)
        if train_images and val_images:
            layout.mode = "split"
            layout.train_images = train_images
            layout.val_images = val_images
            # A split named "test" holds the *evaluation* samples. In the
            # MVTec-style layout those are the defective ones; in a plain
            # train/val split they are normal. The folder name is the only
            # signal available, so it decides.
            layout.holdout_is_defective = _is_defect_split(val_dir.name)
            layout.description = (
                f"训练集: {train_dir.name} ({len(train_images)} 张) | "
                f"验证集: {val_dir.name} ({len(val_images)} 张)"
            )
            if layout.holdout_is_defective:
                layout.warnings.append(
                    f"'{val_dir.name}' 被视为已知缺陷样本（用于计算检出率）"
                )
            return layout

    # ── Strategy 2: train + held-out test split (MVTec-style category) ───
    # Checked before the normal/anomaly scan so that `test_private` is never
    # mistaken for a normal-image folder.
    if train_dir is not None:
        train_images = _collect_images(train_dir)
        test_dir = _find_eval_split(root)
        if train_images and test_dir is not None:
            test_images = _collect_images(test_dir)
            if test_images:
                layout.mode = "split"
                layout.train_images = train_images
                layout.val_images = test_images
                # The MVTec-style layout holds the *defective* samples in
                # the test split and the good ones in `train/good/`. The
                # split is named "test" (not "val"), which is the signal.
                layout.holdout_is_defective = _is_defect_split(test_dir.name)
                layout.description = (
                    f"训练集: {train_dir.name} ({len(train_images)} 张) | "
                    f"留出集: {test_dir.name} ({len(test_images)} 张)"
                )
                layout.warnings.append(
                    f"'{test_dir.name}' 被当作留出验证集，不参与训练"
                )
                if layout.holdout_is_defective:
                    layout.warnings.append(
                        f"'{test_dir.name}' 被视为已知缺陷样本（用于计算检出率）"
                    )
                return layout

    # ── Strategy 3: normal / anomaly folders ─────────────────────────────
    normal_dirs, anomaly_dirs, other_dirs = _classify_children(root)

    if normal_dirs or anomaly_dirs:
        train_images: list[Path] = []
        for d in normal_dirs:
            train_images.extend(_collect_images(d))

        anomaly_images: list[Path] = []
        for d in anomaly_dirs:
            anomaly_images.extend(_collect_images(d))

        # A folder that is neither normal- nor anomaly-named but contains
        # images is treated as normal training data, with a warning — this
        # covers folders named after the part number ("091534").
        for d in other_dirs:
            imgs = _collect_images(d)
            if imgs:
                train_images.extend(imgs)
                layout.warnings.append(
                    f"文件夹 '{d.name}' 未标注为正常/异常，已按正常样本处理"
                )

        if train_images:
            layout.mode = "flat"
            layout.train_images = sorted(train_images)
            layout.anomaly_images = sorted(anomaly_images)
            layout.description = (
                f"正常样本 {len(layout.train_images)} 张"
                + (f" | 异常样本 {len(anomaly_images)} 张" if anomaly_images else "")
            )
            if not anomaly_images:
                layout.warnings.append("未找到异常样本目录，训练后无法给出检出率评估")
            return layout

    # ── Strategy 4: flat folder of images ─────────────────────────────────
    images = _collect_images(root)
    if images:
        layout.mode = "flat"
        layout.train_images = images
        layout.description = f"单目录模式，{len(images)} 张图片全部按正常样本处理"
        layout.warnings.append("未发现子目录，所有图片按正常样本处理")
        return layout

    layout.warnings.append("目录中没有找到任何图片")
    layout.description = "未找到图片"
    return layout


def _find_named_child(root: Path, names: tuple[str, ...]) -> Path | None:
    """Find the first immediate subfolder whose name matches one of ``names``."""
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        lowered = child.name.lower()
        for name in names:
            if lowered == name.lower():
                return child
    return None


def _find_eval_split(root: Path) -> Path | None:
    """Find a held-out evaluation subfolder (``test_private``, ``val``, ...)."""
    candidates = [
        child for child in sorted(root.iterdir())
        if child.is_dir() and _is_eval_split(child.name)
    ]
    if not candidates:
        return None
    # Prefer the split that actually holds images.
    for child in candidates:
        if _collect_images(child):
            return child
    return candidates[0]


def _collect_images(folder: Path) -> list[Path]:
    """Collect images from a folder, looking one level deep for a ``good`` subfolder.

    Handles both ``<split>/*.png`` and ``<split>/good/*.png`` layouts.
    """
    if not folder.is_dir():
        return []

    direct = _iter_images(folder)
    if direct:
        return direct

    good = _find_named_child(folder, ("good", "normal", "正常", "ok"))
    if good is not None:
        return _iter_images(good)

    # Fall back to a recursive sweep so nested session folders still work.
    return _iter_images_recursive(folder)


def validate_images(
    images: list[Path], min_side: int = MIN_SIDE,
) -> tuple[list[Path], list[str]]:
    """Drop images too small for SuperADD's patch execution.

    SuperADD slices the input into 640×640 patches after resizing by
    ``patch_size / 1024``. An input smaller than the patch size triggers an
    ``AssertionError`` deep inside the model, far from the user's intent, so
    we check sizes up front and report them.

    Args:
        images: Candidate image paths.
        min_side: Minimum required width and height in source pixels.

    Returns:
        ``(valid_paths, warnings)``.
    """
    valid: list[Path] = []
    warnings: list[str] = []

    for path in images:
        try:
            with Image.open(path) as img:
                width, height = img.size
        except Exception as exc:  # noqa: BLE001 - any decode failure is a skip
            warnings.append(f"{path.name}: 无法读取 ({exc})")
            continue

        if width < min_side or height < min_side:
            warnings.append(
                f"{path.name}: 尺寸 {width}×{height} 过小（需 ≥ {min_side}×{min_side}），已跳过"
            )
            continue

        valid.append(path)

    return valid, warnings


class ImageDataset:
    """Loads images into CHW float tensors for the SuperADD engine.

    The model expects ``torch.Tensor`` of shape ``(3, H, W)`` with values in
    ``[0, 1]`` — the same convention ``torchvision.transforms.ToTensor``
    produces.
    """

    def __init__(self, images: list[Path], workers: int | None = None):
        self.images = list(images)
        self._transform = transforms.ToTensor()
        #: Number of decoding threads. ``None`` picks a sensible default
        #: based on the image count (see :meth:`load_all`).
        self.workers = workers

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> torch.Tensor:
        path = self.images[index]
        with Image.open(path) as img:
            tensor = self._transform(img.convert("RGB"))
        return tensor

    def _load_one(self, path: Path) -> torch.Tensor:
        """Decode a single image into a tensor."""
        with Image.open(path) as img:
            return self._transform(img.convert("RGB"))

    def _worker_count(self, total: int) -> int:
        """How many threads to use for decoding ``total`` images.

        Image decoding releases the GIL, so threads give real parallelism
        here. We cap the count at the number of images so tiny datasets do
        not spawn idle threads, and at 8 because the win flattens beyond that
        (measured ~4x on 16 1024x1024 images).
        """
        if self.workers is not None:
            return max(1, min(self.workers, max(1, total)))
        return max(1, min(8, total))

    def load_all(self, progress=None) -> list[torch.Tensor]:
        """Materialize every image as a tensor.

        Decoding runs on a small thread pool: PNG/JPEG decoding releases the
        GIL, so this is ~4x faster than a sequential loop on a typical
        dataset and keeps the GUI responsive during the load phase.

        Args:
            progress: Optional ``callable(index, total)`` invoked before each
                image so the caller can report progress.

        Returns:
            The decoded tensors, in the same order as ``self.images``. Images
            that fail to decode are skipped (with a warning) rather than
            aborting the whole load.
        """
        total = len(self.images)
        if total == 0:
            if progress is not None:
                progress(0, 0)
            return []

        workers = self._worker_count(total)
        tensors: list[torch.Tensor] = []

        if workers == 1:
            for i, path in enumerate(self.images):
                if progress is not None:
                    progress(i, total)
                try:
                    tensors.append(self._load_one(path))
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Failed to load %s: %s", path, exc)
        else:
            # `map` preserves input order, so the result stays aligned with
            # `self.images` even though the decoding is concurrent.
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(self._load_one, path) for path in self.images]
                for i, future in enumerate(futures):
                    if progress is not None:
                        progress(i, total)
                    try:
                        tensors.append(future.result())
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "Failed to load %s: %s", self.images[i], exc
                        )

        if progress is not None:
            progress(total, total)
        return tensors

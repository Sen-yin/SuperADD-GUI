"""Training engine for SuperADD — Qt-free.

Wraps :class:`industrial.model.SuperADD` with the things the GUI needs that
the raw model does not provide:

* **Progress reporting** — the model's own ``tqdm`` output goes to stdout and
  cannot be hooked, so this module re-implements the training loop with
  explicit progress callbacks.
* **Cancellation** — the user must be able to stop a long run. The raw
  ``train()`` has no cancel path at all.
* **Threshold handling** — the model's ``train()`` requires at least
  ``threshold_fraction`` images (it splits the input into a prototype set and
  a threshold-calibration set, and an empty calibration set makes
  ``np.percentile([])`` raise). This module guarantees the split is valid.

The trade-off: re-implementing the loop means duplicating ~15 lines of the
model's internals. The alternative — calling ``model.train()`` — forfeits
both progress and cancellation, which are non-negotiable for a GUI.
"""

from __future__ import annotations

import gc
import logging
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from industrial.model import SuperADD
from industrial.nearest_neighbor import subsampling_distance_based_fast

from src.core.backbones import DEFAULT_BACKBONE, default_layers, get_backbone

logger = logging.getLogger(__name__)

#: Progress callback: ``(phase, current, total, message)``.
#:
#: ``phase`` is one of ``"load"``, ``"prototype"``, ``"subsample"``,
#: ``"threshold"``.
ProgressCallback = Callable[[str, int, int, str], None]

#: Metrics callback: ``(stage, index, total, value, label, extra)``.
#:
#: ``value`` is the stage's headline number when it has one (the running
#: peak score during threshold calibration, for instance) and ``None``
#: otherwise. This is what the training curves are drawn from.
#:
#: ``extra`` carries the stage-specific numbers the charts need — the
#: feature layer a memory-bank entry belongs to, the running threshold
#: estimate, the peak GPU allocation, and so on.
MetricsCallback = Callable[
    [str, int, int, "float | None", str, "dict[str, Any]"], None
]

#: Cancellation probe — returns ``True`` when the user asked to abort.
CancelCallback = Callable[[], bool]

#: How often the GPU memory is sampled, in training steps.
#:
#: A sample per step would produce thousands of points for a big run —
#: more than the chart can show and more than the report should carry.
MEMORY_SAMPLE_EVERY = 20


class TrainingCancelled(Exception):
    """Raised internally to break out of the training loop on user request."""


@dataclass
class TrainConfig:
    """User-facing training parameters.

    Defaults mirror the CLI's ``config.json`` so a GUI-trained model is
    numerically identical to a CLI-trained one.
    """

    backbone: str = DEFAULT_BACKBONE
    layers: list[int] = field(default_factory=lambda: default_layers(32))

    # Patch extraction.
    patch_size: int = 640
    patch_overlap: int = 128

    # Memory bank sizing.
    max_database_size: int = 100000
    subsampling_iterations: int = 100

    # Threshold auto-detection.
    threshold_fraction: int = 8
    threshold_percentile: float = 95.0
    threshold_factor: float = 1.421

    # Output resolution.
    evaluation_downscale: int = 4

    # Post-processing.
    closing_radius: int = 26
    closing_angles: int = 16
    closing_lower_threshold: float = 0.8
    binary_erosion: int = 1

    # Augmentation applied while building the memory bank.
    brightness_augmentation_min: float = 0.8
    brightness_augmentation_max: float = 1.2

    device: str = "cuda"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_constructor_kwargs(self) -> dict[str, Any]:
        """Build the keyword arguments for :class:`SuperADD.__init__`.

        ``resize_factor`` is derived, exactly as ``industrial.train`` does it:
        the CLI always uses ``patch_size / 1024``.
        """
        return {
            "backbone": self.backbone,
            "layers": list(self.layers),
            "threshold_fraction": self.threshold_fraction,
            "resize_factor": self.patch_size / 1024,
            "patch_size": self.patch_size,
            "patch_overlap": self.patch_overlap,
            "max_database_size": self.max_database_size,
            "subsampling_iterations": self.subsampling_iterations,
            "threshold_percentile": self.threshold_percentile,
            "threshold_factor": self.threshold_factor,
            "evaluation_downscale": self.evaluation_downscale,
            "closing_radius": self.closing_radius,
            "closing_angles": self.closing_angles,
            "closing_lower_threshold": self.closing_lower_threshold,
            "binary_erosion": self.binary_erosion,
            "brightness_augmentation": (
                self.brightness_augmentation_min,
                self.brightness_augmentation_max,
            ),
            "device": self.device,
        }

    def validate(self) -> list[str]:
        """Return a list of validation problems (empty means valid)."""
        problems: list[str] = []
        if self.patch_size <= 0:
            problems.append("patch_size 必须为正数")
        if self.patch_overlap <= 0:
            problems.append("patch_overlap 必须为正数")
        if self.patch_size <= 2 * self.patch_overlap:
            problems.append("patch_size 必须大于 2×patch_overlap")
        if self.patch_size % 16 != 0:
            problems.append("patch_size 必须是 16 的倍数（DINOv3 patch 尺寸）")
        if self.patch_overlap % 16 != 0:
            problems.append("patch_overlap 必须是 16 的倍数（DINOv3 patch 尺寸）")
        if self.threshold_fraction < 1:
            problems.append("threshold_fraction 必须 ≥ 1")
        if self.max_database_size < 100:
            problems.append("max_database_size 过小（建议 ≥ 100）")
        if not 0 < self.threshold_percentile <= 100:
            problems.append("threshold_percentile 必须在 (0, 100] 区间")
        if self.threshold_factor <= 0:
            problems.append("threshold_factor 必须为正数")
        if self.evaluation_downscale < 1:
            problems.append("evaluation_downscale 必须 ≥ 1")
        if not self.layers:
            problems.append("至少需要选择一个特征层")
        elif not any(0 <= layer for layer in self.layers):
            problems.append("特征层编号不能为负数")
        else:
            # A layer index past the end of the backbone crashes the model
            # halfway through the run, so it is caught here instead.
            spec = get_backbone(self.backbone)
            if spec is None:
                problems.append(f"未知的骨干网络：{self.backbone}")
            else:
                too_high = [x for x in self.layers if x >= spec.blocks]
                if too_high:
                    problems.append(
                        f"特征层 {', '.join(str(x) for x in too_high)} 超出 "
                        f"{spec.label} 的层数范围（0-{spec.blocks - 1}）"
                    )
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            problems.append("未检测到可用的 CUDA 设备，请改用 CPU")
        return problems


class Trainer:
    """Trains a SuperADD memory-bank model with progress and cancellation.

    Usage::

        trainer = Trainer(config)
        model = trainer.train(images, on_progress=..., should_cancel=...)
        trainer.save(model, output_dir)
    """

    def __init__(self, config: TrainConfig):
        self.config = config
        self.model: SuperADD | None = None
        self._cancelled = False
        #: How many GPU-memory samples have been taken in this run.
        self._memory_samples = 0

    # ── Cancellation ─────────────────────────────────────────────────────
    def request_cancel(self) -> None:
        """Ask the trainer to stop at the next checkpoint."""
        self._cancelled = True

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def _check_cancel(self, should_cancel: CancelCallback | None) -> None:
        if self._cancelled or (should_cancel is not None and should_cancel()):
            raise TrainingCancelled()

    # ── Backbone weights ─────────────────────────────────────────────────
    def _ensure_backbone_weights(
        self,
        backbone: str,
        report: Callable[[str, int, int, str], None],
        should_cancel: CancelCallback | None,
    ) -> None:
        """Make sure the backbone's pretrained weights are on disk.

        The upstream project expects the checkpoint to have been placed in
        ``weights/`` by hand and raises ``FileNotFoundError`` when it is
        not there. Downloading it here keeps that failure out of the
        user's way: the file is fetched from whichever mirror is
        reachable, with the progress reported through the training log.

        A missing weight file that cannot be downloaded is not fatal on
        its own — the loader raises a clear error anyway, and that error
        reaches the user through the normal error path.

        Args:
            backbone: The backbone key.
            report: The progress callback.
            should_cancel: Cancellation probe.
        """
        from src.core.backbones import get_backbone
        from src.core.weight_download import (
            WeightDownloadError,
            ensure_weights,
            find_weights,
        )

        spec = get_backbone(backbone)
        if spec is None:
            return

        if find_weights(spec) is not None:
            # Already there — nothing to do, and nothing to report.
            return

        report("download", 0, 1, f"正在下载 {spec.label} 权重…")

        def on_download(done: int, total: int | None, message: str) -> None:
            self._check_cancel(should_cancel)
            if total:
                percent = int(done * 100 / total)
                report(
                    "download", percent, 100,
                    f"{message}（{done / 1e6:.0f}/{total / 1e6:.0f} MB，{percent}%）",
                )
            else:
                report("download", 0, 100, message)

        try:
            path = ensure_weights(backbone, on_progress=on_download)
        except WeightDownloadError as exc:
            logger.warning("Could not fetch %s weights: %s", backbone, exc)
            report("download", 0, 1, f"权重下载失败：{exc}")
            # Fall through: the loader raises a clear, actionable error.
            return

        report("download", 100, 100, f"{spec.label} 权重已就绪：{path.name}")

    # ── Training ─────────────────────────────────────────────────────────
    def train(
        self,
        images: list[torch.Tensor],
        on_progress: ProgressCallback | None = None,
        should_cancel: CancelCallback | None = None,
        on_metrics: MetricsCallback | None = None,
    ) -> SuperADD:
        """Build the memory bank and auto-detect the detection threshold.

        This reimplements :meth:`SuperADD.train` with two additions: progress
        callbacks and cancellation checkpoints. The computation itself is
        identical.

        Args:
            images: Training images as CHW float tensors in ``[0, 1]``.
            on_progress: Progress callback.
            should_cancel: Cancellation probe.
            on_metrics: Metrics callback, used to build the training curves
                and the per-stage history of the report.

        Returns:
            The trained :class:`SuperADD` model.

        Raises:
            ValueError: If ``images`` is empty or too few to calibrate a
                threshold.
            TrainingCancelled: If the user cancelled.
        """
        cfg = self.config
        if not images:
            raise ValueError("没有可用于训练的图像")

        # The model's own split needs at least `threshold_fraction` images so
        # that the threshold-calibration subset is non-empty. With fewer
        # images we reduce the fraction rather than crash on np.percentile([]).
        threshold_fraction = min(cfg.threshold_fraction, len(images))
        if threshold_fraction < 1:
            raise ValueError("没有可用于训练的图像")
        if threshold_fraction != cfg.threshold_fraction:
            logger.warning(
                "Only %d images supplied; reducing threshold_fraction from %d to %d",
                len(images), cfg.threshold_fraction, threshold_fraction,
            )

        def report(phase: str, current: int, total: int, message: str) -> None:
            if on_progress is not None:
                on_progress(phase, current, total, message)

        def report_metric(
            stage: str,
            index: int,
            total: int,
            value: float | None,
            label: str,
            extra: dict[str, Any] | None = None,
        ) -> None:
            if on_metrics is not None:
                on_metrics(stage, index, total, value, label, extra or {})

        # Split exactly as SuperADD.train does: every `threshold_fraction`-th
        # image calibrates the threshold, the rest build the memory bank.
        prototype_images = [
            t for i, t in enumerate(images) if i % threshold_fraction != 0
        ]
        threshold_images = [
            t for i, t in enumerate(images) if i % threshold_fraction == 0
        ]

        if not prototype_images:
            # threshold_fraction == len(images) would leave nothing; force at
            # least one prototype image.
            prototype_images = threshold_images[:1]
            threshold_images = threshold_images[1:] or threshold_images[:1]

        report("init", 0, 1, "正在加载 DINOv3 骨干网络…")
        self._check_cancel(should_cancel)

        # The backbone's pretrained weights have to be on disk before the
        # model is built. Fetching them here — rather than failing with a
        # bare FileNotFoundError — is what makes the GUI usable: the user
        # picks a backbone and the weights turn up on their own.
        self._ensure_backbone_weights(
            cfg.backbone, report, should_cancel,
        )

        # The threshold fraction is adjusted above when the dataset is too
        # small, so it must not also come from the constructor kwargs.
        constructor_kwargs = cfg.to_constructor_kwargs()
        constructor_kwargs["threshold_fraction"] = threshold_fraction

        model = SuperADD(**constructor_kwargs)
        self.model = model

        # ── Phase 1: extract prototype embeddings ─────────────────────────
        prototype_embeddings: dict[int, list[torch.Tensor]] = defaultdict(list)
        total_prototypes = len(prototype_images)
        report_metric("prototype", 0, total_prototypes, None, "开始提取特征")
        for i, x in enumerate(prototype_images):
            self._check_cancel(should_cancel)
            report(
                "prototype", i, total_prototypes,
                f"提取特征 {i + 1}/{total_prototypes}",
            )
            x = x.to(model.device)[None]
            x = model.augmented_preprocessing(x)
            prediction = model.patch_exec(x, model.backbone)
            for layer, embedding in zip(model.layers, prediction):
                prototype_embeddings[layer].append(
                    embedding.reshape(-1, embedding.shape[-1])
                )
            # The number of extracted patches is the meaningful progress
            # signal for this stage.
            extracted = sum(len(v) for v in prototype_embeddings.values())
            report_metric(
                "prototype", i + 1, total_prototypes,
                float(extracted), "已提取的特征块数",
                {
                    # The per-layer breakdown shows which feature layers
                    # actually contribute vectors to the memory bank.
                    "per_layer": {
                        str(layer): len(vectors)
                        for layer, vectors in prototype_embeddings.items()
                    },
                },
            )
            self._report_memory(report_metric)

        # ── Phase 2: subsample into a fixed-size memory bank ──────────────
        report("subsample", 0, len(model.layers), "构建记忆库…")
        report_metric("subsample", 0, len(model.layers), None, "开始构建记忆库")
        model.prototype_embeddings = {}
        for idx, layer in enumerate(model.layers):
            self._check_cancel(should_cancel)
            report(
                "subsample", idx, len(model.layers),
                f"构建记忆库 (层 {layer})…",
            )
            embeddings = prototype_embeddings[layer]
            if not embeddings:
                raise ValueError(f"层 {layer} 没有提取到特征")
            embeddings = np.concatenate(embeddings, axis=0).astype(np.float32)
            embeddings = subsampling_distance_based_fast(
                embeddings,
                model.max_database_size,
                model.device,
                iterations=100,
                normalize=False,
                knn_neighbors=100,
            )
            model.prototype_embeddings[layer] = torch.as_tensor(embeddings).to(model.device)
            self._clear_cache()
            report_metric(
                "subsample", idx + 1, len(model.layers),
                float(len(embeddings)), f"层 {layer} 的记忆库大小",
                {
                    "layer": layer,
                    # Whether the bank saturated: a bank at the cap cannot
                    # grow any further, so a bigger cap would not help.
                    "saturated": len(embeddings) >= model.max_database_size,
                    "cap": model.max_database_size,
                },
            )
            self._report_memory(report_metric)

        # ── Phase 3: auto-detect the threshold ────────────────────────────
        anomaly_maps: list[np.ndarray] = []
        total_threshold = len(threshold_images)
        report_metric("threshold", 0, total_threshold, None, "开始标定阈值")
        for i, x in enumerate(threshold_images):
            self._check_cancel(should_cancel)
            report(
                "threshold", i, total_threshold,
                f"标定阈值 {i + 1}/{total_threshold}",
            )
            anomaly_map, _ = model.predict(x)
            anomaly_maps.append(anomaly_map)
            # The running peak score shows how the threshold converges.
            peak = float(np.max(anomaly_map)) if anomaly_map.size else 0.0

            # The final threshold is the percentile of *every* anomaly-map
            # pixel, not of the per-image peaks. So the running estimate
            # accumulates the pixels too — otherwise the curve would
            # converge to a different number than the threshold that
            # actually ends up being used.
            pixels = np.concatenate([m.ravel() for m in anomaly_maps])
            estimate = float(
                np.percentile(pixels, model.threshold_percentile)
                * model.threshold_factor
            )
            report_metric(
                "threshold", i + 1, total_threshold, peak, "当前峰值分数",
                {"estimate": estimate, "pixels": int(pixels.size)},
            )
            self._report_memory(report_metric)

        if not anomaly_maps:
            raise ValueError("阈值标定样本为空，无法自动检测阈值")

        model.threshold = float(
            np.percentile(anomaly_maps, model.threshold_percentile) * model.threshold_factor
        )
        logger.info("Auto-detected threshold: %.4f", model.threshold)

        report_metric(
            "threshold", total_threshold, total_threshold,
            float(model.threshold), "自动阈值",
            {"final": True, "estimate": float(model.threshold)},
        )
        report("done", 1, 1, f"训练完成，自动阈值 {model.threshold:.4f}")
        return model

    def _report_memory(
        self,
        report_metric: Callable[..., None],
    ) -> None:
        """Report the current GPU memory allocation.

        The memory the run needs is a real constraint — a 32 GB card runs
        ViT-H/16+ comfortably and ViT-L/16+ not at all — so it is worth
        showing rather than discovering through an out-of-memory crash.

        On a CPU run there is nothing to report, and the chart simply does
        not appear.

        The samples are numbered with a counter of their own: they are
        taken in every phase, so the per-phase index would make the
        chart's x-axis jump backwards. They are also thinned out — a
        thousand samples would say nothing a hundred do not, and they
        would bloat the saved report.
        """
        if not self.config.device.startswith("cuda"):
            return
        try:
            allocated = torch.cuda.memory_allocated()
            reserved = torch.cuda.memory_reserved()
            peak = torch.cuda.max_memory_allocated()
        except Exception:  # noqa: BLE001 - telemetry must never break a run
            return

        self._memory_samples += 1
        if self._memory_samples % MEMORY_SAMPLE_EVERY != 1:
            return

        report_metric(
            "memory", self._memory_samples, 0,
            allocated / (1024 * 1024), "已分配显存 (MB)",
            {
                "reserved": reserved / (1024 * 1024),
                "peak": peak / (1024 * 1024),
            },
        )

    # ── Persistence ──────────────────────────────────────────────────────
    def save(self, model: SuperADD, output_dir: Path | str, stem: str = "model") -> Path:
        """Write the model artifacts into ``output_dir``.

        SuperADD's ``to_disk`` takes an extension-less stem and writes
        ``<stem>.json`` + ``<stem>.npz``.

        Returns:
            The directory the artifacts were written to.
        """
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        model.to_disk(out / stem)
        return out

    # ── Cleanup ──────────────────────────────────────────────────────────
    def release(self) -> None:
        """Drop the model reference and free GPU memory."""
        self.model = None
        self._clear_cache()

    @staticmethod
    def _clear_cache() -> None:
        """Free CUDA cache and collect garbage."""
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # best-effort cleanup
            logger.debug("CUDA cache clear failed", exc_info=True)
        gc.collect()

"""Inference engine for SuperADD — Qt-free.

Wraps :class:`industrial.model.SuperADD` for batch inference and turns the
model's raw anomaly map into the region geometry the UI draws.

Two things the raw model does not do:

1. **Region extraction.** ``SuperADD.predict`` returns a binary mask after
   morphological post-processing, but the GUI needs *coordinates* — bounding
   boxes and contours — to draw and to save.
2. **Threshold override.** The model's threshold is baked in at training
   time. The GUI lets the user tune it interactively without retraining, so
   the detector accepts an explicit threshold per run.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from industrial.model import SuperADD
from industrial.post_process import (
    erosion_on_binary_maps,
    fill_closed_regions,
    multi_oriented_closing,
)

from src.core.types import AnomalyRegion, DetectionResult

logger = logging.getLogger(__name__)

#: Progress callback: ``(current, total, message)``.
ProgressCallback = Callable[[int, int, str], None]

#: Cancellation probe — returns ``True`` when the user asked to abort.
CancelCallback = Callable[[], bool]


class DetectionCancelled(Exception):
    """Raised internally to break out of the inference loop on user request."""


@dataclass
class DetectionOptions:
    """Controls how regions are extracted from an anomaly map.

    Attributes:
        threshold: Override for the model's threshold. ``None`` uses the
            model's own auto-detected value.
        min_region_area: Regions smaller than this (in anomaly-map pixels)
            are discarded as noise.
        apply_postprocessing: Whether to run SuperADD's morphological closing
            and hole filling before extracting regions. Turning it off yields
            raw, speckled regions — useful for debugging the threshold.
    """

    threshold: float | None = None
    min_region_area: int = 20
    apply_postprocessing: bool = True


class Detector:
    """Runs a trained SuperADD model over images.

    The detector caches the raw anomaly map for each analyzed image. This is
    what makes an interactive threshold slider possible: re-thresholding is
    pure NumPy over the cached map, so it does not re-run the DINOv3
    backbone.

    Two further caches make re-thresholding cheap:

    * :attr:`peak_scores` — the peak of a map does not depend on the
      threshold, so it is computed once.
    * :attr:`_region_cache` — the extracted regions for a given
      ``(image, threshold)`` pair. Re-thresholding at a threshold that was
      already applied returns instantly.
    """

    def __init__(self, model: SuperADD, options: DetectionOptions | None = None):
        self.model = model
        self.options = options or DetectionOptions()
        #: Raw anomaly maps keyed by image path.
        self.raw_maps: dict[str, np.ndarray] = {}
        #: Peak score of each cached map, keyed by image path.
        #:
        #: The peak is a property of the *map*, not of the threshold, so it
        #: is computed once at detection time. Re-thresholding then reads it
        #: from here instead of re-scanning the whole map — which matters
        #: because the slider fires on every drag step.
        self.peak_scores: dict[str, float] = {}
        #: Extracted regions keyed by ``(image_path, threshold)``.
        self._region_cache: dict[tuple[str, float], list[AnomalyRegion]] = {}

    # ── Threshold ────────────────────────────────────────────────────────
    @property
    def default_threshold(self) -> float:
        """The model's auto-detected threshold."""
        return float(self.model.threshold)

    @property
    def effective_threshold(self) -> float:
        """The threshold actually in use, honouring the user's override."""
        if self.options.threshold is None:
            return self.default_threshold
        return float(self.options.threshold)

    # ── Single image ─────────────────────────────────────────────────────
    def detect(self, image_tensor: torch.Tensor, image_path: str = "") -> DetectionResult:
        """Analyze one image.

        Args:
            image_tensor: CHW float tensor in ``[0, 1]``.
            image_path: Optional path used as the cache key.

        Returns:
            A :class:`DetectionResult` with the anomaly score and the region
            geometry in the anomaly map's coordinate space.
        """
        threshold = self.effective_threshold
        anomaly_map, _ = self.model.predict(image_tensor)

        max_score = float(np.max(anomaly_map)) if anomaly_map.size else 0.0
        if image_path:
            self.raw_maps[image_path] = anomaly_map
            self.peak_scores[image_path] = max_score

        regions = self._regions_for(image_path, anomaly_map, threshold)

        return DetectionResult(
            image_path=image_path,
            image_size=(0, 0),
            max_score=max_score,
            threshold=threshold,
            is_anomalous=max_score > threshold,
            regions=regions,
            map_shape=(int(anomaly_map.shape[0]), int(anomaly_map.shape[1])),
        )

    def rethreshold(self, image_path: str, threshold: float) -> DetectionResult | None:
        """Re-derive the result for a cached image at a new threshold.

        Args:
            image_path: The image path (the cache key).
            threshold: The new threshold.

        Returns:
            A new :class:`DetectionResult`, or ``None`` if the image was not
            analyzed before.
        """
        anomaly_map = self.raw_maps.get(image_path)
        if anomaly_map is None:
            return None

        regions = self._regions_for(image_path, anomaly_map, threshold)

        # The peak was computed once when the map was cached; recompute only
        # if the cache was populated without it (e.g. by an older caller).
        max_score = self.peak_scores.get(image_path)
        if max_score is None:
            max_score = float(np.max(anomaly_map)) if anomaly_map.size else 0.0
            self.peak_scores[image_path] = max_score

        return DetectionResult(
            image_path=image_path,
            image_size=(0, 0),
            max_score=max_score,
            threshold=threshold,
            is_anomalous=max_score > threshold,
            regions=regions,
            map_shape=(int(anomaly_map.shape[0]), int(anomaly_map.shape[1])),
        )

    # ── Batch ────────────────────────────────────────────────────────────
    def detect_batch(
        self,
        images: list[torch.Tensor],
        paths: list[Path] | None = None,
        on_progress: ProgressCallback | None = None,
        should_cancel: CancelCallback | None = None,
    ) -> list[DetectionResult]:
        """Analyze a list of images.

        Args:
            images: CHW float tensors.
            paths: Optional matching source paths (for reporting).
            on_progress: Progress callback.
            should_cancel: Cancellation probe.

        Raises:
            DetectionCancelled: If the user cancelled.
        """
        results: list[DetectionResult] = []
        total = len(images)

        for i, tensor in enumerate(images):
            if should_cancel is not None and should_cancel():
                raise DetectionCancelled()

            if on_progress is not None:
                on_progress(i, total, f"检测 {i + 1}/{total}")

            result = self.detect(tensor)
            if paths is not None and i < len(paths):
                result.image_path = str(paths[i])
            results.append(result)

        if on_progress is not None:
            on_progress(total, total, "检测完成")
        return results

    # ── Region extraction ────────────────────────────────────────────────
    def _regions_for(
        self,
        image_path: str,
        anomaly_map: np.ndarray,
        threshold: float,
    ) -> list[AnomalyRegion]:
        """Extract the regions for one image, using the region cache.

        The morphological post-processing is the expensive part of region
        extraction (~20 ms per image), and re-thresholding repeats it for
        every cached image. Caching by ``(image, threshold)`` makes a repeat
        visit to the same threshold instant.
        """
        if not image_path:
            return self.extract_regions(anomaly_map, threshold)

        key = (image_path, float(threshold))
        cached = self._region_cache.get(key)
        if cached is None:
            cached = self.extract_regions(anomaly_map, threshold)
            self._region_cache[key] = cached
        return cached

    def clear_cache(self) -> None:
        """Drop every cached map, peak score and region set."""
        self.raw_maps.clear()
        self.peak_scores.clear()
        self._region_cache.clear()

    def extract_regions(self, anomaly_map: np.ndarray, threshold: float) -> list[AnomalyRegion]:
        """Extract anomaly regions from a raw anomaly map.

        The anomaly map is at a reduced resolution (1/``evaluation_downscale``
        of the source image), so the returned coordinates are in *anomaly map*
        pixels. The UI scales them to the displayed image.

        Args:
            anomaly_map: The raw float anomaly map.
            threshold: Score threshold.

        Returns:
            Regions sorted by descending peak score.
        """
        if anomaly_map.size == 0:
            return []

        map_h, map_w = anomaly_map.shape[:2]

        if self.options.apply_postprocessing:
            mask = multi_oriented_closing(
                anomaly_map,
                threshold,
                self.model.postprocessing.closing_radius,
                self.model.postprocessing.closing_angles,
                self.model.postprocessing.closing_lower_threshold,
            )
            mask = fill_closed_regions(mask)
            if self.model.postprocessing.binary_erosion > 0:
                mask = erosion_on_binary_maps(
                    mask, self.model.postprocessing.binary_erosion
                )
        else:
            mask = (anomaly_map > threshold).astype(np.uint8)

        if not mask.any():
            return []

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        regions: list[AnomalyRegion] = []
        for contour in contours:
            area = int(cv2.contourArea(contour))
            if area < self.options.min_region_area:
                continue

            x, y, w, h = cv2.boundingRect(contour)

            # Peak score inside the region's bounding box.
            x2 = min(x + w, map_w)
            y2 = min(y + h, map_h)
            if x2 <= x or y2 <= y:
                continue
            patch = anomaly_map[y:y2, x:x2]
            peak = float(patch.max()) if patch.size else 0.0

            regions.append(
                AnomalyRegion(
                    x=int(x), y=int(y), width=int(w), height=int(h),
                    score=peak, area=area,
                )
            )

        regions.sort(key=lambda r: r.score, reverse=True)
        return regions

    # ── Rendering helpers ────────────────────────────────────────────────
    @staticmethod
    def build_overlay(
        rgb: np.ndarray,
        anomaly_map: np.ndarray,
        regions: list[AnomalyRegion],
        threshold: float,
        show_heatmap: bool = True,
        show_regions: bool = True,
        show_boxes: bool = True,
        heatmap_opacity: float = 0.55,
    ) -> np.ndarray:
        """Render detections on top of the source image.

        Args:
            rgb: The source image as an RGB array.
            anomaly_map: The raw anomaly map (reduced resolution).
            regions: Regions in anomaly-map coordinates.
            threshold: Threshold used for the binary mask.
            show_heatmap: Draw the colour-coded anomaly heatmap.
            show_regions: Draw filled translucent masks.
            show_boxes: Draw bounding boxes and contour outlines.
            heatmap_opacity: Opacity of the heatmap overlay, 0..1.

        Returns:
            A new RGB array with the overlay applied.
        """
        out = rgb.copy()
        if out.ndim == 2:
            out = cv2.cvtColor(out, cv2.COLOR_GRAY2RGB)

        height, width = out.shape[:2]

        if show_heatmap and anomaly_map.size:
            heat = anomaly_map.astype(np.float32)
            # Normalise against the threshold so the threshold is the
            # midpoint of the colour ramp: below-threshold areas stay blue,
            # above-threshold areas go red.
            scale = max(threshold, 1e-6)
            heat = np.clip(heat / (scale * 2.0), 0.0, 1.0)
            heat_u8 = (heat * 255).astype(np.uint8)
            heat_color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
            heat_color = cv2.cvtColor(heat_color, cv2.COLOR_BGR2RGB)
            heat_color = cv2.resize(
                heat_color, (width, height), interpolation=cv2.INTER_LINEAR
            )
            out = cv2.addWeighted(
                out, 1.0 - heatmap_opacity, heat_color, heatmap_opacity, 0.0
            )

        map_h = anomaly_map.shape[0] if anomaly_map.size else 1
        map_w = anomaly_map.shape[1] if anomaly_map.size else 1

        if show_regions and regions:
            # Build a full-resolution mask from the region boxes so the filled
            # overlay is visible even though the map is low resolution.
            mask_full = np.zeros((height, width), dtype=np.uint8)
            for region in regions:
                x1 = int(region.x * width / map_w)
                y1 = int(region.y * height / map_h)
                x2 = int((region.x + region.width) * width / map_w)
                y2 = int((region.y + region.height) * height / map_h)
                cv2.rectangle(
                    mask_full, (x1, y1), (max(x2, x1 + 1), max(y2, y1 + 1)), 255, -1
                )
            tint = out.copy()
            tint[mask_full > 0] = (255, 90, 90)
            out = cv2.addWeighted(out, 0.75, tint, 0.25, 0.0)

        if show_boxes and regions:
            for region in regions:
                x1 = int(region.x * width / map_w)
                y1 = int(region.y * height / map_h)
                x2 = int((region.x + region.width) * width / map_w)
                y2 = int((region.y + region.height) * height / map_h)
                cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 120), 2)
                cv2.putText(
                    out, f"{region.score:.3f}", (x1, max(14, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 120), 2,
                    cv2.LINE_AA,
                )

        return out

    # ── Model loading ────────────────────────────────────────────────────
    @staticmethod
    def load(model_dir: Path | str, device: str | None = None) -> SuperADD:
        """Load a trained model from a directory.

        Args:
            model_dir: Directory containing ``model.json`` and ``model.npz``.
            device: Optional device override, applied after loading.

        Raises:
            FileNotFoundError: If the artifacts are missing.
        """
        directory = Path(model_dir)
        stem = directory / "model"
        if not stem.with_suffix(".json").exists() or not stem.with_suffix(".npz").exists():
            raise FileNotFoundError(f"模型文件缺失: {stem}.json / {stem}.npz")

        model = SuperADD.from_disk(stem)

        if device and model.device != device:
            model.device = device
            model.augmented_preprocessing.device = device
            model.preprocessing.device = device
            model.prototype_embeddings = {
                k: v.to(device) for k, v in (model.prototype_embeddings or {}).items()
            }

        return model

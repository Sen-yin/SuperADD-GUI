"""Domain types for anomaly detection — Qt-free.

These are the pure data structures exchanged between the engine (which
computes them) and the UI (which renders them). They must stay free of any
Qt import so the engine remains testable headlessly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class AnomalyRegion:
    """One detected anomaly region in pixel coordinates of the source image.

    Attributes:
        x: Left edge in pixels.
        y: Top edge in pixels.
        width: Width in pixels.
        height: Height in pixels.
        score: Peak anomaly score inside the region (raw model score, not
            normalized). This is the value compared against the threshold.
        area: Region area in pixels.
    """

    x: int
    y: int
    width: int
    height: int
    score: float
    area: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "score": self.score,
            "area": self.area,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AnomalyRegion":
        return cls(
            x=int(d["x"]),
            y=int(d["y"]),
            width=int(d["width"]),
            height=int(d["height"]),
            score=float(d["score"]),
            area=int(d.get("area", 0)),
        )


@dataclass
class DetectionResult:
    """The result of running the anomaly detector on one image.

    Attributes:
        image_path: Absolute path of the analyzed image.
        image_size: ``(width, height)`` of the source image.
        max_score: Highest raw anomaly score over the whole image. This is the
            image-level anomaly score used for thresholding decisions.
        threshold: The threshold in effect when the detection ran.
        is_anomalous: Whether ``max_score`` exceeded ``threshold``.
        regions: Detected anomaly regions (pixel coordinates of source image).
        map_shape: ``(height, width)`` of the raw anomaly map, i.e. the
            downscaled resolution the model actually produced.
    """

    image_path: str
    image_size: tuple[int, int]
    max_score: float
    threshold: float
    is_anomalous: bool
    regions: list[AnomalyRegion] = field(default_factory=list)
    map_shape: tuple[int, int] = (0, 0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_path": self.image_path,
            "image_size": list(self.image_size),
            "max_score": self.max_score,
            "threshold": self.threshold,
            "is_anomalous": self.is_anomalous,
            "regions": [r.to_dict() for r in self.regions],
            "map_shape": list(self.map_shape),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DetectionResult":
        size = d.get("image_size", [0, 0])
        shape = d.get("map_shape", [0, 0])
        return cls(
            image_path=str(d["image_path"]),
            image_size=(int(size[0]), int(size[1])),
            max_score=float(d.get("max_score", 0.0)),
            threshold=float(d.get("threshold", 0.0)),
            is_anomalous=bool(d.get("is_anomalous", False)),
            regions=[AnomalyRegion.from_dict(r) for r in d.get("regions", [])],
            map_shape=(int(shape[0]), int(shape[1])),
        )


@dataclass
class ImageSummary:
    """Lightweight per-image row shown in the results table.

    Deliberately small: the full anomaly map is not persisted per image in
    the summary file — only the scalar scores and the region geometry.
    """

    image_path: str
    max_score: float
    is_anomalous: bool
    region_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_path": self.image_path,
            "max_score": self.max_score,
            "is_anomalous": self.is_anomalous,
            "region_count": self.region_count,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ImageSummary":
        return cls(
            image_path=str(d["image_path"]),
            max_score=float(d.get("max_score", 0.0)),
            is_anomalous=bool(d.get("is_anomalous", False)),
            region_count=int(d.get("region_count", 0)),
        )

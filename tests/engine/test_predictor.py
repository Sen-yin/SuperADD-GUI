"""Tests for the detection engine.

A stub model stands in for the real SuperADD backbone so these tests run
in milliseconds and need neither a GPU nor the DINOv3 weights.
"""
import numpy as np
import pytest

from src.core.types import AnomalyRegion
from src.engine.predictor import DetectionOptions, Detector


class StubPostprocessing:
    closing_radius = 26
    closing_angles = 16
    closing_lower_threshold = 0.8
    binary_erosion = 0


class StubModel:
    """Minimal stand-in for :class:`industrial.model.SuperADD`."""

    def __init__(self, anomaly_map: np.ndarray, threshold: float = 0.5):
        self._map = anomaly_map
        self.threshold = threshold
        self.postprocessing = StubPostprocessing()
        self.device = "cpu"

    def predict(self, image_tensor):
        return self._map, image_tensor


@pytest.fixture
def hot_map():
    """A 100x100 map with a hot blob in the middle."""
    m = np.zeros((100, 100), dtype=np.float32)
    m[40:60, 40:60] = 0.95
    return m


@pytest.fixture
def detector(hot_map):
    return Detector(StubModel(hot_map, threshold=0.5))


class TestDetectionOptions:
    def test_defaults(self):
        opts = DetectionOptions()
        assert opts.threshold is None
        assert opts.min_region_area == 20
        assert opts.apply_postprocessing is True


class TestDetect:
    def test_finds_the_hot_region(self, detector):
        import torch

        result = detector.detect(torch.zeros(3, 64, 64), "/tmp/a.png")
        assert len(result.regions) == 1
        assert result.regions[0].score == pytest.approx(0.95, abs=0.01)

    def test_max_score_is_the_peak(self, detector):
        import torch

        result = detector.detect(torch.zeros(3, 64, 64), "/tmp/a.png")
        assert result.max_score == pytest.approx(0.95, abs=0.01)

    def test_is_anomalous_above_threshold(self, detector):
        import torch

        result = detector.detect(torch.zeros(3, 64, 64), "/tmp/a.png")
        assert result.is_anomalous is True

    def test_below_threshold_yields_no_regions(self, hot_map):
        import torch

        det = Detector(StubModel(hot_map, threshold=0.99))
        result = det.detect(torch.zeros(3, 64, 64), "/tmp/a.png")
        assert result.regions == []
        assert result.is_anomalous is False

    def test_caches_the_raw_map(self, detector):
        import torch

        detector.detect(torch.zeros(3, 64, 64), "/tmp/a.png")
        assert "/tmp/a.png" in detector.raw_maps

    def test_map_shape_is_recorded(self, detector):
        import torch

        result = detector.detect(torch.zeros(3, 64, 64), "/tmp/a.png")
        assert result.map_shape == (100, 100)

    def test_threshold_override_is_honoured(self, hot_map):
        import torch

        det = Detector(StubModel(hot_map, threshold=0.5), DetectionOptions(threshold=0.99))
        result = det.detect(torch.zeros(3, 64, 64), "/tmp/a.png")
        assert result.threshold == 0.99
        assert result.regions == []


class TestThreshold:
    def test_effective_threshold_uses_the_override(self, hot_map):
        det = Detector(StubModel(hot_map, 0.5), DetectionOptions(threshold=0.8))
        assert det.effective_threshold == 0.8

    def test_effective_threshold_falls_back_to_the_model(self, hot_map):
        det = Detector(StubModel(hot_map, 0.5))
        assert det.effective_threshold == 0.5

    def test_default_threshold_property(self, hot_map):
        det = Detector(StubModel(hot_map, 0.42))
        assert det.default_threshold == 0.42


class TestRethreshold:
    def test_rethreshold_reuses_the_cached_map(self, detector):
        import torch

        detector.detect(torch.zeros(3, 64, 64), "/tmp/a.png")
        result = detector.rethreshold("/tmp/a.png", 0.99)
        assert result is not None
        assert result.regions == []
        assert result.threshold == 0.99

    def test_rethreshold_lowering_finds_regions_again(self, detector):
        import torch

        detector.detect(torch.zeros(3, 64, 64), "/tmp/a.png")
        result = detector.rethreshold("/tmp/a.png", 0.5)
        assert len(result.regions) == 1

    def test_rethreshold_unknown_image_returns_none(self, detector):
        assert detector.rethreshold("/tmp/never-seen.png", 0.5) is None

    def test_rethreshold_does_not_rerun_the_model(self, detector):
        import torch

        calls = []
        original = detector.model.predict

        def counting_predict(t):
            calls.append(t)
            return original(t)

        detector.model.predict = counting_predict
        detector.detect(torch.zeros(3, 64, 64), "/tmp/a.png")
        detector.rethreshold("/tmp/a.png", 0.7)
        assert len(calls) == 1  # the backbone ran exactly once

    def test_peak_score_is_cached_at_detection_time(self, detector):
        """The peak is a property of the map, so it is computed once."""
        import torch

        detector.detect(torch.zeros(3, 64, 64), "/tmp/a.png")
        assert "/tmp/a.png" in detector.peak_scores
        assert detector.peak_scores["/tmp/a.png"] == pytest.approx(0.95, abs=0.01)

    def test_rethreshold_reuses_the_cached_peak(self, detector):
        """Re-thresholding must not rescan the map for its maximum."""
        import torch

        detector.detect(torch.zeros(3, 64, 64), "/tmp/a.png")
        detector.rethreshold("/tmp/a.png", 0.7)

        # Corrupt the cached peak: a rescan would overwrite it, a cache hit
        # would leave the corrupted value in place.
        detector.peak_scores["/tmp/a.png"] = -1.0
        result = detector.rethreshold("/tmp/a.png", 0.7)
        assert result.max_score == -1.0

    def test_rethreshold_reuses_cached_regions(self, detector):
        """The same threshold twice must not redo the morphology."""
        import torch

        detector.detect(torch.zeros(3, 64, 64), "/tmp/a.png")

        calls = []
        original = detector.extract_regions

        def counting_extract(m, t):
            calls.append(t)
            return original(m, t)

        detector.extract_regions = counting_extract

        detector.rethreshold("/tmp/a.png", 0.7)
        detector.rethreshold("/tmp/a.png", 0.7)
        assert len(calls) == 1  # the second call was served from the cache

    def test_a_different_threshold_bypasses_the_region_cache(self, detector):
        import torch

        detector.detect(torch.zeros(3, 64, 64), "/tmp/a.png")

        calls = []
        original = detector.extract_regions

        def counting_extract(m, t):
            calls.append(t)
            return original(m, t)

        detector.extract_regions = counting_extract

        detector.rethreshold("/tmp/a.png", 0.7)
        detector.rethreshold("/tmp/a.png", 0.8)
        assert len(calls) == 2

    def test_clear_cache_drops_everything(self, detector):
        import torch

        detector.detect(torch.zeros(3, 64, 64), "/tmp/a.png")
        detector.clear_cache()
        assert detector.raw_maps == {}
        assert detector.peak_scores == {}
        assert detector.rethreshold("/tmp/a.png", 0.7) is None


class TestExtractRegions:
    def test_min_region_area_filters_noise(self, hot_map):
        det = Detector(StubModel(hot_map), DetectionOptions(min_region_area=100000))
        assert det.extract_regions(hot_map, 0.5) == []

    def test_empty_map_yields_no_regions(self, detector):
        assert detector.extract_regions(np.zeros((10, 10), dtype=np.float32), 0.5) == []

    def test_regions_are_sorted_by_score(self):
        m = np.zeros((100, 100), dtype=np.float32)
        m[10:20, 10:20] = 0.60
        m[60:80, 60:80] = 0.99
        det = Detector(StubModel(m))
        regions = det.extract_regions(m, 0.5)
        assert len(regions) == 2
        assert regions[0].score > regions[1].score

    def test_region_coordinates_are_within_the_map(self, hot_map):
        det = Detector(StubModel(hot_map))
        for region in det.extract_regions(hot_map, 0.5):
            assert region.x >= 0
            assert region.y >= 0
            assert region.x + region.width <= hot_map.shape[1]
            assert region.y + region.height <= hot_map.shape[0]


class TestBuildOverlay:
    def test_returns_an_array_of_the_same_size(self, hot_map):
        rgb = np.zeros((200, 300, 3), dtype=np.uint8)
        regions = [AnomalyRegion(10, 10, 20, 20, 0.9, 400)]
        out = Detector.build_overlay(rgb, hot_map, regions, 0.5)
        assert out.shape == rgb.shape

    def test_does_not_mutate_the_source(self, hot_map):
        rgb = np.zeros((200, 300, 3), dtype=np.uint8)
        original = rgb.copy()
        regions = [AnomalyRegion(10, 10, 20, 20, 0.9, 400)]
        Detector.build_overlay(rgb, hot_map, regions, 0.5)
        assert np.array_equal(rgb, original)

    def test_heatmap_changes_the_pixels(self, hot_map):
        rgb = np.full((200, 300, 3), 100, dtype=np.uint8)
        out = Detector.build_overlay(rgb, hot_map, [], 0.5, show_heatmap=True)
        assert not np.array_equal(out, rgb)

    def test_boxes_can_be_switched_off(self, hot_map):
        rgb = np.full((200, 300, 3), 100, dtype=np.uint8)
        regions = [AnomalyRegion(40, 40, 20, 20, 0.9, 400)]
        with_boxes = Detector.build_overlay(
            rgb, hot_map, regions, 0.5, show_heatmap=False, show_regions=False,
        )
        without_boxes = Detector.build_overlay(
            rgb, hot_map, regions, 0.5, show_heatmap=False, show_regions=False,
            show_boxes=False,
        )
        assert not np.array_equal(with_boxes, without_boxes)

    def test_grayscale_input_is_promoted_to_rgb(self, hot_map):
        gray = np.zeros((200, 300), dtype=np.uint8)
        out = Detector.build_overlay(gray, hot_map, [], 0.5)
        assert out.ndim == 3
        assert out.shape[2] == 3


class TestLoad:
    def test_missing_artifacts_raise(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            Detector.load(tmp_path / "nope")

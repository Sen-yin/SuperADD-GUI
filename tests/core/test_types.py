"""Tests for the Qt-free domain types."""

from src.core.types import AnomalyRegion, DetectionResult, ImageSummary


class TestAnomalyRegion:
    def test_roundtrip(self):
        region = AnomalyRegion(x=10, y=20, width=100, height=50, score=0.87, area=5000)
        restored = AnomalyRegion.from_dict(region.to_dict())
        assert restored == region

    def test_from_dict_coerces_types(self):
        region = AnomalyRegion.from_dict({
            "x": "10", "y": "20", "width": "100",
            "height": "50", "score": "0.5",
        })
        assert region.x == 10
        assert region.score == 0.5
        assert region.area == 0  # defaults when absent


class TestDetectionResult:
    def test_roundtrip(self):
        result = DetectionResult(
            image_path="/tmp/a.png",
            image_size=(1024, 768),
            max_score=0.93,
            threshold=0.8,
            is_anomalous=True,
            regions=[AnomalyRegion(1, 2, 3, 4, 0.9, 12)],
            map_shape=(32, 32),
        )
        restored = DetectionResult.from_dict(result.to_dict())
        assert restored == result

    def test_tuples_survive_json_as_lists(self):
        result = DetectionResult(
            image_path="/tmp/a.png",
            image_size=(1024, 768),
            max_score=0.1,
            threshold=0.8,
            is_anomalous=False,
        )
        restored = DetectionResult.from_dict(result.to_dict())
        assert restored.image_size == (1024, 768)
        assert restored.map_shape == (0, 0)
        assert restored.regions == []


class TestImageSummary:
    def test_roundtrip(self):
        summary = ImageSummary(
            image_path="/tmp/a.png",
            max_score=0.42,
            is_anomalous=False,
            region_count=2,
        )
        assert ImageSummary.from_dict(summary.to_dict()) == summary

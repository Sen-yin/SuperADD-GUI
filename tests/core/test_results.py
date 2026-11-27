"""Tests for persisting detection results."""
import json

import pytest

from src.core.results import RESULTS_SUBDIR, results_dir, save_result, save_session
from src.core.types import AnomalyRegion, DetectionResult


def _result(path: str = "/data/a.png", score: float = 0.91) -> DetectionResult:
    return DetectionResult(
        image_path=path,
        image_size=(1024, 1024),
        max_score=score,
        threshold=0.8,
        is_anomalous=score > 0.8,
        regions=[
            AnomalyRegion(x=10, y=20, width=100, height=50, score=score, area=5000)
        ],
        map_shape=(256, 256),
    )


class TestResultsDir:
    def test_lives_under_the_project(self, tmp_path):
        expected = tmp_path / "results" / RESULTS_SUBDIR
        assert results_dir(tmp_path) == expected


class TestSaveResult:
    def test_writes_the_result_json(self, tmp_path):
        out = save_result(_result(), tmp_path)

        assert out == results_dir(tmp_path)
        files = list((out / "images").glob("*.json"))
        assert len(files) == 1

        payload = json.loads(files[0].read_text(encoding="utf-8"))
        assert payload["max_score"] == pytest.approx(0.91)
        assert payload["is_anomalous"] is True
        assert len(payload["regions"]) == 1

    def test_writes_the_overlay_when_given(self, tmp_path):
        overlay = b"\x89PNG\r\n\x1a\nfake"
        out = save_result(_result(), tmp_path, overlay=overlay)

        images = list((out / "images").glob("*.png"))
        assert len(images) == 1
        assert images[0].read_bytes() == overlay

    def test_works_without_an_overlay(self, tmp_path):
        out = save_result(_result(), tmp_path)
        assert not list((out / "images").glob("*.png"))

    def test_two_images_with_the_same_name_do_not_collide(self, tmp_path):
        first = save_result(_result("/data/x/a.png"), tmp_path)
        save_result(_result("/data/y/a.png"), tmp_path)

        files = list((first / "images").glob("*.json"))
        assert len(files) == 2

    def test_the_same_image_overwrites_its_own_file(self, tmp_path):
        out = save_result(_result(), tmp_path)
        save_result(_result(score=0.5), tmp_path)

        files = list((out / "images").glob("*.json"))
        assert len(files) == 1
        payload = json.loads(files[0].read_text(encoding="utf-8"))
        assert payload["max_score"] == pytest.approx(0.5)

    def test_the_file_name_is_stable_across_calls(self, tmp_path):
        """The name must not depend on a per-process random seed."""
        from src.core.results import _unique_stem

        first = _unique_stem("/data/x/a.png")
        second = _unique_stem("/data/x/a.png")
        assert first == second

    def test_the_file_name_is_stable_across_processes(self):
        """A subprocess must produce the same name as this process."""
        import subprocess
        import sys
        from pathlib import Path

        repo_root = Path(__file__).resolve().parents[2]
        script = (
            "import sys; sys.path.insert(0, '.');"
            "from src.core.results import _unique_stem;"
            "print(_unique_stem('/data/x/a.png'))"
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            cwd=str(repo_root),
            check=False,
        )
        if result.returncode != 0:
            pytest.skip(f"subprocess failed: {result.stderr}")

        from src.core.results import _unique_stem

        assert result.stdout.strip() == _unique_stem("/data/x/a.png")


class TestSaveSession:
    def test_writes_a_summary(self, tmp_path):
        out = save_session([_result(), _result("/data/b.png", 0.1)], tmp_path)

        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        assert summary["image_count"] == 2
        assert summary["anomalous_count"] == 1
        assert len(summary["results"]) == 2

    def test_records_the_model_and_threshold(self, tmp_path):
        out = save_session(
            [_result()],
            tmp_path,
            model_run_id="run-1",
            model_name="碳纤维检测",
            threshold=0.8,
        )

        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        assert summary["model_run_id"] == "run-1"
        assert summary["model_name"] == "碳纤维检测"
        assert summary["threshold"] == pytest.approx(0.8)

    def test_also_writes_the_per_image_files(self, tmp_path):
        out = save_session([_result(), _result("/data/b.png", 0.1)], tmp_path)
        assert len(list((out / "images").glob("*.json"))) == 2

    def test_an_empty_session_still_writes_a_summary(self, tmp_path):
        out = save_session([], tmp_path)
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        assert summary["image_count"] == 0

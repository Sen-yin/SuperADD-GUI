"""Tests for project management."""
import pytest

from src.core.project import ProjectConfig, ProjectManager


class TestProjectConfig:
    def test_roundtrip(self):
        config = ProjectConfig(
            name="p",
            dataset_dir="/data",
            created_at="2026-01-01T00:00:00",
            detection_threshold=0.8,
        )
        restored = ProjectConfig.from_dict(config.to_dict())
        assert restored == config

    def test_from_dict_drops_unknown_keys(self):
        restored = ProjectConfig.from_dict({"name": "p", "bogus": 1})
        assert restored.name == "p"
        assert not hasattr(restored, "bogus")

    def test_from_dict_sanitizes_threshold(self):
        assert ProjectConfig.from_dict({"detection_threshold": "high"}).detection_threshold is None
        assert ProjectConfig.from_dict({"detection_threshold": 0.5}).detection_threshold == 0.5


class TestProjectManager:
    def test_create_makes_the_expected_layout(self, tmp_path):
        pm = ProjectManager.create(tmp_path / "proj", "my project", "/data")
        assert pm.project_dir.exists()
        assert pm.models_dir.exists()
        assert pm.results_dir.exists()
        assert pm.config_path.exists()

    def test_create_writes_the_config(self, tmp_path):
        pm = ProjectManager.create(tmp_path / "proj", "my project", "/data")
        assert pm.config.name == "my project"
        assert pm.config.dataset_dir == "/data"
        assert pm.config.created_at

    def test_open_reads_back_the_config(self, tmp_path):
        ProjectManager.create(tmp_path / "proj", "my project", "/data")
        pm = ProjectManager.open(tmp_path / "proj")
        assert pm.config.name == "my project"

    def test_open_missing_project_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            ProjectManager.open(tmp_path / "nope")

    def test_open_corrupt_config_raises(self, tmp_path):
        project = tmp_path / "proj"
        project.mkdir()
        (project / "project.json").write_text("{broken", encoding="utf-8")
        with pytest.raises(ValueError):
            ProjectManager.open(project)

    def test_open_creates_missing_subdirs(self, tmp_path):
        ProjectManager.create(tmp_path / "proj", "p", "/data")
        import shutil
        shutil.rmtree(tmp_path / "proj" / "models")
        pm = ProjectManager.open(tmp_path / "proj")
        assert pm.models_dir.exists()

    def test_save_persists_changes(self, tmp_path):
        pm = ProjectManager.create(tmp_path / "proj", "p", "/data")
        pm.config.name = "renamed"
        pm.save()
        assert ProjectManager.open(tmp_path / "proj").config.name == "renamed"

    def test_result_dir_is_under_results(self, tmp_path):
        pm = ProjectManager.create(tmp_path / "proj", "p", "/data")
        assert pm.result_dir("run1") == tmp_path / "proj" / "results" / "run1"

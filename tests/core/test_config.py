"""Tests for the global app configuration."""
import json

from src.core.config import AppConfig


class TestAppConfig:
    def test_default_values(self):
        cfg = AppConfig()
        assert cfg.recent_projects == []
        assert cfg.last_dataset_dir == ""
        assert cfg.show_heatmap is True
        assert cfg.show_regions is True
        assert cfg.show_boxes is True
        assert cfg.detection_threshold_override is None

    def test_save_and_load(self, tmp_path):
        config_path = tmp_path / "config.json"
        cfg = AppConfig(recent_projects=["/path/a", "/path/b"])
        cfg.save(config_path)
        loaded = AppConfig.load(config_path)
        assert loaded.recent_projects == ["/path/a", "/path/b"]

    def test_load_missing_returns_default(self, tmp_path):
        cfg = AppConfig.load(tmp_path / "missing.json")
        assert cfg.recent_projects == []

    def test_load_corrupt_returns_default(self, tmp_path):
        config_path = tmp_path / "config.json"
        config_path.write_text("{not json", encoding="utf-8")
        cfg = AppConfig.load(config_path)
        assert cfg.recent_projects == []

    def test_add_recent_project_dedups(self):
        cfg = AppConfig()
        cfg.add_recent_project("/proj/a")
        cfg.add_recent_project("/proj/b")
        cfg.add_recent_project("/proj/a")  # moves to front
        assert cfg.recent_projects[0] == "/proj/a"
        assert cfg.recent_projects[1] == "/proj/b"
        assert len(cfg.recent_projects) == 2

    def test_recent_projects_are_not_capped(self):
        """An entry stays until the user removes it by hand."""
        cfg = AppConfig()
        for i in range(15):
            cfg.add_recent_project(f"/proj/{i}")
        assert len(cfg.recent_projects) == 15
        assert cfg.recent_projects[0] == "/proj/14"
        assert cfg.recent_projects[-1] == "/proj/0"

    def test_remove_recent_project_drops_the_entry(self):
        cfg = AppConfig()
        cfg.add_recent_project("/proj/a")
        cfg.add_recent_project("/proj/b")

        assert cfg.remove_recent_project("/proj/a") is True
        assert cfg.recent_projects == ["/proj/b"]

    def test_remove_recent_project_reports_a_miss(self):
        cfg = AppConfig()
        cfg.add_recent_project("/proj/a")
        assert cfg.remove_recent_project("/proj/zzz") is False
        assert cfg.recent_projects == ["/proj/a"]

    def test_removal_survives_a_save_and_load(self, tmp_path):
        config_path = tmp_path / "config.json"
        cfg = AppConfig()
        cfg.add_recent_project("/proj/a")
        cfg.add_recent_project("/proj/b")
        cfg.remove_recent_project("/proj/a")
        cfg.save(config_path)

        reloaded = AppConfig.load(config_path)
        assert reloaded.recent_projects == ["/proj/b"]

    def test_roundtrip_preserves_all_fields(self, tmp_path):
        config_path = tmp_path / "config.json"
        cfg = AppConfig(
            recent_projects=["/x"],
            last_dataset_dir="/data",
            window_geometry={"x": 1, "y": 2, "width": 800, "height": 600},
            panel_splitter_sizes={"dataset": [120, 220]},
            detection_threshold_override=0.83,
            heatmap_opacity=0.25,
            show_heatmap=False,
            show_regions=False,
            show_boxes=True,
        )
        cfg.save(config_path)
        loaded = AppConfig.load(config_path)
        assert loaded.last_dataset_dir == "/data"
        assert loaded.window_geometry == {"x": 1, "y": 2, "width": 800, "height": 600}
        assert loaded.panel_splitter_sizes == {"dataset": [120, 220]}
        assert loaded.detection_threshold_override == 0.83
        assert loaded.heatmap_opacity == 0.25
        assert loaded.show_heatmap is False
        assert loaded.show_regions is False
        assert loaded.show_boxes is True


class TestConfigSanitization:
    """A hand-edited or partially corrupted config must never crash startup."""

    def test_invalid_types_fall_back_to_defaults(self):
        cfg = AppConfig.from_dict({
            "recent_projects": "not a list",
            "window_geometry": {"x": "abc", "width": 900},
            "panel_splitter_sizes": ["not a dict"],
            "detection_threshold_override": "high",
            "heatmap_opacity": "opaque",
            "show_heatmap": "yes",
        })
        assert cfg.recent_projects == []
        assert cfg.window_geometry["x"] == 100
        assert cfg.window_geometry["width"] == 900
        assert cfg.panel_splitter_sizes == {}
        assert cfg.detection_threshold_override is None
        assert cfg.heatmap_opacity == 0.55
        assert cfg.show_heatmap is True

    def test_heatmap_opacity_is_clamped(self):
        cfg = AppConfig.from_dict({"heatmap_opacity": 5.0})
        assert cfg.heatmap_opacity == 1.0
        cfg = AppConfig.from_dict({"heatmap_opacity": -2.0})
        assert cfg.heatmap_opacity == 0.0

    def test_bool_is_not_treated_as_number(self):
        # `True` is an int in Python — a threshold of `True` must not become 1.0.
        cfg = AppConfig.from_dict({"detection_threshold_override": True})
        assert cfg.detection_threshold_override is None

    def test_legacy_file_without_new_keys(self, tmp_path):
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps({"recent_projects": []}), encoding="utf-8")
        cfg = AppConfig.load(config_path)
        assert cfg.recent_projects == []
        assert cfg.panel_splitter_sizes == {}


class TestConfigRecovery:
    """A damaged config file must not take the user's settings with it."""

    def test_a_corrupt_file_is_recovered_from_the_backup(self, tmp_path):
        config_path = tmp_path / "config.json"

        good = AppConfig(recent_projects=["/proj/keepme"])
        good.save(config_path)

        # The file gets truncated — a crash during a write.
        config_path.write_text('{"recent_projects": ["/proj/keepme"], "window_geo', encoding="utf-8")

        loaded = AppConfig.load(config_path)
        assert loaded.recent_projects == ["/proj/keepme"]

    def test_a_backup_is_kept_on_every_save(self, tmp_path):
        config_path = tmp_path / "config.json"

        AppConfig(recent_projects=["/proj/first"]).save(config_path)
        AppConfig(recent_projects=["/proj/second"]).save(config_path)

        backup = tmp_path / ("config.json.bak")
        assert backup.exists()
        data = json.loads(backup.read_text(encoding="utf-8"))
        assert data["recent_projects"] == ["/proj/second"]

    def test_the_backup_mirrors_the_current_config(self, tmp_path):
        config_path = tmp_path / "config.json"
        AppConfig(recent_projects=["/proj/only"]).save(config_path)

        backup = tmp_path / ("config.json.bak")
        data = json.loads(backup.read_text(encoding="utf-8"))
        assert data["recent_projects"] == ["/proj/only"]

    def test_a_missing_file_with_a_backup_still_loads(self, tmp_path):
        config_path = tmp_path / "config.json"
        AppConfig(recent_projects=["/proj/keepme"]).save(config_path)
        config_path.unlink()

        loaded = AppConfig.load(config_path)
        assert loaded.recent_projects == ["/proj/keepme"]

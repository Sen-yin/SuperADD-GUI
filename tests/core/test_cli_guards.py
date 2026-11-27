"""Tests for the CLI-side guards.

The CLI (``tracks/industrial``) reads the same ``config.json`` as the GUI.
It has its own validation, because the CLI is also run on servers where a
mistyped layer index would waste a long training run.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CLI_SRC = ROOT / "tracks" / "industrial" / "src"

if str(CLI_SRC) not in sys.path:
    sys.path.insert(0, str(CLI_SRC))


@pytest.fixture
def validate_config():
    """The CLI's config validator."""
    from industrial.train import validate_config

    return validate_config


class TestCliConfigValidation:
    def test_a_good_config_passes(self, validate_config):
        config = {"backbone": "dinov3_vith16plus", "layers": [7, 15, 23, 31]}
        assert validate_config(config) == []

    def test_a_layer_past_the_end_is_reported(self, validate_config):
        config = {"backbone": "dinov3_vitb16", "layers": [7, 15, 23, 31]}
        problems = validate_config(config)
        assert problems
        assert "特征层" in problems[0]

    def test_an_unknown_backbone_is_reported(self, validate_config):
        config = {"backbone": "dinov3_vitb16plus", "layers": [7]}
        problems = validate_config(config)
        assert problems
        assert "骨干网络" in problems[0]

    def test_the_shipped_config_is_valid(self, validate_config):
        import json

        config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        assert validate_config(config) == []

    def test_every_backbone_in_the_catalog_is_known_to_the_cli(self, validate_config):
        from src.core.backbones import BACKBONES as CATALOG

        for spec in CATALOG:
            config = {"backbone": spec.key, "layers": [0]}
            assert validate_config(config) == [], f"{spec.key} is unknown to the CLI"


class TestWeightPath:
    def test_a_missing_weight_file_says_which_one(self, tmp_path, monkeypatch):
        """The old code raised a bare ``IndexError`` from a glob."""
        from industrial import paths

        monkeypatch.setattr(paths, "get_dir", lambda key: tmp_path)

        with pytest.raises(FileNotFoundError) as excinfo:
            paths.get_weights_path("dinov3_vitb16")

        message = str(excinfo.value)
        assert "dinov3_vitb16" in message
        assert str(tmp_path) in message

    def test_an_existing_weight_file_is_found(self, tmp_path, monkeypatch):
        from industrial import paths

        monkeypatch.setattr(paths, "get_dir", lambda key: tmp_path)
        target = tmp_path / "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
        target.write_bytes(b"fake")

        assert paths.get_weights_path("dinov3_vitb16") == target

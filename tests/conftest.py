"""Shared test fixtures."""
import shutil
from pathlib import Path

import pytest
from PIL import Image


@pytest.fixture(scope="session")
def qapp():
    """Provide a QApplication instance for the entire test session."""
    from PyQt5.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


@pytest.fixture
def make_image(tmp_path):
    """Factory: write a solid-color RGB image of the given size.

    Args:
        path: Destination file path.
        size: ``(width, height)`` in pixels.
        color: RGB tuple.
    """
    def _make(path, size=(1024, 1024), color=(120, 120, 120)):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", size, color).save(p)
        return p

    return _make


@pytest.fixture
def dataset_dir(tmp_path, make_image):
    """Build a MVTec-style dataset: ``train/good`` + ``test_private``.

    Returns:
        ``(root, train_images, heldout_images)``.
    """
    root = tmp_path / "dataset"
    train = root / "train" / "good"
    heldout = root / "test_private"

    train_images = [
        make_image(train / f"s{i:03d}.png", color=(100 + i, 110, 120))
        for i in range(3)
    ]
    heldout_images = [
        make_image(heldout / f"t{i:03d}.png", color=(200, 30, 30))
        for i in range(2)
    ]
    return root, train_images, heldout_images


@pytest.fixture
def flat_dataset_dir(tmp_path, make_image):
    """Build a flat folder of images (no subdirectories)."""
    root = tmp_path / "flat"
    images = [
        make_image(root / f"img{i:03d}.png", color=(90, 90, 90))
        for i in range(3)
    ]
    return root, images


@pytest.fixture
def project_dir(tmp_path):
    """Create an empty project directory."""
    p = tmp_path / "project"
    p.mkdir()
    return p


@pytest.fixture
def cleanup_dir():
    """Factory: register a directory for removal after the test."""
    created = []

    def _register(path):
        created.append(Path(path))
        return Path(path)

    yield _register

    for path in created:
        shutil.rmtree(path, ignore_errors=True)

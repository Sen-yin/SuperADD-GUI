"""Tests for the image helpers."""
import numpy as np

from src.core.dataset import MIN_SIDE
from src.utils.image import (
    image_size,
    is_processable,
    load_for_inference,
    load_rgb,
    load_tensor,
    resize_to,
)


class TestLoad:
    def test_load_rgb_returns_an_rgb_array(self, tmp_path, make_image):
        path = make_image(tmp_path / "a.png", size=(64, 48), color=(10, 20, 30))
        array = load_rgb(path)
        assert array.shape == (48, 64, 3)
        assert array.dtype == np.uint8
        assert tuple(array[0, 0]) == (10, 20, 30)

    def test_load_tensor_returns_chw_in_unit_range(self, tmp_path, make_image):
        path = make_image(tmp_path / "a.png", size=(64, 48), color=(255, 255, 255))
        tensor = load_tensor(path)
        assert tensor.shape == (3, 48, 64)
        assert float(tensor.min()) >= 0.0
        assert float(tensor.max()) <= 1.0

    def test_load_for_inference_returns_all_three(self, tmp_path, make_image):
        path = make_image(tmp_path / "a.png", size=(64, 48))
        tensor, rgb, size = load_for_inference(path)
        assert tensor.shape == (3, 48, 64)
        assert rgb.shape == (48, 64, 3)
        assert size == (64, 48)


class TestImageSize:
    def test_reports_width_and_height(self, tmp_path, make_image):
        path = make_image(tmp_path / "a.png", size=(200, 100))
        assert image_size(path) == (200, 100)


class TestIsProcessable:
    def test_large_image_is_processable(self, tmp_path, make_image):
        path = make_image(tmp_path / "a.png", size=(1024, 1024))
        assert is_processable(path, MIN_SIDE) is True

    def test_small_image_is_not_processable(self, tmp_path, make_image):
        path = make_image(tmp_path / "a.png", size=(320, 320))
        assert is_processable(path, MIN_SIDE) is False

    def test_unreadable_image_is_not_processable(self, tmp_path):
        path = tmp_path / "broken.png"
        path.write_text("not an image", encoding="utf-8")
        assert is_processable(path, MIN_SIDE) is False

    def test_min_side_is_640(self):
        assert MIN_SIDE == 640


class TestResizeTo:
    def test_resizes_to_the_requested_size(self):
        array = np.zeros((100, 200, 3), dtype=np.uint8)
        out = resize_to(array, (50, 25))
        assert out.shape == (25, 50, 3)

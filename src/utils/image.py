"""Image helpers — Qt-free.

Loading, decoding and array conversion for the detection pipeline. The UI
renders with Qt, but the engine works on plain NumPy arrays and PyTorch
tensors, so all image I/O lives here in the shared utility layer.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

logger = logging.getLogger(__name__)


def load_rgb(path: Path | str) -> np.ndarray:
    """Load an image as an RGB ``uint8`` array."""
    with Image.open(path) as img:
        return np.array(img.convert("RGB"))


def load_tensor(path: Path | str) -> torch.Tensor:
    """Load an image as a CHW float tensor in ``[0, 1]``.

    This is the convention ``torchvision.transforms.ToTensor`` produces and
    the format SuperADD's model expects.
    """
    with Image.open(path) as img:
        return transforms.ToTensor()(img.convert("RGB"))


def load_for_inference(
    path: Path | str,
) -> tuple[torch.Tensor, np.ndarray, tuple[int, int]]:
    """Load one image for inference.

    Returns:
        ``(tensor, rgb_array, (width, height))`` — the tensor for the model,
        the original RGB array for overlay rendering, and the image size.
    """
    rgb = load_rgb(path)
    tensor = transforms.ToTensor()(Image.fromarray(rgb))
    return tensor, rgb, (rgb.shape[1], rgb.shape[0])


def image_size(path: Path | str) -> tuple[int, int]:
    """Return ``(width, height)`` without decoding the full pixel buffer."""
    with Image.open(path) as img:
        return img.size


def is_processable(path: Path | str, min_side: int) -> bool:
    """Whether the image is readable and large enough for SuperADD.

    Args:
        path: The image to check.
        min_side: Minimum required width and height in source pixels.
    """
    try:
        width, height = image_size(path)
    except Exception as exc:  # noqa: BLE001 - any decode failure disqualifies
        logger.debug("Unreadable image %s: %s", path, exc)
        return False
    return width >= min_side and height >= min_side


def to_uint8(array: np.ndarray) -> np.ndarray:
    """Clamp a float array into ``uint8`` range."""
    return np.clip(array, 0, 255).astype(np.uint8)


def resize_to(
    array: np.ndarray,
    size: tuple[int, int],
) -> np.ndarray:
    """Resize an RGB array to ``(width, height)`` with bilinear interpolation."""
    with Image.fromarray(to_uint8(array)) as img:
        return np.array(img.resize(size, Image.BILINEAR))

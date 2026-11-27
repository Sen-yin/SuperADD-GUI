"""Cross-cutting utilities for the SuperADD GUI.

Shared helpers that do not belong to any single layer: filesystem access,
image I/O, logging setup and the Qt worker base classes. Everything here is
importable without PyQt5 except :mod:`src.utils.workers`, which is
deliberately isolated so the Qt dependency stays contained.
"""

from src.utils.fs import (
    count_images,
    dir_size,
    ensure_dir,
    human_size,
    iter_images,
    read_json,
    safe_rmtree,
    unique_path,
    write_json,
)
from src.utils.image import (
    image_size,
    is_processable,
    load_for_inference,
    load_rgb,
    load_tensor,
    resize_to,
)

__all__ = [
    "count_images",
    "dir_size",
    "ensure_dir",
    "human_size",
    "image_size",
    "is_processable",
    "iter_images",
    "load_for_inference",
    "load_rgb",
    "load_tensor",
    "read_json",
    "resize_to",
    "safe_rmtree",
    "unique_path",
    "write_json",
]

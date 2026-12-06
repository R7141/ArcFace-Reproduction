"""Internal image helpers shared by the face pipeline modules (Stage C2)."""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["as_rgb_array"]


def as_rgb_array(image: Any) -> np.ndarray:
    """Return a contiguous ``(H, W, 3)`` ``uint8`` RGB array.

    Accepts a PIL image or a numpy array.  Anything else, wrong shapes and
    non-``uint8`` data are rejected explicitly instead of being guessed.
    """

    from PIL import Image

    if isinstance(image, Image.Image):
        array = np.asarray(image.convert("RGB"))
    elif isinstance(image, np.ndarray):
        array = np.asarray(image)
    else:
        raise TypeError(
            "image must be a PIL.Image or a numpy.ndarray, "
            f"got {type(image).__name__}"
        )
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"image must have shape (H, W, 3), got {array.shape}")
    if array.dtype != np.uint8:
        raise ValueError(f"image must be uint8 RGB, got {array.dtype}")
    if array.size == 0:
        raise ValueError("image is empty")
    return np.ascontiguousarray(array)

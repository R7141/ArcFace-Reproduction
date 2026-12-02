"""Image preprocessing frozen by ``docs/model-interface-contract.md`` section 2.2.

Pipeline: RGB -> resize 112x112 -> float [0,1] -> (x - 0.5) / 0.5 -> [-1,1].

The contract deliberately fixes these values because the ArcFace paper does not
specify them; the data pipeline, training, evaluation and demo must all use this
function (or an identical transform).

**Five-point alignment is NOT implemented here.** This module assumes the input
images are already aligned and roughly square (the common CASIA-WebFace
distribution). If a data source is not aligned, this transform only resizes and
must not be described as satisfying the paper's alignment step; see
``docs/data-pipeline.md`` section 8 for the gap and options.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from torch import Tensor
from torchvision import transforms

__all__ = [
    "INPUT_SIZE",
    "MEAN",
    "STD",
    "build_transform",
    "load_rgb_image",
    "preprocess_image",
]

INPUT_SIZE: tuple[int, int] = (112, 112)
MEAN: tuple[float, float, float] = (0.5, 0.5, 0.5)
STD: tuple[float, float, float] = (0.5, 0.5, 0.5)


def build_transform() -> transforms.Compose:
    """Return the frozen deterministic preprocessing transform."""
    return transforms.Compose(
        [
            transforms.Resize(INPUT_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )


def load_rgb_image(path: str | Path) -> Image.Image:
    """Open an image and convert it to RGB (no silent BGR / palette handling)."""
    with Image.open(path) as image:
        return image.convert("RGB")


def preprocess_image(path: str | Path) -> Tensor:
    """Load one image and return a ``[3,112,112]`` float32 tensor in [-1,1]."""
    return build_transform()(load_rgb_image(path))

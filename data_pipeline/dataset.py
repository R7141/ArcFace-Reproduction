"""PyTorch Dataset / DataLoader for CASIA-WebFace (stage 3.1).

The Dataset reads the CSV manifest produced by ``data_pipeline.manifest`` and
applies the frozen preprocessing contract:

    RGB -> resize 112x112 -> float [0,1] -> (x - 0.5) / 0.5

Corrupt files never reach the Dataset (the builder excludes them and records
them in ``corrupt_files.csv``). If a file becomes unreadable later, ``__getitem__``
raises ``ImageLoadError`` with the exact path instead of silently skipping.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from .manifest import DataPipelineError, Record, read_manifest, safe_join
from .preprocessing import build_transform

__all__ = ["CasiaWebFaceDataset", "ImageLoadError", "build_dataloader"]

Transform = Callable[[Image.Image], Tensor]


class ImageLoadError(DataPipelineError):
    """An image referenced by the manifest could not be decoded."""


class CasiaWebFaceDataset(Dataset):
    """Dataset over ``<root>/<identity>/<image>`` via a CSV manifest."""

    def __init__(
        self,
        root: str | Path,
        manifest: str | Path,
        transform: Transform | None = None,
        return_identity: bool = False,
    ) -> None:
        self.root = Path(root)
        if not self.root.is_dir():
            raise DataPipelineError(f"dataset root not found: {self.root}")
        self.records: list[Record] = read_manifest(manifest)
        self.transform = transform or build_transform()
        self.return_identity = return_identity

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        # safe_join rejects absolute/backslash/traversal paths and symlinks that
        # escape the dataset root.
        path = safe_join(self.root, record.relative_path)
        try:
            with Image.open(path) as image:
                rgb = image.convert("RGB")
        except Exception as exc:  # noqa: BLE001 -需要带路径的明确错误
            raise ImageLoadError(f"failed to load image '{path}': {exc}") from exc

        tensor = self.transform(rgb)
        if self.return_identity:
            return tensor, record.label, record.identity
        return tensor, record.label

    @property
    def num_classes(self) -> int:
        """Number of distinct labels present in this manifest."""
        return max(record.label for record in self.records) + 1


def build_dataloader(
    dataset: Dataset,
    *,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = False,
    **kwargs,
) -> DataLoader:
    """Create a DataLoader with validated, explicit defaults.

    ``drop_last`` is explicit on purpose: the training loader (stage 3.2) should
    set it to ``True`` so the final batch is never a single sample (BatchNorm1d
    rejects batch size 1 in train mode). Validation loaders should keep the
    default ``False`` so no evaluation sample is discarded.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}")
    if not isinstance(drop_last, bool):
        raise TypeError(f"drop_last must be a bool, got {type(drop_last).__name__}")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        **kwargs,
    )

"""Unified dataset / DataLoader factory for the two data sources (stage 3.2.1).

``build_training_dataset`` returns ``(dataset, DatasetInfo)`` for either

* ``directory`` -- ``CasiaWebFaceDataset`` + CSV manifest + ``class_to_idx.json``
  (stage 3.1 pipeline / G2 fixes), or
* ``recordio``  -- ``WebFaceRecordDataset`` over ``train.rec/.idx/.lst``.

``build_training_dataloader`` wraps the existing validated
``data_pipeline.dataset.build_dataloader``; it does not reimplement batching.

Both datasets already return ``(tensor[3,112,112] float32, label:int)``; no
extra wrapper layer is added.  ``DatasetInfo`` is a frozen snapshot and wraps
``class_to_idx`` in ``MappingProxyType`` so callers cannot reorder or mutate the
source mapping (RecordIO labels are **never** reassigned here).

This module must not import ``training`` at module import time: ``training``
imports ``data_pipeline.manifest``, and ``data_pipeline.__init__`` imports this
module.  The digest helper is therefore imported lazily.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Mapping

import torch
from torch.utils.data import DataLoader, Dataset

from .dataset import CasiaWebFaceDataset, build_dataloader
from .manifest import (
    DataPipelineError,
    load_class_to_idx,
    validate_manifest,
)
from .preprocessing import INPUT_SIZE, MEAN, STD
from .webface import WebFaceRecordDataset

if TYPE_CHECKING:  # pragma: no cover - typing only
    from training.config import TrainConfig

__all__ = [
    "DatasetInfo",
    "build_training_dataloader",
    "build_training_dataset",
    "build_training_loader",
]


@dataclass(frozen=True)
class DatasetInfo:
    """Immutable metadata shared by both data sources.

    ``class_to_idx`` is wrapped in :class:`MappingProxyType`.  A custom
    ``__reduce__`` keeps the value picklable despite the proxy.
    """

    dataset_type: str
    root: Path
    manifest: Path | None
    num_samples: int
    num_classes: int
    class_to_idx: Mapping[str, int] = field(repr=False)
    mapping_sha256: str
    image_size: int = INPUT_SIZE[0]
    num_channels: int = 3

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "class_to_idx", MappingProxyType(dict(self.class_to_idx))
        )

    def __reduce__(self):  # type: ignore[no-untyped-def]
        # MappingProxyType is not picklable on its own; rebuild through the
        # dataclass constructor (which re-wraps the dict).
        return (
            self.__class__,
            (
                self.dataset_type,
                self.root,
                self.manifest,
                self.num_samples,
                self.num_classes,
                dict(self.class_to_idx),
                self.mapping_sha256,
                self.image_size,
                self.num_channels,
            ),
        )


def _mapping_digest(mapping: Mapping[str, int]) -> str:
    from training.class_mapping import mapping_sha256

    return mapping_sha256(mapping)


def _check_contract(config: "TrainConfig") -> None:
    # The YAML validator and ImageConfig.__post_init__ already enforce this;
    # keep a defensive check for duck-typed/programmatic config objects.
    if config.image.image_size != INPUT_SIZE[0] or config.image.image_size != INPUT_SIZE[1]:
        raise DataPipelineError(
            f"image_size must be {INPUT_SIZE[1]}x{INPUT_SIZE[0]}, "
            f"got {config.image.image_size}"
        )
    if tuple(config.image.mean) != MEAN or tuple(config.image.std) != STD:
        raise DataPipelineError(
            f"image.mean/std must be {list(MEAN)}/{list(STD)}, "
            f"got {list(config.image.mean)}/{list(config.image.std)}"
        )


def _directory_dataset(config: "TrainConfig") -> tuple[Dataset, DatasetInfo]:
    data = config.data
    root = data.dataset_root
    if not root.is_dir():
        raise DataPipelineError(f"dataset root not found: {root}")
    if data.manifest_path is None:
        raise DataPipelineError(
            "data.manifest_path is required when data.dataset_type=directory"
        )
    manifest = data.manifest_path
    if not manifest.is_file():
        raise DataPipelineError(f"manifest not found: {manifest}")

    mapping_path = manifest.parent / "class_to_idx.json"
    if not mapping_path.is_file():
        raise DataPipelineError(
            f"class mapping not found: {mapping_path}; expected it next to "
            f"the manifest {manifest}"
        )
    mapping = load_class_to_idx(mapping_path)
    # Validate headers/labels/identities without stat-ing every image: the
    # Dataset reports missing files per index, and full image checks belong to
    # scripts/inspect_casia_manifest.py.
    num_samples = validate_manifest(manifest, root, mapping, check_files=False)
    dataset = CasiaWebFaceDataset(root, manifest)

    info = DatasetInfo(
        dataset_type="directory",
        root=root,
        manifest=manifest,
        num_samples=num_samples,
        num_classes=len(mapping),
        class_to_idx=mapping,
        mapping_sha256=_mapping_digest(mapping),
        image_size=config.image.image_size,
        num_channels=3,
    )
    return dataset, info


def _recordio_dataset(config: "TrainConfig") -> tuple[Dataset, DatasetInfo]:
    data = config.data
    root = data.dataset_root
    if not root.is_dir():
        raise DataPipelineError(f"dataset root not found: {root}")

    rec_path = data.rec_path or (root / "train.rec")
    idx_path = data.idx_path or (root / "train.idx")
    lst_path = data.train_list_path or (root / "train.lst")
    for path in (rec_path, idx_path, lst_path):
        if not path.is_file():
            raise DataPipelineError(f"dataset file not found: {path}")

    dataset = WebFaceRecordDataset(
        root,
        rec_path=rec_path,
        idx_path=idx_path,
        lst_path=lst_path,
    )
    mapping = dict(dataset.class_to_idx)  # source order, never re-sorted
    info = DatasetInfo(
        dataset_type="recordio",
        root=root,
        manifest=None,
        num_samples=len(dataset),
        num_classes=len(mapping),
        class_to_idx=mapping,
        mapping_sha256=_mapping_digest(mapping),
        image_size=config.image.image_size,
        num_channels=3,
    )
    return dataset, info


def build_training_dataset(config: "TrainConfig") -> tuple[Dataset, DatasetInfo]:
    """Build the configured dataset and its immutable :class:`DatasetInfo`."""

    _check_contract(config)
    data = config.data
    if data.dataset_type == "directory":
        dataset, info = _directory_dataset(config)
    elif data.dataset_type == "recordio":
        dataset, info = _recordio_dataset(config)
    else:  # pragma: no cover - TrainConfig validation normally catches this
        raise DataPipelineError(
            f"unknown dataset_type {data.dataset_type!r}; "
            "expected 'directory' or 'recordio'"
        )

    expected = config.model.num_classes
    if expected is not None and expected != info.num_classes:
        raise DataPipelineError(
            f"model.num_classes={expected} does not match the dataset's "
            f"{info.num_classes} classes"
        )
    return dataset, info


def _seed_worker(_worker_id: int) -> None:
    """Seed ``random`` / NumPy / PyTorch inside each worker (module level)."""

    import numpy as np

    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _resolve_pin_memory(config: "TrainConfig") -> bool:
    if config.data.pin_memory is not None:
        return config.data.pin_memory
    return bool(torch.cuda.is_available())


def build_training_dataloader(
    dataset: Dataset,
    config: "TrainConfig",
    *,
    shuffle: bool = True,
) -> DataLoader:
    """Build the training DataLoader with explicit, validated parameters.

    ``persistent_workers`` is only enabled for ``num_workers > 0`` (the YAML
    validator enforces the same rule).  ``pin_memory: null`` is resolved here,
    at build time, from ``torch.cuda.is_available()``.
    """

    data = config.data
    if data.persistent_workers and data.num_workers == 0:
        # DataConfig.__post_init__ normally catches this; keep the factory
        # defensive for duck-typed configs instead of silently downgrading.
        raise ValueError(
            "data.persistent_workers=true requires data.num_workers > 0"
        )
    options: dict = {}
    if data.num_workers > 0:
        options["persistent_workers"] = data.persistent_workers
        options["prefetch_factor"] = 2
    else:
        options["persistent_workers"] = False

    return build_dataloader(
        dataset,
        batch_size=data.batch_size,
        shuffle=shuffle,
        num_workers=data.num_workers,
        pin_memory=_resolve_pin_memory(config),
        drop_last=data.drop_last,
        generator=torch.Generator().manual_seed(config.runtime.seed),
        worker_init_fn=_seed_worker,
        **options,
    )


def build_training_loader(config: "TrainConfig") -> tuple[DataLoader, DatasetInfo]:
    """Convenience: dataset + info + loader in one call."""

    dataset, info = build_training_dataset(config)
    return build_training_dataloader(dataset, config), info

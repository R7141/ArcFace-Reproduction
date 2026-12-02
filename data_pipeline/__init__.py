"""CASIA-WebFace data pipeline (stage 3.1).

This package turns a raw ``CASIA-WebFace`` directory tree into auditable
artifacts and a PyTorch ``Dataset``:

* stable ``class_to_idx.json`` (identities sorted, contiguous labels);
* ``casia_train.csv`` / optional ``casia_val.csv`` manifests;
* ``corrupt_files.csv`` and ``inventory.json`` for auditing;
* ``CasiaWebFaceDataset`` + ``build_dataloader`` using the frozen
  preprocessing contract (RGB, 112x112, /255, mean=std=0.5).

No dataset is downloaded or committed by this package.
"""

from .dataset import CasiaWebFaceDataset, ImageLoadError, build_dataloader
from .manifest import (
    BuildResult,
    DataPipelineError,
    DatasetScanError,
    ManifestError,
    Record,
    build_class_to_idx,
    build_manifest,
    file_sha256,
    load_class_to_idx,
    read_manifest,
    scan_dataset,
    split_by_image,
    validate_manifest,
    write_class_to_idx,
    write_manifest,
)
from .preprocessing import INPUT_SIZE, MEAN, STD, build_transform, preprocess_image

__all__ = [
    "CasiaWebFaceDataset",
    "ImageLoadError",
    "build_dataloader",
    "BuildResult",
    "DataPipelineError",
    "DatasetScanError",
    "ManifestError",
    "Record",
    "build_class_to_idx",
    "build_manifest",
    "file_sha256",
    "load_class_to_idx",
    "read_manifest",
    "scan_dataset",
    "split_by_image",
    "validate_manifest",
    "write_class_to_idx",
    "write_manifest",
    "INPUT_SIZE",
    "MEAN",
    "STD",
    "build_transform",
    "preprocess_image",
]

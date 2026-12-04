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
from .integrity import (
    RecordBundleReport,
    VerificationReport,
    inspect_record_bundle,
    inspect_verification_bins,
)
from .inspection import (
    InspectionReport,
    SampleCheck,
    check_sample_images,
    format_failures,
    format_sample_range,
    format_sample_summary,
    inspect_manifest,
    sample_records,
    summarize_records,
)
from .manifest import (
    BuildResult,
    DataPipelineError,
    DatasetScanError,
    ManifestError,
    MappingConflictError,
    Record,
    build_class_to_idx,
    build_manifest,
    file_sha256,
    load_class_to_idx,
    read_manifest,
    safe_join,
    scan_dataset,
    split_by_image,
    validate_manifest,
    write_class_to_idx,
    write_manifest,
)
from .preprocessing import INPUT_SIZE, MEAN, STD, build_transform, preprocess_image
from .recordio import (
    NotAnImageRecord,
    RecordHeader,
    RecordIOError,
    RecordIOReader,
    read_index,
)
from .train_list import (
    LstEntry,
    LstError,
    annotated_entries,
    build_class_mapping,
    check_label_consistency,
    read_train_lst,
)
from .verification import (
    SIX_BINS,
    VerificationError,
    VerificationPairDataset,
    VerificationSet,
    decode_face,
    load_verification_set,
)
from .webface import ImageShapeError, WebFaceAlignmentError, WebFaceRecordDataset
from .factory import (
    DatasetInfo,
    build_training_dataloader,
    build_training_dataset,
    build_training_loader,
)

__all__ = [
    "CasiaWebFaceDataset",
    "ImageLoadError",
    "build_dataloader",
    "BuildResult",
    "DataPipelineError",
    "DatasetScanError",
    "ManifestError",
    "MappingConflictError",
    "Record",
    "build_class_to_idx",
    "build_manifest",
    "file_sha256",
    "load_class_to_idx",
    "read_manifest",
    "safe_join",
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
    # RecordIO adapter (InsightFace faces_webface_112x112 bundle)
    "RecordIOReader",
    "RecordHeader",
    "RecordIOError",
    "NotAnImageRecord",
    "read_index",
    "LstEntry",
    "LstError",
    "read_train_lst",
    "annotated_entries",
    "build_class_mapping",
    "check_label_consistency",
    "WebFaceRecordDataset",
    "WebFaceAlignmentError",
    "ImageShapeError",
    "VerificationSet",
    "VerificationPairDataset",
    "VerificationError",
    "load_verification_set",
    "decode_face",
    "SIX_BINS",
    "RecordBundleReport",
    "VerificationReport",
    "inspect_record_bundle",
    "inspect_verification_bins",
    # Unified training dataset / DataLoader factory (stage 3.2.1)
    "DatasetInfo",
    "build_training_dataset",
    "build_training_dataloader",
    "build_training_loader",
    # Directory-pipeline inspection (stage 3.1 G2)
    "InspectionReport",
    "SampleCheck",
    "check_sample_images",
    "format_failures",
    "format_sample_range",
    "format_sample_summary",
    "inspect_manifest",
    "sample_records",
    "summarize_records",
]

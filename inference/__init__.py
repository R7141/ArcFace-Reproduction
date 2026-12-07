"""ArcFace inference service and local feature store (Stage C3)."""

from .exceptions import (
    CheckpointLoadError,
    DeviceUnavailableError,
    EmbeddingValidationError,
    InferenceError,
    ModelContractError,
)
from .recognizer import (
    EMBEDDING_DIM,
    EXTRACTOR_VERSION,
    NORM_TOLERANCE,
    CheckpointMeta,
    FaceRecognizer,
    RecognitionResult,
)

__all__ = [
    "EMBEDDING_DIM",
    "EXTRACTOR_VERSION",
    "NORM_TOLERANCE",
    "CheckpointLoadError",
    "CheckpointMeta",
    "DeviceUnavailableError",
    "EmbeddingValidationError",
    "FaceRecognizer",
    "InferenceError",
    "ModelContractError",
    "RecognitionResult",
]

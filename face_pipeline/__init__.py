"""Face detection and five-point alignment for the ArcFace inference entry point.

Stage C2 only prepares a 112x112 RGB face crop.  It does not load an ArcFace
checkpoint, extract embeddings, build an identity gallery or run a GUI.
"""

from .aligner import (
    ARCFACE_112_TEMPLATE,
    align_face,
    align_face_pil,
    estimate_similarity_transform,
    validate_landmarks,
)
from .detector import FaceDetection, SCRFDDetector
from .exceptions import (
    FacePipelineError,
    InvalidDetectionError,
    InvalidLandmarksError,
    ModelLoadError,
    MultipleFacesDetectedError,
    NoFaceDetectedError,
)
from .pipeline import FaceAlignmentPipeline, FaceAlignmentResult

__all__ = [
    "ARCFACE_112_TEMPLATE",
    "FaceAlignmentPipeline",
    "FaceAlignmentResult",
    "FaceDetection",
    "FacePipelineError",
    "InvalidDetectionError",
    "InvalidLandmarksError",
    "ModelLoadError",
    "MultipleFacesDetectedError",
    "NoFaceDetectedError",
    "SCRFDDetector",
    "align_face",
    "align_face_pil",
    "estimate_similarity_transform",
    "validate_landmarks",
]

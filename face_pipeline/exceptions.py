"""Face detection and alignment errors (Stage C2)."""

from __future__ import annotations

__all__ = [
    "FacePipelineError",
    "ModelLoadError",
    "NoFaceDetectedError",
    "MultipleFacesDetectedError",
    "InvalidLandmarksError",
    "InvalidDetectionError",
]


class FacePipelineError(RuntimeError):
    """Base class for face-pipeline failures."""


class ModelLoadError(FacePipelineError):
    """The SCRFD detector model is missing, unreadable or incompatible."""


class NoFaceDetectedError(FacePipelineError):
    """No face was detected in the input image."""


class MultipleFacesDetectedError(FacePipelineError):
    """Several faces were detected but a single face was requested."""


class InvalidLandmarksError(FacePipelineError):
    """Five-point landmarks are malformed, non-finite or degenerate."""


class InvalidDetectionError(FacePipelineError):
    """The detector returned an inconsistent or malformed result."""

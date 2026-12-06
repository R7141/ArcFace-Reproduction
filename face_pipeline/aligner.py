"""Five-point similarity alignment for ArcFace 112x112 inputs (Stage C2).

The module is deliberately limited to geometry.  It never loads a model and it
never performs the project's frozen tensor normalisation; callers use the
existing :mod:`data_pipeline.preprocessing` transform after alignment.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from ._image import as_rgb_array
from .exceptions import InvalidLandmarksError

__all__ = [
    "ARCFACE_112_TEMPLATE",
    "align_face",
    "align_face_pil",
    "estimate_similarity_transform",
    "validate_landmarks",
]

#: Standard ArcFace 112x112 five-point template, in RGB image coordinates.
#: Order: left eye, right eye, nose tip, left mouth corner, right mouth corner.
ARCFACE_112_TEMPLATE = np.asarray(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def validate_landmarks(landmarks: np.ndarray | list[list[float]]) -> np.ndarray:
    """Validate and return ``(5, 2)`` float32 landmarks.

    Raises
    ------
    InvalidLandmarksError
        Wrong shape, non-finite values, or all points effectively coincide.
    """

    points = np.asarray(landmarks, dtype=np.float32)
    if points.shape != (5, 2):
        raise InvalidLandmarksError(
            f"landmarks must have shape (5, 2), got {points.shape}"
        )
    if not np.isfinite(points).all():
        raise InvalidLandmarksError("landmarks contain NaN or Inf")
    # Reject a collapsed set of points; a similarity transform would be
    # under-determined and the output would be meaningless.
    span = points.max(axis=0) - points.min(axis=0)
    if float(np.min(span)) <= 1e-3:
        raise InvalidLandmarksError(
            f"landmarks are degenerate (span={span.tolist()})"
        )
    pairwise = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
    if float(pairwise.max()) <= 1e-3:
        raise InvalidLandmarksError("landmarks are all effectively identical")
    return points


def estimate_similarity_transform(
    landmarks: np.ndarray | list[list[float]],
    *,
    template: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate a 2x3 similarity transform from image to ArcFace template.

    Only rotation, uniform scale and translation are allowed.  Reflection is
    rejected, and a degenerate or non-finite matrix raises
    :class:`InvalidLandmarksError`.
    """

    points = validate_landmarks(landmarks)
    target = (
        ARCFACE_112_TEMPLATE if template is None else np.asarray(template, dtype=np.float32)
    )
    if target.shape != (5, 2) or not np.isfinite(target).all():
        raise InvalidLandmarksError(
            f"template must be a finite (5, 2) array, got {target.shape}"
        )

    matrix, _ = cv2.estimateAffinePartial2D(
        points,
        target,
        ransacReprojThreshold=3.0,
        maxIters=2000,
        confidence=0.99,
        refineIters=10,
    )
    if matrix is None or matrix.shape != (2, 3):
        raise InvalidLandmarksError(
            "could not estimate a similarity transform from the landmarks"
        )
    if not np.isfinite(matrix).all():
        raise InvalidLandmarksError("similarity transform contains NaN or Inf")

    determinant = float(matrix[0, 0] * matrix[1, 1] - matrix[0, 1] * matrix[1, 0])
    if determinant <= 0.0:
        raise InvalidLandmarksError(
            "similarity transform has a non-positive determinant (reflection or collapse)"
        )
    scale = float(np.sqrt(determinant))
    if not np.isfinite(scale) or not (1e-6 < scale < 1e6):
        raise InvalidLandmarksError(
            f"similarity transform scale is unreasonable: {scale}"
        )
    return matrix.astype(np.float32)


def align_face(
    image: Image.Image | np.ndarray,
    landmarks: np.ndarray | list[list[float]],
) -> np.ndarray:
    """Warp one RGB image to a 112x112 aligned RGB ``uint8`` array."""

    rgb = as_rgb_array(image)
    matrix = estimate_similarity_transform(landmarks)
    aligned = cv2.warpAffine(
        rgb,
        matrix,
        (112, 112),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    if aligned.shape != (112, 112, 3):
        raise InvalidLandmarksError(
            f"alignment produced unexpected shape {aligned.shape}"
        )
    if aligned.dtype != np.uint8:
        aligned = np.clip(aligned, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(aligned)


def align_face_pil(
    image: Image.Image | np.ndarray,
    landmarks: np.ndarray | list[list[float]],
) -> Image.Image:
    """Convenience wrapper returning a 112x112 PIL RGB image."""

    return Image.fromarray(align_face(image, landmarks), mode="RGB")

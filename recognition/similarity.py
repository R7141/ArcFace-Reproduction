"""Cosine similarity and threshold validation (Stage C4)."""

from __future__ import annotations

import numbers
from typing import Any

import numpy as np

from .exceptions import SimilarityError, ThresholdError

__all__ = [
    "EMBEDDING_DIM",
    "FINITE_CLIP_TOLERANCE",
    "cosine_similarity",
    "validate_threshold",
]

EMBEDDING_DIM = 512

#: Only floating-point round-off at this magnitude may be clamped to [-1, 1].
FINITE_CLIP_TOLERANCE = 1e-9


def _as_vector(value: Any, name: str) -> np.ndarray:
    try:
        vector = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise SimilarityError(
            f"{name} must be a numeric 1-D vector, got {type(value).__name__}"
        ) from exc
    if vector.shape != (EMBEDDING_DIM,):
        raise SimilarityError(
            f"{name} must have shape ({EMBEDDING_DIM},), got {vector.shape}"
        )
    if not np.isfinite(vector).all():
        raise SimilarityError(f"{name} contains NaN or Inf")
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm == 0.0:
        raise SimilarityError(f"{name} is a zero or non-finite vector")
    return vector


def cosine_similarity(left: Any, right: Any) -> float:
    """Return the cosine similarity between two 512-D vectors.

    Inputs do not need to be unit norm; the denominator handles that.  The
    result is a finite Python ``float`` in ``[-1, 1]``.  Only rounding noise
    within :data:`FINITE_CLIP_TOLERANCE` is clamped; a large out-of-range value
    raises :class:`SimilarityError` instead of being silently hidden.
    """

    left_vector = _as_vector(left, "left")
    right_vector = _as_vector(right, "right")
    denominator = float(np.linalg.norm(left_vector) * np.linalg.norm(right_vector))
    if denominator == 0.0:
        raise SimilarityError("cosine similarity denominator is zero")
    similarity = float(np.dot(left_vector, right_vector) / denominator)
    if not np.isfinite(similarity):
        raise SimilarityError("cosine similarity is not finite")

    if similarity > 1.0:
        if similarity - 1.0 <= FINITE_CLIP_TOLERANCE:
            similarity = 1.0
        else:
            raise SimilarityError(
                f"cosine similarity {similarity!r} exceeds 1 beyond rounding tolerance"
            )
    elif similarity < -1.0:
        if -1.0 - similarity <= FINITE_CLIP_TOLERANCE:
            similarity = -1.0
        else:
            raise SimilarityError(
                f"cosine similarity {similarity!r} is below -1 beyond rounding tolerance"
            )
    return similarity


def validate_threshold(value: Any) -> float:
    """Validate a caller-supplied cosine threshold in ``[-1, 1]``."""

    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ThresholdError(
            f"threshold must be a real number, got {type(value).__name__}"
        )
    number = float(value)
    if not np.isfinite(number):
        raise ThresholdError(f"threshold must be finite, got {number!r}")
    if number < -1.0 or number > 1.0:
        raise ThresholdError(f"threshold must be in [-1, 1], got {number!r}")
    return number

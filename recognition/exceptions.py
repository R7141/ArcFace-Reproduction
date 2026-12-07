"""Recognition-layer errors for 1:1 verification and 1:N search (Stage C4)."""

from __future__ import annotations

__all__ = [
    "RecognitionError",
    "SimilarityError",
    "ThresholdError",
    "CompatibilityError",
    "SearchError",
]


class RecognitionError(RuntimeError):
    """Base class for C4 verification / search failures."""


class SimilarityError(RecognitionError, ValueError):
    """A vector is malformed or a cosine similarity is out of range."""


class ThresholdError(RecognitionError, ValueError):
    """The caller-supplied threshold is not a finite value in [-1, 1]."""


class CompatibilityError(RecognitionError):
    """Checkpoints, extractors or feature metadata are not comparable."""


class SearchError(RecognitionError, ValueError):
    """A search parameter (for example ``top_k``) is invalid."""

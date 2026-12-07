"""1:1 face verification and 1:N identity search (Stage C4)."""

from .exceptions import (
    CompatibilityError,
    RecognitionError,
    SearchError,
    SimilarityError,
    ThresholdError,
)
from .searcher import (
    STATUS_MATCHED,
    STATUS_NO_COMPATIBLE_FEATURES,
    STATUS_UNKNOWN,
    FaceSearcher,
    SearchMatch,
    SearchResult,
    validate_top_k,
)
from .similarity import (
    EMBEDDING_DIM,
    FINITE_CLIP_TOLERANCE,
    cosine_similarity,
    validate_threshold,
)
from .verifier import FaceVerifier, VerificationResult

__all__ = [
    "EMBEDDING_DIM",
    "FINITE_CLIP_TOLERANCE",
    "STATUS_MATCHED",
    "STATUS_NO_COMPATIBLE_FEATURES",
    "STATUS_UNKNOWN",
    "CompatibilityError",
    "FaceSearcher",
    "FaceVerifier",
    "RecognitionError",
    "SearchError",
    "SearchMatch",
    "SearchResult",
    "SimilarityError",
    "ThresholdError",
    "VerificationResult",
    "cosine_similarity",
    "validate_threshold",
    "validate_top_k",
]

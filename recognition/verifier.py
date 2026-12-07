"""1:1 face verification with a caller-supplied threshold (Stage C4)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .compatibility import check_meta_pair
from .similarity import cosine_similarity, validate_threshold

__all__ = ["FaceVerifier", "VerificationResult"]


@dataclass(frozen=True)
class VerificationResult:
    similarity: float
    threshold: float
    is_match: bool
    checkpoint_sha256: str
    checkpoint_format_version: int
    extractor_version: str


class FaceVerifier:
    """Compare two images through one C3 ``FaceRecognizer``.

    The threshold is always supplied by the caller; this class has no
    calibrated default and does not claim one.
    """

    def __init__(self, recognizer: Any) -> None:
        if recognizer is None or not callable(
            getattr(recognizer, "extract_from_image", None)
        ):
            raise TypeError("recognizer must provide extract_from_image()")
        self.recognizer = recognizer

    def verify_images(
        self,
        image_a: Any,
        image_b: Any,
        *,
        threshold: float,
        face_selection: str = "single",
    ) -> VerificationResult:
        threshold_value = validate_threshold(threshold)
        result_a = self.recognizer.extract_from_image(
            image_a, face_selection=face_selection
        )
        result_b = self.recognizer.extract_from_image(
            image_b, face_selection=face_selection
        )
        meta_a = result_a.checkpoint_meta
        meta_b = result_b.checkpoint_meta
        check_meta_pair(meta_a, meta_b)
        similarity = cosine_similarity(result_a.embedding, result_b.embedding)
        return VerificationResult(
            similarity=similarity,
            threshold=threshold_value,
            is_match=similarity >= threshold_value,
            checkpoint_sha256=meta_a.sha256,
            checkpoint_format_version=meta_a.format_version,
            extractor_version=meta_a.extractor_version,
        )

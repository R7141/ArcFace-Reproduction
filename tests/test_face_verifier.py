"""Unit tests for 1:1 face verification (Stage C4)."""

from __future__ import annotations

import unittest

import numpy as np

from face_pipeline import MultipleFacesDetectedError, NoFaceDetectedError
from recognition import (
    CompatibilityError,
    FaceVerifier,
    ThresholdError,
)
from tests.c4_test_helpers import (
    SHA_A,
    SHA_B,
    FakeRecognizer,
    make_meta,
    make_result,
    normalized,
)

FACE_A = "a.jpg"
FACE_B = "b.jpg"


class FaceVerifierTest(unittest.TestCase):
    def _verifier(self, results) -> tuple[FaceVerifier, FakeRecognizer]:
        recognizer = FakeRecognizer(results)
        return FaceVerifier(recognizer=recognizer), recognizer

    def test_identical_embeddings_match(self) -> None:
        vector = normalized()
        verifier, _ = self._verifier(
            {FACE_A: make_result(vector), FACE_B: make_result(vector)}
        )
        result = verifier.verify_images(FACE_A, FACE_B, threshold=0.42)
        self.assertAlmostEqual(result.similarity, 1.0, places=6)
        self.assertEqual(result.threshold, 0.42)
        self.assertTrue(result.is_match)
        self.assertEqual(result.checkpoint_sha256, SHA_A)
        self.assertEqual(result.checkpoint_format_version, 2)
        self.assertEqual(result.extractor_version, "c3-v1")

    def test_opposite_embeddings_do_not_match(self) -> None:
        vector = normalized()
        verifier, _ = self._verifier(
            {FACE_A: make_result(vector), FACE_B: make_result(-vector)}
        )
        result = verifier.verify_images(FACE_A, FACE_B, threshold=0.42)
        self.assertAlmostEqual(result.similarity, -1.0, places=6)
        self.assertFalse(result.is_match)

    def test_threshold_is_inclusive(self) -> None:
        vector = normalized()
        verifier, _ = self._verifier(
            {FACE_A: make_result(vector), FACE_B: make_result(vector)}
        )
        self.assertTrue(verifier.verify_images(FACE_A, FACE_B, threshold=1.0).is_match)
        self.assertTrue(verifier.verify_images(FACE_A, FACE_B, threshold=0.99).is_match)
        self.assertTrue(verifier.verify_images(FACE_A, FACE_B, threshold=0.0).is_match)

    def test_missing_threshold_rejected(self) -> None:
        verifier, _ = self._verifier(
            {FACE_A: make_result(normalized()), FACE_B: make_result(normalized())}
        )
        with self.assertRaises(TypeError):
            verifier.verify_images(FACE_A, FACE_B)  # type: ignore[call-arg]

    def test_invalid_threshold_rejected(self) -> None:
        verifier, _ = self._verifier(
            {FACE_A: make_result(normalized()), FACE_B: make_result(normalized())}
        )
        for value in (None, True, float("nan"), float("inf"), -1.1, 1.1, "0.5"):
            with self.subTest(value=value):
                with self.assertRaises(ThresholdError):
                    verifier.verify_images(FACE_A, FACE_B, threshold=value)

    def test_checkpoint_sha_mismatch_rejected(self) -> None:
        verifier, _ = self._verifier(
            {
                FACE_A: make_result(normalized(), meta=make_meta(sha256=SHA_A)),
                FACE_B: make_result(normalized(), meta=make_meta(sha256=SHA_B)),
            }
        )
        with self.assertRaises(CompatibilityError) as context:
            verifier.verify_images(FACE_A, FACE_B, threshold=0.5)
        self.assertIn("checkpoint_sha256", str(context.exception))

    def test_format_version_mismatch_rejected(self) -> None:
        verifier, _ = self._verifier(
            {
                FACE_A: make_result(normalized(), meta=make_meta(format_version=2)),
                FACE_B: make_result(normalized(), meta=make_meta(format_version=1)),
            }
        )
        with self.assertRaises(CompatibilityError) as context:
            verifier.verify_images(FACE_A, FACE_B, threshold=0.5)
        self.assertIn("checkpoint_format_version", str(context.exception))

    def test_extractor_version_mismatch_rejected(self) -> None:
        verifier, _ = self._verifier(
            {
                FACE_A: make_result(normalized(), meta=make_meta(extractor_version="c3-v1")),
                FACE_B: make_result(normalized(), meta=make_meta(extractor_version="c3-v2")),
            }
        )
        with self.assertRaises(CompatibilityError) as context:
            verifier.verify_images(FACE_A, FACE_B, threshold=0.5)
        self.assertIn("extractor_version", str(context.exception))

    def test_embedding_contract_mismatch_rejected(self) -> None:
        verifier, _ = self._verifier(
            {
                FACE_A: make_result(normalized(), meta=make_meta(embedding_dim=256)),
                FACE_B: make_result(normalized(), meta=make_meta()),
            }
        )
        with self.assertRaises(CompatibilityError):
            verifier.verify_images(FACE_A, FACE_B, threshold=0.5)

    def test_no_face_and_multiple_faces_propagate(self) -> None:
        verifier, _ = self._verifier(
            {FACE_A: NoFaceDetectedError("no face"), FACE_B: make_result(normalized())}
        )
        with self.assertRaises(NoFaceDetectedError):
            verifier.verify_images(FACE_A, FACE_B, threshold=0.5)

        verifier, _ = self._verifier(
            {
                FACE_A: make_result(normalized()),
                FACE_B: MultipleFacesDetectedError("multiple"),
            }
        )
        with self.assertRaises(MultipleFacesDetectedError):
            verifier.verify_images(FACE_A, FACE_B, threshold=0.5)

    def test_bad_image_error_propagates(self) -> None:
        verifier, _ = self._verifier(
            {FACE_A: TypeError("bad image"), FACE_B: make_result(normalized())}
        )
        with self.assertRaises(TypeError):
            verifier.verify_images(FACE_A, FACE_B, threshold=0.5)

    def test_uses_same_recognizer_for_both_images(self) -> None:
        vector = normalized()
        verifier, recognizer = self._verifier(
            {FACE_A: make_result(vector), FACE_B: make_result(vector)}
        )
        verifier.verify_images(FACE_A, FACE_B, threshold=0.5)
        self.assertEqual([call[0] for call in recognizer.calls], [FACE_A, FACE_B])

    def test_face_selection_is_forwarded(self) -> None:
        vector = normalized()
        verifier, recognizer = self._verifier(
            {FACE_A: make_result(vector), FACE_B: make_result(vector)}
        )
        verifier.verify_images(
            FACE_A, FACE_B, threshold=0.5, face_selection="largest"
        )
        self.assertEqual([call[1] for call in recognizer.calls], ["largest", "largest"])

    def test_non_unit_embeddings_are_still_compared_by_cosine(self) -> None:
        vector = normalized()
        verifier, _ = self._verifier(
            {
                FACE_A: make_result(vector * 3.0),
                FACE_B: make_result(vector * 0.5),
            }
        )
        result = verifier.verify_images(FACE_A, FACE_B, threshold=0.99)
        self.assertAlmostEqual(result.similarity, 1.0, places=6)
        self.assertTrue(result.is_match)


if __name__ == "__main__":
    unittest.main()

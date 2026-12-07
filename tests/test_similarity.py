"""Unit tests for cosine similarity and threshold validation (Stage C4)."""

from __future__ import annotations

import math
import unittest

import numpy as np

from recognition import (
    SimilarityError,
    ThresholdError,
    cosine_similarity,
    validate_threshold,
)
from tests.c4_test_helpers import basis, normalized


class CosineSimilarityTest(unittest.TestCase):
    def test_identical_vectors(self) -> None:
        vector = normalized()
        self.assertAlmostEqual(cosine_similarity(vector, vector), 1.0, places=7)

    def test_opposite_vectors(self) -> None:
        vector = normalized()
        self.assertAlmostEqual(cosine_similarity(vector, -vector), -1.0, places=7)

    def test_orthogonal_vectors(self) -> None:
        self.assertAlmostEqual(cosine_similarity(basis(0), basis(1)), 0.0, places=7)

    def test_non_unit_vectors(self) -> None:
        self.assertAlmostEqual(
            cosine_similarity(basis(0) * 5.0, basis(0) * 0.25), 1.0, places=7
        )
        self.assertAlmostEqual(
            cosine_similarity(basis(0) * 5.0, basis(1) * 3.0), 0.0, places=7
        )

    def test_result_is_float_and_in_range(self) -> None:
        rng = np.random.default_rng(7)
        for _ in range(20):
            left = rng.normal(size=512).astype(np.float32)
            right = rng.normal(size=512).astype(np.float32)
            value = cosine_similarity(left, right)
            self.assertIsInstance(value, float)
            self.assertTrue(math.isfinite(value))
            self.assertGreaterEqual(value, -1.0)
            self.assertLessEqual(value, 1.0)

    def test_does_not_use_euclidean_distance(self) -> None:
        # Orthogonal unit vectors have cosine 0; L2 distance would be sqrt(2).
        self.assertAlmostEqual(cosine_similarity(basis(0), basis(1)), 0.0, places=7)
        self.assertAlmostEqual(cosine_similarity(basis(0), basis(0)), 1.0, places=7)

    def test_wrong_shape_rejected(self) -> None:
        for bad in (np.zeros(511), np.zeros(513), np.zeros((512, 1))):
            with self.subTest(shape=bad.shape):
                with self.assertRaises(SimilarityError):
                    cosine_similarity(bad, normalized())

    def test_zero_vector_rejected(self) -> None:
        with self.assertRaises(SimilarityError):
            cosine_similarity(np.zeros(512), normalized())
        with self.assertRaises(SimilarityError):
            cosine_similarity(normalized(), np.zeros(512))

    def test_nan_and_inf_rejected(self) -> None:
        for bad_value in (np.nan, np.inf, -np.inf):
            left = normalized()
            left[0] = bad_value
            with self.subTest(value=bad_value):
                with self.assertRaises(SimilarityError):
                    cosine_similarity(left, normalized())

    def test_non_numeric_rejected(self) -> None:
        with self.assertRaises(SimilarityError):
            cosine_similarity(["x"] * 512, normalized())  # type: ignore[list-item]
        with self.assertRaises(SimilarityError):
            cosine_similarity(None, normalized())  # type: ignore[arg-type]


class ThresholdValidationTest(unittest.TestCase):
    def test_valid_thresholds(self) -> None:
        for value in (-1, -0.5, 0, 0.42, 1, np.float32(0.5)):
            with self.subTest(value=value):
                self.assertIsInstance(validate_threshold(value), float)

    def test_invalid_thresholds(self) -> None:
        for value in (None, True, False, float("nan"), float("inf"), -1.1, 1.1, "0.5"):
            with self.subTest(value=value):
                with self.assertRaises(ThresholdError):
                    validate_threshold(value)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for five-point similarity alignment (Stage C2)."""

from __future__ import annotations

import unittest
from unittest import mock

import cv2
import numpy as np
from PIL import Image

from face_pipeline.aligner import (
    ARCFACE_112_TEMPLATE,
    align_face,
    align_face_pil,
    estimate_similarity_transform,
    validate_landmarks,
)
from face_pipeline.exceptions import InvalidLandmarksError


def _similarity_points(scale: float = 1.7, angle_deg: float = 12.0) -> np.ndarray:
    angle = np.deg2rad(angle_deg)
    rotation = np.asarray(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]],
        dtype=np.float32,
    )
    return (ARCFACE_112_TEMPLATE @ rotation.T) * scale + np.asarray(
        [40.0, 30.0], dtype=np.float32
    )


class AlignerTest(unittest.TestCase):
    def test_template_landmarks_align_to_112_rgb(self) -> None:
        image = np.full((256, 256, 3), 180, dtype=np.uint8)
        image[:, :, 0] = 240
        aligned = align_face(image, ARCFACE_112_TEMPLATE)
        self.assertEqual(aligned.shape, (112, 112, 3))
        self.assertEqual(aligned.dtype, np.uint8)
        self.assertGreater(int(aligned[:, :, 0].mean()), 200)
        self.assertLess(int(aligned[:, :, 1].mean()), 200)

    def test_pil_input_and_pil_output(self) -> None:
        image = Image.new("RGB", (256, 256), (255, 0, 0))
        aligned = align_face_pil(image, ARCFACE_112_TEMPLATE)
        self.assertIsInstance(aligned, Image.Image)
        self.assertEqual(aligned.mode, "RGB")
        self.assertEqual(aligned.size, (112, 112))
        array = np.asarray(aligned)
        self.assertGreater(int(array[:, :, 0].mean()), 200)
        self.assertLess(int(array[:, :, 1].mean()), 50)

    def test_similarity_transform_maps_points_back_to_template(self) -> None:
        source = _similarity_points()
        matrix = estimate_similarity_transform(source)
        mapped = (source @ matrix[:, :2].T) + matrix[:, 2]
        np.testing.assert_allclose(mapped, ARCFACE_112_TEMPLATE, atol=2e-3)

    def test_translation_rotation_scale_are_recovered(self) -> None:
        source = _similarity_points(scale=1.4, angle_deg=-8.0)
        matrix = estimate_similarity_transform(source)
        linear = matrix[:, :2]
        determinant = float(np.linalg.det(linear))
        self.assertGreater(determinant, 0.0)
        self.assertAlmostEqual(float(np.sqrt(determinant)), 1.0 / 1.4, places=4)

    def test_wrong_landmark_shape_rejected(self) -> None:
        with self.assertRaises(InvalidLandmarksError):
            validate_landmarks(np.zeros((4, 2), dtype=np.float32))

    def test_nan_and_inf_rejected(self) -> None:
        bad_nan = ARCFACE_112_TEMPLATE.copy()
        bad_nan[0, 0] = np.nan
        with self.assertRaises(InvalidLandmarksError):
            validate_landmarks(bad_nan)
        bad_inf = ARCFACE_112_TEMPLATE.copy()
        bad_inf[0, 0] = np.inf
        with self.assertRaises(InvalidLandmarksError):
            validate_landmarks(bad_inf)

    def test_degenerate_landmarks_rejected(self) -> None:
        with self.assertRaises(InvalidLandmarksError):
            validate_landmarks(np.zeros((5, 2), dtype=np.float32))
        collapsed = np.ones((5, 2), dtype=np.float32)
        with self.assertRaises(InvalidLandmarksError):
            validate_landmarks(collapsed)

    def test_failed_estimate_rejected(self) -> None:
        with mock.patch(
            "face_pipeline.aligner.cv2.estimateAffinePartial2D",
            return_value=(None, None),
        ):
            with self.assertRaises(InvalidLandmarksError):
                estimate_similarity_transform(ARCFACE_112_TEMPLATE)

    def test_reflection_matrix_rejected(self) -> None:
        bad = np.asarray([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float32)
        with mock.patch(
            "face_pipeline.aligner.cv2.estimateAffinePartial2D",
            return_value=(bad, None),
        ):
            with self.assertRaises(InvalidLandmarksError):
                estimate_similarity_transform(ARCFACE_112_TEMPLATE)

    def test_output_is_not_empty(self) -> None:
        image = np.zeros((128, 128, 3), dtype=np.uint8)
        aligned = align_face(image, _similarity_points())
        self.assertEqual(aligned.shape, (112, 112, 3))
        self.assertGreater(aligned.size, 0)

    def test_warp_places_each_landmark_on_its_template_point(self) -> None:
        # Draw one distinct marker per landmark and verify the warp direction:
        # every source point must land near its *own* template coordinate.
        points = _similarity_points(scale=1.7, angle_deg=12.0)
        image = np.zeros((400, 400, 3), dtype=np.uint8)
        for x, y in points:
            cv2.circle(image, (int(round(x)), int(round(y))), 4, (255, 255, 255), -1)
        aligned = align_face(image, points)
        ys, xs = np.where(aligned[:, :, 0] > 200)
        self.assertGreater(xs.size, 0)
        for target in ARCFACE_112_TEMPLATE:
            distance = np.hypot(xs - target[0], ys - target[1]).min()
            self.assertLess(float(distance), 2.0)


if __name__ == "__main__":
    unittest.main()

"""End-to-end pipeline tests with a deterministic fake detector (Stage C2)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data_pipeline.preprocessing import build_transform
from face_pipeline.aligner import ARCFACE_112_TEMPLATE
from face_pipeline.detector import FaceDetection
from face_pipeline.exceptions import (
    ModelLoadError,
    MultipleFacesDetectedError,
    NoFaceDetectedError,
)
from face_pipeline.pipeline import FaceAlignmentPipeline


def _detection(
    bbox: tuple[float, float, float, float],
    score: float,
    offset: tuple[float, float] = (30.0, 30.0),
) -> FaceDetection:
    landmarks = ARCFACE_112_TEMPLATE + np.asarray(offset, dtype=np.float32)
    return FaceDetection(
        bbox=np.asarray(bbox, dtype=np.float32),
        score=score,
        landmarks=landmarks,
    )


class _FakeDetector:
    def __init__(self, detections: list[FaceDetection]) -> None:
        self._detections = detections
        self.calls = 0

    def detect(self, image: np.ndarray) -> list[FaceDetection]:
        self.calls += 1
        return list(self._detections)


class PipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        self.image = np.zeros((256, 256, 3), dtype=np.uint8)
        self.image[:, :, 1] = 180
        self.image[:, :, 2] = 220

    def _pipeline(self, detections: list[FaceDetection]) -> FaceAlignmentPipeline:
        return FaceAlignmentPipeline(detector=_FakeDetector(detections))

    def test_single_face_aligns_and_enters_frozen_preprocess(self) -> None:
        pipeline = self._pipeline([_detection((20, 20, 120, 120), 0.9)])
        result = pipeline.process(self.image)
        self.assertIsInstance(result.aligned_image, Image.Image)
        self.assertEqual(result.aligned_image.mode, "RGB")
        self.assertEqual(result.aligned_image.size, (112, 112))
        self.assertEqual(result.bbox, (20.0, 20.0, 120.0, 120.0))
        self.assertEqual(result.landmarks.shape, (5, 2))
        self.assertAlmostEqual(result.score, 0.9, places=5)

        tensor = build_transform()(result.aligned_image)
        self.assertIsInstance(tensor, torch.Tensor)
        self.assertEqual(tuple(tensor.shape), (3, 112, 112))
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertGreaterEqual(float(tensor.min()), -1.0)
        self.assertLessEqual(float(tensor.max()), 1.0)

    def test_pil_and_path_inputs(self) -> None:
        detection = _detection((20, 20, 120, 120), 0.8)
        pipeline = self._pipeline([detection])
        result_pil = pipeline.process(Image.fromarray(self.image, mode="RGB"))
        self.assertEqual(result_pil.aligned_image.size, (112, 112))
        with tempfile.TemporaryDirectory() as holder:
            path = Path(holder) / "sample.png"
            Image.fromarray(self.image, mode="RGB").save(path)
            result_path = pipeline.process(path)
        self.assertEqual(result_path.aligned_image.size, (112, 112))

    def test_no_face_raises(self) -> None:
        pipeline = self._pipeline([])
        with self.assertRaises(NoFaceDetectedError):
            pipeline.process(self.image)

    def test_multiple_faces_rejected_by_default(self) -> None:
        pipeline = self._pipeline(
            [
                _detection((10, 10, 60, 60), 0.9),
                _detection((100, 100, 240, 240), 0.7),
            ]
        )
        with self.assertRaises(MultipleFacesDetectedError):
            pipeline.process(self.image)

    def test_largest_selection(self) -> None:
        small = _detection((10, 10, 50, 50), 0.95)
        large = _detection((60, 60, 220, 220), 0.6)
        result = self._pipeline([small, large]).process(
            self.image, face_selection="largest"
        )
        self.assertEqual(result.bbox, (60.0, 60.0, 220.0, 220.0))
        self.assertAlmostEqual(result.score, 0.6, places=5)

    def test_highest_score_selection(self) -> None:
        low = _detection((10, 10, 200, 200), 0.6)
        high = _detection((40, 40, 100, 100), 0.95)
        result = self._pipeline([low, high]).process(
            self.image, face_selection="highest_score"
        )
        self.assertEqual(result.bbox, (40.0, 40.0, 100.0, 100.0))
        self.assertAlmostEqual(result.score, 0.95, places=5)

    def test_invalid_selection_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self._pipeline([_detection((20, 20, 120, 120), 0.9)]).process(
                self.image, face_selection="first"
            )

    def test_missing_model_path_raises(self) -> None:
        with self.assertRaises(ModelLoadError):
            FaceAlignmentPipeline("missing-model.onnx")

    def test_invalid_image_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self._pipeline([_detection((20, 20, 120, 120), 0.9)]).process(123)

    def test_invalid_image_shape_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self._pipeline([_detection((20, 20, 120, 120), 0.9)]).process(
                np.zeros((128, 128), dtype=np.uint8)
            )


@unittest.skipUnless(
    os.environ.get("ARCFACE_SCRFD_MODEL")
    and Path(os.environ["ARCFACE_SCRFD_MODEL"]).is_file()
    and os.environ.get("ARCFACE_FACE_SAMPLE")
    and Path(os.environ["ARCFACE_FACE_SAMPLE"]).is_file(),
    "set ARCFACE_SCRFD_MODEL and ARCFACE_FACE_SAMPLE to run the real SCRFD test",
)
class RealModelPipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pipeline = FaceAlignmentPipeline(
            os.environ["ARCFACE_SCRFD_MODEL"],
            providers=["CPUExecutionProvider"],
        )
        cls.sample = Path(os.environ["ARCFACE_FACE_SAMPLE"])
        cls.image = Image.open(cls.sample).convert("RGB")

    def test_real_model_single_face(self) -> None:
        result = self.pipeline.process(self.sample)
        self.assertEqual(result.aligned_image.size, (112, 112))
        self.assertEqual(result.aligned_image.mode, "RGB")
        self.assertEqual(result.landmarks.shape, (5, 2))
        tensor = build_transform()(result.aligned_image)
        self.assertEqual(tuple(tensor.shape), (3, 112, 112))
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertGreaterEqual(float(tensor.min()), -1.0)
        self.assertLessEqual(float(tensor.max()), 1.0)

    def test_real_model_no_face_raises(self) -> None:
        blank = Image.new("RGB", (256, 256), (30, 60, 90))
        with self.assertRaises(NoFaceDetectedError):
            self.pipeline.process(blank)

    def test_real_model_multiple_faces_policy(self) -> None:
        double = Image.new(
            "RGB", (self.image.width * 2, self.image.height)
        )
        double.paste(self.image, (0, 0))
        double.paste(self.image, (self.image.width, 0))
        detections = self.pipeline.detector.detect(np.asarray(double))
        self.assertGreaterEqual(len(detections), 2)
        with self.assertRaises(MultipleFacesDetectedError):
            self.pipeline.process(double)
        for selection in ("largest", "highest_score"):
            result = self.pipeline.process(double, face_selection=selection)
            self.assertEqual(result.aligned_image.size, (112, 112))
            self.assertEqual(result.landmarks.shape, (5, 2))


if __name__ == "__main__":
    unittest.main()

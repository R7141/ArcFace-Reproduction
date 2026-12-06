"""Unit tests for the SCRFD detector adapter (Stage C2).

Real-model tests are skipped unless a local KPS ONNX model is configured; the
adapter itself is tested with a deterministic fake ONNX Runtime session so the
post-processing contract is covered without shipping third-party weights.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from face_pipeline.detector import SCRFDDetector
from face_pipeline.exceptions import (
    InvalidDetectionError,
    InvalidLandmarksError,
    ModelLoadError,
)


class _Meta:
    def __init__(self, name: str, shape: tuple[int, ...]) -> None:
        self.name = name
        self.shape = shape


class _FakeSession:
    """Minimal stand-in for onnxruntime.InferenceSession."""

    def __init__(self, *, outputs: list[np.ndarray], input_shape=(1, 3, 32, 32)) -> None:
        self._inputs = [_Meta("input", input_shape)]
        self._outputs = [
            _Meta(f"out{index}", tuple(array.shape))
            for index, array in enumerate(outputs)
        ]
        self._outputs_values = outputs
        self.last_feed = None

    def get_inputs(self):
        return self._inputs

    def get_outputs(self):
        return self._outputs

    def run(self, output_names, feed_dict):
        self.last_feed = feed_dict
        return self._outputs_values


def _fake_outputs(
    *,
    scores0: np.ndarray | None = None,
    bbox0: np.ndarray | None = None,
    kps0: np.ndarray | None = None,
) -> list[np.ndarray]:
    # 32x32 input: strides 8/16/32 -> 4x4, 2x2, 1x1, 2 anchors per cell.
    anchors = [32, 8, 2]
    scores0 = (
        np.full((anchors[0],), -1.0, dtype=np.float32)
        if scores0 is None
        else np.asarray(scores0, dtype=np.float32)
    )
    bbox0 = (
        np.zeros((anchors[0], 4), dtype=np.float32)
        if bbox0 is None
        else np.asarray(bbox0, dtype=np.float32)
    )
    kps0 = (
        np.zeros((anchors[0], 10), dtype=np.float32)
        if kps0 is None
        else np.asarray(kps0, dtype=np.float32)
    )
    scores1 = np.full((anchors[1],), -1.0, dtype=np.float32)
    scores2 = np.full((anchors[2],), -1.0, dtype=np.float32)
    return [
        scores0,
        scores1,
        scores2,
        bbox0,
        np.zeros((anchors[1], 4), dtype=np.float32),
        np.zeros((anchors[2], 4), dtype=np.float32),
        kps0,
        np.zeros((anchors[1], 10), dtype=np.float32),
        np.zeros((anchors[2], 10), dtype=np.float32),
    ]


class DetectorTest(unittest.TestCase):
    def test_missing_model_path_raises(self) -> None:
        with self.assertRaises(ModelLoadError):
            SCRFDDetector("does-not-exist.onnx")

    def test_model_load_failure_preserves_cause(self) -> None:
        with tempfile.TemporaryDirectory() as holder:
            path = Path(holder) / "dummy.onnx"
            path.write_bytes(b"not an onnx model")
            with mock.patch(
                "onnxruntime.InferenceSession",
                side_effect=RuntimeError("bad model"),
            ):
                with self.assertRaises(ModelLoadError) as context:
                    SCRFDDetector(path)
        self.assertIsInstance(context.exception.__cause__, RuntimeError)

    def test_non_kps_model_rejected(self) -> None:
        outputs = [
            np.zeros((32,), dtype=np.float32),
            np.zeros((8,), dtype=np.float32),
            np.zeros((2,), dtype=np.float32),
            np.zeros((32, 4), dtype=np.float32),
            np.zeros((8, 4), dtype=np.float32),
            np.zeros((2, 4), dtype=np.float32),
        ]
        session = _FakeSession(outputs=outputs)
        with self.assertRaises(ModelLoadError):
            SCRFDDetector(None, session=session)

    def test_no_face_returns_empty(self) -> None:
        detector = SCRFDDetector(None, session=_FakeSession(outputs=_fake_outputs()))
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        self.assertEqual(detector.detect(image), [])

    def test_single_face_structure(self) -> None:
        scores0 = np.full((32,), -1.0, dtype=np.float32)
        scores0[0] = 0.9
        bbox0 = np.zeros((32, 4), dtype=np.float32)
        bbox0[0] = [1.0, 1.0, 1.0, 1.0]
        kps0 = np.zeros((32, 10), dtype=np.float32)
        kps0[0] = np.tile([0.0, 0.0], 5)
        session = _FakeSession(
            outputs=_fake_outputs(scores0=scores0, bbox0=bbox0, kps0=kps0)
        )
        detector = SCRFDDetector(None, session=session)
        detections = detector.detect(np.zeros((64, 64, 3), dtype=np.uint8))
        self.assertEqual(len(detections), 1)
        det = detections[0]
        self.assertEqual(det.bbox.shape, (4,))
        self.assertEqual(det.landmarks.shape, (5, 2))
        self.assertTrue(np.isfinite(det.bbox).all())
        self.assertTrue(np.isfinite(det.landmarks).all())
        self.assertAlmostEqual(det.score, 0.9, places=5)

    def test_multiple_faces_are_not_dropped(self) -> None:
        scores0 = np.full((32,), -1.0, dtype=np.float32)
        scores0[0] = 0.9
        scores0[10] = 0.8
        bbox0 = np.zeros((32, 4), dtype=np.float32)
        bbox0[0] = [1.0, 1.0, 1.0, 1.0]
        bbox0[10] = [1.0, 1.0, 1.0, 1.0]
        kps0 = np.zeros((32, 10), dtype=np.float32)
        session = _FakeSession(outputs=_fake_outputs(scores0=scores0, bbox0=bbox0, kps0=kps0))
        detector = SCRFDDetector(None, session=session)
        detections = detector.detect(np.zeros((64, 64, 3), dtype=np.uint8))
        self.assertEqual(len(detections), 2)
        self.assertGreaterEqual(detections[0].score, detections[1].score)

    def test_invalid_landmarks_raise(self) -> None:
        scores0 = np.full((32,), -1.0, dtype=np.float32)
        scores0[0] = 0.9
        bbox0 = np.zeros((32, 4), dtype=np.float32)
        bbox0[0] = [1.0, 1.0, 1.0, 1.0]
        kps0 = np.zeros((32, 10), dtype=np.float32)
        kps0[0, 0] = np.nan
        session = _FakeSession(outputs=_fake_outputs(scores0=scores0, bbox0=bbox0, kps0=kps0))
        detector = SCRFDDetector(None, session=session)
        with self.assertRaises(InvalidLandmarksError):
            detector.detect(np.zeros((64, 64, 3), dtype=np.uint8))

    def test_mismatched_score_count_raises(self) -> None:
        outputs = _fake_outputs()
        outputs[0] = np.zeros((31,), dtype=np.float32)
        detector = SCRFDDetector(None, session=_FakeSession(outputs=outputs))
        with self.assertRaises(InvalidDetectionError):
            detector.detect(np.zeros((64, 64, 3), dtype=np.uint8))

    def test_rejects_invalid_thresholds(self) -> None:
        with self.assertRaises(ValueError):
            SCRFDDetector(None, det_thresh=1.5, session=_FakeSession(outputs=_fake_outputs()))
        with self.assertRaises(ValueError):
            SCRFDDetector(None, nms_thresh=-0.1, session=_FakeSession(outputs=_fake_outputs()))


if __name__ == "__main__":
    unittest.main()

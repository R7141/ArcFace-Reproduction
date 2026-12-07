"""Integration tests: recognizer -> SQLite feature store (Stage C3)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from face_pipeline import FaceDetection
from face_pipeline.aligner import ARCFACE_112_TEMPLATE
from feature_store import SQLiteFeatureStore
from inference import CheckpointMeta, FaceRecognizer

_SHA = "b" * 64


def _meta() -> CheckpointMeta:
    return CheckpointMeta(
        path=None,
        sha256=_SHA,
        format_version=2,
        epoch=10,
        global_step=76650,
        samples_seen=4905600,
        model_config={"head_type": "arcface", "num_classes": 10, "embedding_dim": 512},
        embedding_dim=512,
    )


def _detection() -> FaceDetection:
    landmarks = ARCFACE_112_TEMPLATE + np.asarray([15.0, 15.0], dtype=np.float32)
    return FaceDetection(
        bbox=np.asarray([5.0, 5.0, 130.0, 130.0], dtype=np.float32),
        score=0.88,
        landmarks=landmarks,
    )


class _FakeModel:
    def to(self, device):
        return self

    def eval(self):
        return self

    def extract_features(self, images, normalize=False):
        return F.normalize(torch.ones((images.shape[0], 512)), p=2, dim=1)


class _FakeDetector:
    def __init__(self, detections):
        self._detections = list(detections)

    def detect(self, image):
        return list(self._detections)


class RecognizerStoreIntegrationTest(unittest.TestCase):
    def test_fake_chain_persists_feature(self) -> None:
        with tempfile.TemporaryDirectory() as holder:
            database = Path(holder) / "features.db"
            recognizer = FaceRecognizer(
                model=_FakeModel(),
                checkpoint_meta=_meta(),
                detector=_FakeDetector([_detection()]),
            )
            result = recognizer.extract_from_image(
                Image.new("RGB", (144, 144), (30, 90, 150))
            )
            self.assertEqual(result.embedding.shape, (512,))

            store = SQLiteFeatureStore(database)
            identity_id = store.create_identity("integration")
            feature_id = store.add_feature(
                identity_id,
                result.embedding,
                checkpoint_sha256=result.checkpoint_meta.sha256,
                extractor_version=result.checkpoint_meta.extractor_version,
                checkpoint_format_version=result.checkpoint_meta.format_version,
                source_label="sample.png",
            )
            store.close()

            reopened = SQLiteFeatureStore(database)
            try:
                feature = reopened.get_feature(feature_id)
                self.assertEqual(feature.identity_id, identity_id)
                self.assertEqual(feature.checkpoint_sha256, _SHA)
                self.assertEqual(feature.checkpoint_format_version, 2)
                self.assertEqual(feature.extractor_version, "c3-v1")
                self.assertAlmostEqual(
                    float(np.linalg.norm(feature.embedding)), 1.0, places=5
                )
                np.testing.assert_allclose(
                    feature.embedding, result.embedding, atol=1e-6
                )
            finally:
                reopened.close()
                recognizer.close()


_REAL_CHECKPOINT = os.environ.get("ARCFACE_C3_CHECKPOINT", "")
_REAL_SAMPLE = os.environ.get("ARCFACE_C3_FACE_SAMPLE", "")
_REAL_DETECTOR = os.environ.get("ARCFACE_SCRFD_MODEL", "")


def _real_ready() -> bool:
    return all(
        value and Path(value).is_file()
        for value in (_REAL_CHECKPOINT, _REAL_SAMPLE, _REAL_DETECTOR)
    )


@unittest.skipUnless(
    _real_ready(),
    "set ARCFACE_C3_CHECKPOINT, ARCFACE_C3_FACE_SAMPLE and ARCFACE_SCRFD_MODEL "
    "to run the real C3 end-to-end test",
)
class RealRecognizerStoreIntegrationTest(unittest.TestCase):
    def test_real_image_to_embedding_to_sqlite(self) -> None:
        with tempfile.TemporaryDirectory() as holder:
            database = Path(holder) / "real_features.db"
            recognizer = FaceRecognizer(
                checkpoint_path=_REAL_CHECKPOINT,
                detector_model_path=_REAL_DETECTOR,
                device="cpu",
            )
            try:
                result = recognizer.extract_from_image(_REAL_SAMPLE)
                meta = result.checkpoint_meta
                self.assertEqual(meta.format_version, 2)
                self.assertEqual(meta.embedding_dim, 512)
                self.assertEqual(len(meta.sha256), 64)
                self.assertEqual(meta.extractor_version, "c3-v1")
                self.assertEqual(result.embedding.shape, (512,))
                self.assertEqual(result.embedding.dtype, np.float32)
                self.assertAlmostEqual(
                    float(np.linalg.norm(result.embedding)), 1.0, places=5
                )

                store = SQLiteFeatureStore(database)
                identity_id = store.create_identity("real-c3-demo")
                feature_id = store.add_feature(
                    identity_id,
                    result.embedding,
                    checkpoint_sha256=meta.sha256,
                    extractor_version=meta.extractor_version,
                    checkpoint_format_version=meta.format_version,
                    source_label=Path(_REAL_SAMPLE).name,
                )
                store.close()

                reopened = SQLiteFeatureStore(database)
                try:
                    feature = reopened.get_feature(feature_id)
                    self.assertEqual(feature.checkpoint_sha256, meta.sha256)
                    self.assertEqual(feature.extractor_version, meta.extractor_version)
                    self.assertEqual(feature.embedding.shape, (512,))
                    np.testing.assert_allclose(
                        feature.embedding, result.embedding, atol=1e-6
                    )
                finally:
                    reopened.close()
            finally:
                recognizer.close()


if __name__ == "__main__":
    unittest.main()

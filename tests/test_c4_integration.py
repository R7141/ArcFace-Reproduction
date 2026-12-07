"""Integration tests for C4 verification and search (Stage C4)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from feature_store import SQLiteFeatureStore
from inference import FaceRecognizer
from recognition import (
    STATUS_MATCHED,
    FaceSearcher,
    FaceVerifier,
)
from tests.c4_test_helpers import (
    FakeRecognizer,
    make_result,
    normalized,
)

QUERY = normalized(0)


class FakeC4IntegrationTest(unittest.TestCase):
    def test_verify_and_search_then_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as holder:
            database = Path(holder) / "features.db"
            store = SQLiteFeatureStore(database)
            identity_id = store.create_identity("alice")
            feature_id = store.add_feature(
                identity_id,
                QUERY,
                checkpoint_sha256=make_result(QUERY).checkpoint_meta.sha256,
                extractor_version="c3-v1",
                checkpoint_format_version=2,
            )

            verifier_recognizer = FakeRecognizer(
                {
                    "a.jpg": make_result(QUERY),
                    "b.jpg": make_result(QUERY),
                    "c.jpg": make_result(-QUERY),
                }
            )
            verifier = FaceVerifier(verifier_recognizer)
            matched = verifier.verify_images("a.jpg", "b.jpg", threshold=0.9)
            self.assertTrue(matched.is_match)
            not_matched = verifier.verify_images("a.jpg", "c.jpg", threshold=0.9)
            self.assertFalse(not_matched.is_match)

            searcher = FaceSearcher(FakeRecognizer(make_result(QUERY)), store)
            before = searcher.search_image("query.jpg", top_k=3, threshold=0.9)
            self.assertEqual(before.status, STATUS_MATCHED)
            self.assertEqual(before.best_match.identity_id, identity_id)
            self.assertEqual(before.best_match.sample_count, 1)

            store.close()
            reopened = SQLiteFeatureStore(database)
            try:
                searcher = FaceSearcher(FakeRecognizer(make_result(QUERY)), reopened)
                after = searcher.search_image("query.jpg", top_k=3, threshold=0.9)
                self.assertEqual(after.status, STATUS_MATCHED)
                self.assertEqual(after.best_match.identity_id, identity_id)
                self.assertEqual(after.best_match.sample_count, 1)
                self.assertEqual(reopened.get_feature(feature_id).identity_id, identity_id)
            finally:
                reopened.close()


_REAL_CHECKPOINT = os.environ.get("ARCFACE_C3_CHECKPOINT", "")
_REAL_DETECTOR = os.environ.get("ARCFACE_SCRFD_MODEL", "")
_REAL_SAMPLE = os.environ.get("ARCFACE_C3_FACE_SAMPLE", "")


def _real_ready() -> bool:
    return all(
        value and Path(value).is_file()
        for value in (_REAL_CHECKPOINT, _REAL_DETECTOR, _REAL_SAMPLE)
    )


@unittest.skipUnless(
    _real_ready(),
    "set ARCFACE_C3_CHECKPOINT, ARCFACE_SCRFD_MODEL and ARCFACE_C3_FACE_SAMPLE "
    "to run the real C4 end-to-end test",
)
class RealC4IntegrationTest(unittest.TestCase):
    def test_real_verify_and_search(self) -> None:
        recognizer = FaceRecognizer(
            checkpoint_path=_REAL_CHECKPOINT,
            detector_model_path=_REAL_DETECTOR,
            device="cpu",
        )
        try:
            verifier = FaceVerifier(recognizer)
            verified = verifier.verify_images(
                _REAL_SAMPLE, _REAL_SAMPLE, threshold=0.99
            )
            self.assertAlmostEqual(verified.similarity, 1.0, places=5)
            self.assertTrue(verified.is_match)

            query = recognizer.extract_from_image(_REAL_SAMPLE)
            with tempfile.TemporaryDirectory() as holder:
                database = Path(holder) / "real_c4.db"
                store = SQLiteFeatureStore(database)
                identity_id = store.create_identity("real-c4-demo")
                store.add_feature(
                    identity_id,
                    query.embedding,
                    checkpoint_sha256=query.checkpoint_meta.sha256,
                    extractor_version=query.checkpoint_meta.extractor_version,
                    checkpoint_format_version=query.checkpoint_meta.format_version,
                    source_label=Path(_REAL_SAMPLE).name,
                )
                store.close()

                reopened = SQLiteFeatureStore(database)
                try:
                    searcher = FaceSearcher(recognizer, reopened)
                    result = searcher.search_image(
                        _REAL_SAMPLE, top_k=3, threshold=0.99
                    )
                    self.assertEqual(result.status, STATUS_MATCHED)
                    self.assertIsNotNone(result.best_match)
                    self.assertEqual(result.best_match.identity_id, identity_id)
                    self.assertAlmostEqual(result.best_match.score, 1.0, places=5)
                    self.assertEqual(result.compatible_features, 1)
                finally:
                    reopened.close()
        finally:
            recognizer.close()


if __name__ == "__main__":
    unittest.main()

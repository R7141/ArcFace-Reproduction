"""Unit tests for 1:N identity search (Stage C4)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from feature_store import SQLiteFeatureStore
from recognition import (
    STATUS_MATCHED,
    STATUS_NO_COMPATIBLE_FEATURES,
    STATUS_UNKNOWN,
    CompatibilityError,
    FaceSearcher,
    SearchError,
    ThresholdError,
)
from tests.c4_test_helpers import (
    SHA_A,
    SHA_B,
    FakeFeatureStore,
    FakeRecognizer,
    make_feature,
    make_identity,
    make_result,
    normalized,
)

QUERY = normalized(0)


class SearcherTest(unittest.TestCase):
    def setUp(self) -> None:
        self._holder = tempfile.TemporaryDirectory()
        self.store = SQLiteFeatureStore(Path(self._holder.name) / "features.db")
        self.recognizer = FakeRecognizer(make_result(QUERY))
        self.searcher = FaceSearcher(self.recognizer, self.store)

    def tearDown(self) -> None:
        self.store.close()
        self._holder.cleanup()

    def _add(
        self,
        name: str,
        vectors,
        *,
        sha256: str = SHA_A,
        extractor_version: str = "c3-v1",
    ) -> str:
        identity_id = self.store.create_identity(name)
        for vector in vectors:
            self.store.add_feature(
                identity_id,
                vector,
                checkpoint_sha256=sha256,
                extractor_version=extractor_version,
                checkpoint_format_version=2,
            )
        return identity_id

    # ------------------------------------------------------------------
    # statuses
    # ------------------------------------------------------------------
    def test_empty_database(self) -> None:
        result = self.searcher.search_image("query.jpg", threshold=0.42)
        self.assertEqual(result.status, STATUS_NO_COMPATIBLE_FEATURES)
        self.assertEqual(result.matches, ())
        self.assertIsNone(result.best_match)
        self.assertEqual(result.total_features, 0)
        self.assertEqual(result.compatible_features, 0)
        self.assertEqual(result.skipped_incompatible, 0)

    def test_single_identity_single_sample_matched(self) -> None:
        identity_id = self._add("alice", [QUERY])
        result = self.searcher.search_image("query.jpg", threshold=0.42)
        self.assertEqual(result.status, STATUS_MATCHED)
        self.assertEqual(len(result.matches), 1)
        self.assertEqual(result.matches[0].identity_id, identity_id)
        self.assertEqual(result.matches[0].identity_name, "alice")
        self.assertAlmostEqual(result.matches[0].score, 1.0, places=6)
        self.assertEqual(result.matches[0].sample_count, 1)
        self.assertIs(result.best_match, result.matches[0])
        self.assertEqual(result.total_features, 1)
        self.assertEqual(result.compatible_features, 1)

    def test_unknown_below_threshold_keeps_candidates(self) -> None:
        self._add("opposite", [-QUERY])
        result = self.searcher.search_image("query.jpg", threshold=0.5)
        self.assertEqual(result.status, STATUS_UNKNOWN)
        self.assertIsNone(result.best_match)
        self.assertEqual(len(result.matches), 1)
        self.assertAlmostEqual(result.matches[0].score, -1.0, places=6)
        self.assertEqual(result.compatible_features, 1)

    def test_max_aggregation_and_sample_count(self) -> None:
        identity_id = self._add("alice", [QUERY, -QUERY])
        result = self.searcher.search_image("query.jpg", threshold=0.42)
        self.assertEqual(result.status, STATUS_MATCHED)
        self.assertEqual(len(result.matches), 1)
        self.assertEqual(result.matches[0].identity_id, identity_id)
        self.assertAlmostEqual(result.matches[0].score, 1.0, places=6)
        self.assertEqual(result.matches[0].sample_count, 2)

    def test_top_k_and_descending_order(self) -> None:
        first = self._add("first", [QUERY])
        second = self._add("second", [normalized(1)])
        self._add("third", [-QUERY])
        result = self.searcher.search_image("query.jpg", top_k=2, threshold=0.0)
        self.assertEqual(len(result.matches), 2)
        self.assertEqual(result.matches[0].identity_id, first)
        self.assertEqual(result.matches[1].identity_id, second)
        self.assertGreaterEqual(result.matches[0].score, result.matches[1].score)

    def test_same_identity_appears_once(self) -> None:
        self._add("alice", [QUERY, QUERY, QUERY])
        result = self.searcher.search_image("query.jpg", top_k=5, threshold=0.5)
        self.assertEqual(len(result.matches), 1)
        self.assertEqual(result.matches[0].sample_count, 3)

    # ------------------------------------------------------------------
    # compatibility: strict / skip
    # ------------------------------------------------------------------
    def test_checkpoint_mismatch_strict_raises(self) -> None:
        identity_id = self._add("other-model", [QUERY], sha256=SHA_B)
        with self.assertRaises(CompatibilityError) as context:
            self.searcher.search_image("query.jpg", threshold=0.5)
        message = str(context.exception)
        self.assertIn(identity_id, message)
        self.assertIn("checkpoint_sha256", message)

    def test_checkpoint_mismatch_skip_reports(self) -> None:
        self._add("other-model", [QUERY], sha256=SHA_B)
        result = self.searcher.search_image(
            "query.jpg", threshold=0.5, skip_incompatible=True
        )
        self.assertEqual(result.status, STATUS_NO_COMPATIBLE_FEATURES)
        self.assertEqual(result.total_features, 1)
        self.assertEqual(result.compatible_features, 0)
        self.assertEqual(result.skipped_incompatible, 1)
        self.assertEqual(len(result.skip_reasons), 1)
        self.assertIn("checkpoint_sha256", result.skip_reasons[0])

    def test_extractor_mismatch_skip_reports(self) -> None:
        self._add("old-extractor", [QUERY], extractor_version="c3-v2")
        result = self.searcher.search_image(
            "query.jpg", threshold=0.5, skip_incompatible=True
        )
        self.assertEqual(result.status, STATUS_NO_COMPATIBLE_FEATURES)
        self.assertEqual(result.skipped_incompatible, 1)
        self.assertIn("extractor_version", result.skip_reasons[0])

    def test_mixed_compatible_and_incompatible_skip(self) -> None:
        good = self._add("good", [QUERY])
        self._add("bad", [QUERY], sha256=SHA_B)
        result = self.searcher.search_image(
            "query.jpg", threshold=0.5, skip_incompatible=True
        )
        self.assertEqual(result.status, STATUS_MATCHED)
        self.assertEqual(result.matches[0].identity_id, good)
        self.assertEqual(result.total_features, 2)
        self.assertEqual(result.compatible_features, 1)
        self.assertEqual(result.skipped_incompatible, 1)

    def test_format_version_mismatch_fake_store(self) -> None:
        identity_id = "identity-a"
        store = FakeFeatureStore(
            [make_identity(identity_id, "a")],
            {
                identity_id: [
                    make_feature(identity_id, QUERY, feature_id="feature-a", format_version=1)
                ]
            },
        )
        searcher = FaceSearcher(FakeRecognizer(make_result(QUERY)), store)
        with self.assertRaises(CompatibilityError) as context:
            searcher.search_image("query.jpg", threshold=0.5)
        self.assertIn("checkpoint_format_version", str(context.exception))

        result = searcher.search_image(
            "query.jpg", threshold=0.5, skip_incompatible=True
        )
        self.assertEqual(result.status, STATUS_NO_COMPATIBLE_FEATURES)
        self.assertEqual(result.skipped_incompatible, 1)

    def test_dimension_and_normalization_mismatch_fake_store(self) -> None:
        identity_id = "identity-a"
        store = FakeFeatureStore(
            [make_identity(identity_id, "a")],
            {
                identity_id: [
                    make_feature(
                        identity_id,
                        QUERY,
                        feature_id="feature-dim",
                        embedding_dim=256,
                    ),
                    make_feature(
                        identity_id,
                        QUERY,
                        feature_id="feature-norm",
                        normalization="raw",
                    ),
                ]
            },
        )
        searcher = FaceSearcher(FakeRecognizer(make_result(QUERY)), store)
        with self.assertRaises(CompatibilityError):
            searcher.search_image("query.jpg", threshold=0.5)

        result = searcher.search_image(
            "query.jpg", threshold=0.5, skip_incompatible=True
        )
        self.assertEqual(result.status, STATUS_NO_COMPATIBLE_FEATURES)
        self.assertEqual(result.skipped_incompatible, 2)
        self.assertTrue(any("embedding_dim" in reason for reason in result.skip_reasons))
        self.assertTrue(any("normalization" in reason for reason in result.skip_reasons))

    # ------------------------------------------------------------------
    # tie-break
    # ------------------------------------------------------------------
    def test_stable_tie_break_by_identity_id(self) -> None:
        features = {
            "b": [make_feature("b", QUERY, feature_id="fb")],
            "a": [make_feature("a", QUERY, feature_id="fa")],
        }
        store = FakeFeatureStore(
            [make_identity("b", "B"), make_identity("a", "A")], features
        )
        searcher = FaceSearcher(FakeRecognizer(make_result(QUERY)), store)
        result = searcher.search_image("query.jpg", top_k=2, threshold=0.5)
        self.assertEqual([match.identity_id for match in result.matches], ["a", "b"])
        self.assertEqual(result.matches[0].score, result.matches[1].score)

    # ------------------------------------------------------------------
    # parameter validation
    # ------------------------------------------------------------------
    def test_top_k_validation(self) -> None:
        for value in (True, False, 0, -1, 1.0, "5", None):
            with self.subTest(value=value):
                with self.assertRaises(SearchError):
                    self.searcher.search_image("query.jpg", top_k=value, threshold=0.5)

    def test_threshold_validation(self) -> None:
        for value in (None, True, float("nan"), float("inf"), -1.1, 1.1, "0.5"):
            with self.subTest(value=value):
                with self.assertRaises(ThresholdError):
                    self.searcher.search_image("query.jpg", threshold=value)

    def test_skip_incompatible_must_be_bool(self) -> None:
        with self.assertRaises(SearchError):
            self.searcher.search_image(
                "query.jpg", threshold=0.5, skip_incompatible=1
            )

    def test_missing_threshold_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self.searcher.search_image("query.jpg")  # type: ignore[call-arg]

    def test_face_selection_forwarded(self) -> None:
        self.searcher.search_image(
            "query.jpg", threshold=0.5, face_selection="largest"
        )
        self.assertEqual(self.recognizer.calls[0][1], "largest")


if __name__ == "__main__":
    unittest.main()

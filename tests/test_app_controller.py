"""Unit tests for the Stage C5 GUI controller/service layer."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from app.config import AppConfig
from app.controller import RecognitionController
from app.errors import InputValidationError, NotConfiguredError
from face_pipeline import NoFaceDetectedError
from feature_store import FeatureStoreError, IdentityNotFoundError
from inference import DeviceUnavailableError
from recognition import FaceSearcher, FaceVerifier
from tests.c4_test_helpers import (
    SHA_A,
    SHA_B,
    make_feature,
    make_identity,
    make_meta,
    make_result,
    normalized,
)

QUERY = normalized(0)


class FakeRecognizer:
    def __init__(self, results=None, meta=None) -> None:
        self._results = results if results is not None else make_result(QUERY)
        self.checkpoint_meta = meta or make_meta()
        self.calls: list[tuple[str, str]] = []
        self.closed = False

    def extract_from_image(self, image, *, face_selection: str = "single"):
        self.calls.append((image, face_selection))
        if isinstance(self._results, dict):
            result = self._results[image]
        elif isinstance(self._results, list):
            result = self._results.pop(0)
        else:
            result = self._results
        if isinstance(result, BaseException):
            raise result
        return result

    def close(self) -> None:
        self.closed = True


class FakeStore:
    def __init__(self, identities=None, features=None) -> None:
        self.identities = list(identities or [])
        self.features = {
            identity.identity_id: list((features or {}).get(identity.identity_id, []))
            for identity in self.identities
        }
        self.created: list[str] = []
        self.add_calls: list[dict] = []
        self.closed = False

    def list_identities(self):
        return list(self.identities)

    def list_features(self, identity_id: str):
        return list(self.features.get(identity_id, []))

    def create_identity(self, name: str) -> str:
        identity_id = f"identity-{len(self.created) + 1}"
        self.created.append(name)
        self.identities.append(make_identity(identity_id, name))
        self.features[identity_id] = []
        return identity_id

    def add_feature(
        self,
        identity_id,
        embedding,
        *,
        checkpoint_sha256,
        extractor_version,
        checkpoint_format_version,
        source_label=None,
    ) -> str:
        if not any(item.identity_id == identity_id for item in self.identities):
            raise IdentityNotFoundError(f"identity not found: {identity_id}")
        feature_id = f"feature-{len(self.add_calls) + 1}"
        self.add_calls.append(
            {
                "identity_id": identity_id,
                "embedding": np.asarray(embedding),
                "checkpoint_sha256": checkpoint_sha256,
                "extractor_version": extractor_version,
                "checkpoint_format_version": checkpoint_format_version,
                "source_label": source_label,
            }
        )
        self.features[identity_id].append(
            make_feature(
                identity_id,
                embedding,
                feature_id=feature_id,
                sha256=checkpoint_sha256,
                format_version=checkpoint_format_version,
                extractor_version=extractor_version,
            )
        )
        return feature_id

    def close(self) -> None:
        self.closed = True


class ControllerTest(unittest.TestCase):
    def setUp(self) -> None:
        self._holder = tempfile.TemporaryDirectory()
        self.root = Path(self._holder.name)
        self.checkpoint = self.root / "last.pt"
        self.detector = self.root / "det_500m.onnx"
        self.checkpoint.write_bytes(b"checkpoint")
        self.detector.write_bytes(b"onnx")
        self.database = self.root / "features.db"
        self.image_a = self.root / "a.jpg"
        self.image_b = self.root / "b.jpg"
        self.image_a.write_bytes(b"fake-image")
        self.image_b.write_bytes(b"fake-image")

    def tearDown(self) -> None:
        self._holder.cleanup()

    def _config(self) -> AppConfig:
        return AppConfig(
            checkpoint_path=str(self.checkpoint),
            detector_path=str(self.detector),
            database_path=str(self.database),
            device="cpu",
        )

    def _controller(self, recognizer, store) -> RecognitionController:
        return RecognitionController(
            recognizer_factory=lambda config: recognizer,
            store_factory=lambda path: store,
            verifier_factory=lambda rec: FaceVerifier(rec),
            searcher_factory=lambda rec, st: FaceSearcher(rec, st),
        )

    def _store_with_query_feature(self):
        identity = make_identity("identity-1", "alice")
        feature = make_feature("identity-1", QUERY, feature_id="feature-1")
        return FakeStore([identity], {"identity-1": [feature]})

    # ------------------------------------------------------------------
    # configure / close
    # ------------------------------------------------------------------
    def test_configure_returns_status(self) -> None:
        recognizer = FakeRecognizer(meta=make_meta(sha256=SHA_A))
        store = FakeStore()
        controller = self._controller(recognizer, store)
        status = controller.configure(self._config())
        self.assertTrue(controller.configured)
        self.assertEqual(status.checkpoint_sha256, SHA_A)
        self.assertEqual(status.checkpoint_format_version, 2)
        self.assertEqual(status.checkpoint_epoch, 10)
        self.assertEqual(status.checkpoint_global_step, 76650)
        self.assertEqual(status.embedding_dim, 512)
        self.assertEqual(status.extractor_version, "c3-v1")
        self.assertEqual(status.device, "cpu")

    def test_configure_recognizer_failure_stays_unconfigured(self) -> None:
        store_created = []

        def failing_recognizer(config):
            raise DeviceUnavailableError("CUDA unavailable")

        controller = RecognitionController(
            recognizer_factory=failing_recognizer,
            store_factory=lambda path: store_created.append(path) or FakeStore(),
        )
        with self.assertRaises(DeviceUnavailableError):
            controller.configure(self._config())
        self.assertFalse(controller.configured)
        self.assertEqual(store_created, [])

    def test_configure_store_failure_closes_recognizer(self) -> None:
        recognizer = FakeRecognizer()

        def failing_store(path):
            raise FeatureStoreError("cannot open")

        controller = RecognitionController(
            recognizer_factory=lambda config: recognizer,
            store_factory=failing_store,
        )
        with self.assertRaises(FeatureStoreError):
            controller.configure(self._config())
        self.assertTrue(recognizer.closed)
        self.assertFalse(controller.configured)

    def test_not_configured_operations_rejected(self) -> None:
        controller = self._controller(FakeRecognizer(), FakeStore())
        operations = [
            lambda: controller.analyze_image(self.image_a),
            lambda: controller.verify(self.image_a, self.image_b, threshold=0.5),
            lambda: controller.search(self.image_a, threshold=0.5),
            lambda: controller.list_identities(),
            lambda: controller.create_identity("x"),
            lambda: controller.register_face("identity-1", self.image_a),
        ]
        for operation in operations:
            with self.subTest(operation=operation):
                with self.assertRaises(NotConfiguredError):
                    operation()

    def test_reconfigure_closes_old_resources(self) -> None:
        old_recognizer = FakeRecognizer()
        old_store = FakeStore()
        new_recognizer = FakeRecognizer()
        new_store = FakeStore()
        controller = RecognitionController(
            recognizer_factory=lambda config: old_recognizer,
            store_factory=lambda path: old_store,
            verifier_factory=lambda rec: FaceVerifier(rec),
            searcher_factory=lambda rec, st: FaceSearcher(rec, st),
        )
        controller.configure(self._config())
        controller._recognizer_factory = lambda config: new_recognizer
        controller._store_factory = lambda path: new_store
        controller.configure(self._config())
        self.assertTrue(old_recognizer.closed)
        self.assertTrue(old_store.closed)
        self.assertFalse(new_recognizer.closed)
        self.assertFalse(new_store.closed)

    def test_close_is_idempotent(self) -> None:
        recognizer = FakeRecognizer()
        store = FakeStore()
        controller = self._controller(recognizer, store)
        controller.configure(self._config())
        controller.close()
        controller.close()
        self.assertTrue(recognizer.closed)
        self.assertTrue(store.closed)
        self.assertFalse(controller.configured)

    # ------------------------------------------------------------------
    # analyze
    # ------------------------------------------------------------------
    def test_analyze_image_summary(self) -> None:
        recognizer = FakeRecognizer(make_result(QUERY, meta=make_meta(sha256=SHA_A)))
        controller = self._controller(recognizer, FakeStore())
        controller.configure(self._config())
        analysis = controller.analyze_image(self.image_a)
        self.assertEqual(analysis.aligned_image.size, (112, 112))
        self.assertEqual(analysis.embedding_dim, 512)
        self.assertAlmostEqual(analysis.embedding_norm, 1.0, places=5)
        self.assertEqual(analysis.checkpoint_sha256_prefix, SHA_A[:12])
        self.assertEqual(analysis.checkpoint_format_version, 2)
        self.assertEqual(analysis.extractor_version, "c3-v1")
        self.assertFalse(hasattr(analysis, "embedding"))

    def test_analyze_missing_file_rejected(self) -> None:
        controller = self._controller(FakeRecognizer(), FakeStore())
        controller.configure(self._config())
        with self.assertRaises(InputValidationError):
            controller.analyze_image(self.root / "missing.jpg")

    # ------------------------------------------------------------------
    # verify
    # ------------------------------------------------------------------
    def test_verify_match_and_mismatch(self) -> None:
        recognizer = FakeRecognizer(
            {
                str(self.image_a): make_result(QUERY),
                str(self.image_b): make_result(QUERY),
            }
        )
        controller = self._controller(recognizer, FakeStore())
        controller.configure(self._config())
        match = controller.verify(self.image_a, self.image_b, threshold=0.9)
        self.assertTrue(match.is_match)
        self.assertAlmostEqual(match.similarity, 1.0, places=5)

        recognizer = FakeRecognizer(
            {
                str(self.image_a): make_result(QUERY),
                str(self.image_b): make_result(-QUERY),
            }
        )
        controller = self._controller(recognizer, FakeStore())
        controller.configure(self._config())
        no_match = controller.verify(self.image_a, self.image_b, threshold=0.9)
        self.assertFalse(no_match.is_match)
        self.assertAlmostEqual(no_match.similarity, -1.0, places=5)

    def test_verify_propagates_detection_error(self) -> None:
        recognizer = FakeRecognizer(
            {str(self.image_a): NoFaceDetectedError("no face")}
        )
        controller = self._controller(recognizer, FakeStore())
        controller.configure(self._config())
        with self.assertRaises(NoFaceDetectedError):
            controller.verify(self.image_a, self.image_b, threshold=0.5)

    # ------------------------------------------------------------------
    # search
    # ------------------------------------------------------------------
    def test_search_matched(self) -> None:
        store = self._store_with_query_feature()
        controller = self._controller(FakeRecognizer(make_result(QUERY)), store)
        controller.configure(self._config())
        result = controller.search(self.image_a, top_k=3, threshold=0.9)
        self.assertEqual(result.status, "matched")
        self.assertIsNotNone(result.best_match)
        self.assertEqual(result.best_match.identity_id, "identity-1")
        self.assertEqual(result.best_match.sample_count, 1)

    def test_search_unknown(self) -> None:
        identity = make_identity("identity-1", "alice")
        feature = make_feature("identity-1", -QUERY, feature_id="feature-1")
        store = FakeStore([identity], {"identity-1": [feature]})
        controller = self._controller(FakeRecognizer(make_result(QUERY)), store)
        controller.configure(self._config())
        result = controller.search(self.image_a, top_k=3, threshold=0.5)
        self.assertEqual(result.status, "unknown")
        self.assertIsNone(result.best_match)
        self.assertEqual(len(result.matches), 1)

    def test_search_skip_incompatible(self) -> None:
        identity = make_identity("identity-1", "alice")
        feature = make_feature(
            "identity-1", QUERY, feature_id="feature-1", sha256=SHA_B
        )
        store = FakeStore([identity], {"identity-1": [feature]})
        controller = self._controller(FakeRecognizer(make_result(QUERY)), store)
        controller.configure(self._config())
        result = controller.search(
            self.image_a, top_k=3, threshold=0.5, skip_incompatible=True
        )
        self.assertEqual(result.status, "no_compatible_features")
        self.assertEqual(result.skipped_incompatible, 1)
        self.assertEqual(len(result.skip_reasons), 1)

    # ------------------------------------------------------------------
    # feature store management
    # ------------------------------------------------------------------
    def test_list_identities_counts(self) -> None:
        identities = [make_identity("identity-1", "a"), make_identity("identity-2", "b")]
        features = {
            "identity-1": [make_feature("identity-1", QUERY, feature_id="f1")],
            "identity-2": [
                make_feature("identity-2", QUERY, feature_id="f2"),
                make_feature("identity-2", -QUERY, feature_id="f3"),
            ],
        }
        controller = self._controller(FakeRecognizer(), FakeStore(identities, features))
        controller.configure(self._config())
        summaries = controller.list_identities()
        self.assertEqual(
            [(item.identity_id, item.name, item.sample_count) for item in summaries],
            [("identity-1", "a", 1), ("identity-2", "b", 2)],
        )

    def test_create_identity(self) -> None:
        store = FakeStore()
        controller = self._controller(FakeRecognizer(), store)
        controller.configure(self._config())
        identity_id = controller.create_identity("  alice  ")
        self.assertEqual(identity_id, "identity-1")
        self.assertEqual(store.created, ["alice"])

    def test_create_empty_identity_rejected(self) -> None:
        controller = self._controller(FakeRecognizer(), FakeStore())
        controller.configure(self._config())
        with self.assertRaises(InputValidationError):
            controller.create_identity("   ")

    def test_register_face_uses_meta_and_filename(self) -> None:
        store = FakeStore([make_identity("identity-1", "alice")])
        recognizer = FakeRecognizer(
            make_result(QUERY, meta=make_meta(sha256=SHA_B))
        )
        controller = self._controller(recognizer, store)
        controller.configure(self._config())
        result = controller.register_face("identity-1", self.image_a)
        self.assertEqual(result.identity_id, "identity-1")
        self.assertEqual(result.feature_id, "feature-1")
        self.assertAlmostEqual(result.embedding_norm, 1.0, places=5)
        call = store.add_calls[0]
        self.assertEqual(call["checkpoint_sha256"], SHA_B)
        self.assertEqual(call["checkpoint_format_version"], 2)
        self.assertEqual(call["extractor_version"], "c3-v1")
        self.assertEqual(call["source_label"], "a.jpg")

    def test_register_missing_path_rejected(self) -> None:
        store = FakeStore([make_identity("identity-1", "alice")])
        controller = self._controller(FakeRecognizer(), store)
        controller.configure(self._config())
        with self.assertRaises(InputValidationError):
            controller.register_face("identity-1", self.root / "missing.jpg")

    def test_register_missing_identity_propagates(self) -> None:
        controller = self._controller(FakeRecognizer(), FakeStore())
        controller.configure(self._config())
        with self.assertRaises(IdentityNotFoundError):
            controller.register_face("missing", self.image_a)


if __name__ == "__main__":
    unittest.main()

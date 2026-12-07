"""Integration tests for the Stage C5 controller (GUI service layer)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from app.config import AppConfig
from app.controller import RecognitionController
from tests.c4_test_helpers import make_meta, make_result, normalized

QUERY = normalized(0)


class _FakeRecognizer:
    def __init__(self) -> None:
        self.calls = []
        self.closed = False
        self.checkpoint_meta = make_meta()

    def extract_from_image(self, image, *, face_selection="single"):
        self.calls.append((image, face_selection))
        return make_result(QUERY)

    def close(self) -> None:
        self.closed = True


class ControllerIntegrationTest(unittest.TestCase):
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
        self.image_a.write_bytes(b"image")
        self.image_b.write_bytes(b"image")

    def tearDown(self) -> None:
        self._holder.cleanup()

    def _config(self) -> AppConfig:
        return AppConfig(
            checkpoint_path=str(self.checkpoint),
            detector_path=str(self.detector),
            database_path=str(self.database),
            device="cpu",
        )

    def _controller(self) -> RecognitionController:
        return RecognitionController(recognizer_factory=lambda config: _FakeRecognizer())

    def test_controller_full_flow_and_reopen(self) -> None:
        controller = self._controller()
        self.addCleanup(controller.close)
        controller.configure(self._config())
        identity_id = controller.create_identity("alice")
        registered = controller.register_face(identity_id, self.image_a)
        self.assertEqual(registered.identity_id, identity_id)

        identities = controller.list_identities()
        self.assertEqual(len(identities), 1)
        self.assertEqual(identities[0].sample_count, 1)

        search = controller.search(self.image_a, top_k=3, threshold=0.9)
        self.assertEqual(search.status, "matched")
        self.assertEqual(search.best_match.identity_id, identity_id)

        verification = controller.verify(self.image_a, self.image_b, threshold=0.9)
        self.assertTrue(verification.is_match)

        controller.close()
        self.assertFalse(controller.configured)

        reopened = self._controller()
        self.addCleanup(reopened.close)
        reopened.configure(self._config())
        try:
            identities = reopened.list_identities()
            self.assertEqual(len(identities), 1)
            self.assertEqual(identities[0].sample_count, 1)
            search = reopened.search(self.image_a, top_k=3, threshold=0.9)
            self.assertEqual(search.status, "matched")
            self.assertEqual(search.best_match.identity_id, identity_id)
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
    "to run the real C5 GUI-service end-to-end test",
)
class RealC5IntegrationTest(unittest.TestCase):
    def test_real_controller_flow(self) -> None:
        with tempfile.TemporaryDirectory() as holder:
            database = Path(holder) / "real_c5.db"
            config = AppConfig(
                checkpoint_path=_REAL_CHECKPOINT,
                detector_path=_REAL_DETECTOR,
                database_path=str(database),
                device="cpu",
            )
            controller = RecognitionController()
            try:
                status = controller.configure(config)
                self.assertEqual(status.checkpoint_format_version, 2)
                self.assertEqual(status.embedding_dim, 512)

                analysis = controller.analyze_image(_REAL_SAMPLE)
                self.assertEqual(analysis.embedding_dim, 512)
                self.assertAlmostEqual(analysis.embedding_norm, 1.0, places=5)

                identity_id = controller.create_identity("real-c5-demo")
                registered = controller.register_face(identity_id, _REAL_SAMPLE)
                self.assertEqual(registered.identity_id, identity_id)

                identities = controller.list_identities()
                self.assertEqual(len(identities), 1)
                self.assertEqual(identities[0].sample_count, 1)

                search = controller.search(
                    _REAL_SAMPLE, top_k=3, threshold=0.99
                )
                self.assertEqual(search.status, "matched")
                self.assertIsNotNone(search.best_match)
                self.assertEqual(search.best_match.identity_id, identity_id)

                verification = controller.verify(
                    _REAL_SAMPLE, _REAL_SAMPLE, threshold=0.99
                )
                self.assertTrue(verification.is_match)
                self.assertAlmostEqual(verification.similarity, 1.0, places=5)
            finally:
                controller.close()


if __name__ == "__main__":
    unittest.main()

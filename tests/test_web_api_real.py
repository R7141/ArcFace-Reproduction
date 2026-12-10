"""Real-model HTTP API end-to-end test (Stage C5-R2, skipped without weights)."""

from __future__ import annotations

import base64
import io
import mimetypes
import os
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from app.api.config import WebSettings
from app.api.main import create_app
from app.config import AppConfig

_CHECKPOINT = os.environ.get("ARCFACE_C3_CHECKPOINT", "")
_DETECTOR = os.environ.get("ARCFACE_SCRFD_MODEL", "")
_SAMPLE = os.environ.get("ARCFACE_C3_FACE_SAMPLE", "")


def _ready() -> bool:
    return all(
        value and Path(value).is_file()
        for value in (_CHECKPOINT, _DETECTOR, _SAMPLE)
    )


@unittest.skipUnless(
    _ready(),
    "set ARCFACE_C3_CHECKPOINT, ARCFACE_SCRFD_MODEL and "
    "ARCFACE_C3_FACE_SAMPLE to run the real Web API test",
)
class RealWebApiTest(unittest.TestCase):
    def test_real_web_flow(self) -> None:
        with tempfile.TemporaryDirectory() as holder:
            root = Path(holder)
            database = root / "features.db"
            uploads = root / "uploads"
            settings = WebSettings(
                mode="local",
                app_config=AppConfig(
                    checkpoint_path=_CHECKPOINT,
                    detector_path=_DETECTOR,
                    database_path=str(database),
                    device="cpu",
                ),
                device="cpu",
                temp_dir=str(uploads),
            )
            app = create_app(settings)
            sample = Path(_SAMPLE)
            data = sample.read_bytes()
            content_type = mimetypes.guess_type(sample.name)[0] or "image/png"
            files = {"file": (sample.name, data, content_type)}

            with TestClient(app) as client:
                health = client.get("/api/health")
                self.assertEqual(health.status_code, 200)
                self.assertEqual(health.json()["data"]["status"], "ok")

                analyzed = client.post("/api/images/analyze", files=files)
                self.assertEqual(analyzed.status_code, 200, analyzed.text)
                analysis = analyzed.json()["data"]
                self.assertEqual(analysis["embedding_dim"], 512)
                self.assertEqual(len(analysis["landmarks"]), 5)
                aligned = Image.open(
                    io.BytesIO(
                        base64.b64decode(analysis["aligned_image_base64"])
                    )
                )
                self.assertEqual(aligned.size, (112, 112))

                created = client.post("/api/identities", json={"name": "real-web"})
                self.assertEqual(created.status_code, 200, created.text)
                identity_id = created.json()["data"]["identity_id"]

                registered = client.post(
                    f"/api/identities/{identity_id}/register", files=files
                )
                self.assertEqual(registered.status_code, 200, registered.text)
                self.assertEqual(
                    registered.json()["data"]["embedding_dim"], 512
                )

                identities = client.get("/api/identities")
                self.assertEqual(identities.status_code, 200)
                self.assertEqual(identities.json()["data"]["count"], 1)

                stats = client.get("/api/feature-store/stats")
                self.assertEqual(stats.status_code, 200)
                self.assertEqual(stats.json()["data"]["identity_count"], 1)
                self.assertEqual(stats.json()["data"]["feature_count"], 1)

                search = client.post(
                    "/api/recognition/search",
                    files={"image": (sample.name, data, content_type)},
                    data={"top_k": "3", "threshold": "0.99"},
                )
                self.assertEqual(search.status_code, 200, search.text)
                search_data = search.json()["data"]
                self.assertEqual(search_data["status"], "matched")
                self.assertEqual(
                    search_data["best_match"]["identity_id"], identity_id
                )
                self.assertGreaterEqual(search_data["best_match"]["score"], 0.99)

                verify = client.post(
                    "/api/recognition/verify",
                    files={
                        "image_a": (sample.name, data, content_type),
                        "image_b": (sample.name, data, content_type),
                    },
                    data={"threshold": "0.99"},
                )
                self.assertEqual(verify.status_code, 200, verify.text)
                verify_data = verify.json()["data"]
                self.assertTrue(verify_data["is_match"])
                self.assertGreaterEqual(verify_data["similarity"], 0.99)

            self.assertEqual(
                [path for path in uploads.glob("*") if path.is_file()], []
            )


if __name__ == "__main__":
    unittest.main()

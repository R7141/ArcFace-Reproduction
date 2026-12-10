"""R6-B: real WebFaceService initialization-failure API tests."""

from __future__ import annotations

import io
import logging
import unittest

from fastapi.testclient import TestClient
from PIL import Image

from app.api.config import WebSettings
from app.api.main import create_app
from app.services import WebFaceService

PNG = None


def _png() -> bytes:
    global PNG
    if PNG is None:
        buffer = io.BytesIO()
        Image.new("RGB", (16, 16), (20, 30, 40)).save(buffer, format="PNG")
        PNG = buffer.getvalue()
    return PNG


def _logger() -> logging.Logger:
    logger = logging.getLogger("test.web.not_ready")
    logger.handlers = [logging.NullHandler()]
    logger.propagate = False
    return logger


class ServiceInitializationFailureApiTest(unittest.TestCase):
    def setUp(self) -> None:
        # Real WebFaceService with no AppConfig: start() records a degraded
        # status and never creates a controller.
        self.service = WebFaceService(None, logger=_logger())
        self.app = create_app(
            WebSettings(mode="local", app_config=None), self.service
        )
        self.client_context = TestClient(self.app)
        self.client = self.client_context.__enter__()

    def tearDown(self) -> None:
        self.client_context.__exit__(None, None, None)

    def _assert_not_ready(self, response) -> None:
        self.assertEqual(response.status_code, 503, response.text)
        self.assertEqual(response.json()["error"]["code"], "SERVICE_NOT_READY")

    def test_health_is_degraded_without_sensitive_details(self) -> None:
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()["data"]
        self.assertEqual(data["status"], "degraded")
        self.assertFalse(data["configured"])
        self.assertFalse(data["model_loaded"])
        self.assertFalse(data["database_loaded"])
        body = response.text
        self.assertNotIn("Traceback", body)
        self.assertNotIn("C:\\", body)
        self.assertNotIn("A:/", body)

    def test_business_endpoints_return_503(self) -> None:
        png = _png()
        upload = {"file": ("face.png", png, "image/png")}
        two = {
            "image_a": ("a.png", png, "image/png"),
            "image_b": ("b.png", png, "image/png"),
        }
        cases = [
            ("analyze", self.client.post("/api/images/analyze", files=upload)),
            ("list", self.client.get("/api/identities")),
            (
                "create",
                self.client.post("/api/identities", json={"name": "alice"}),
            ),
            (
                "register",
                self.client.post("/api/identities/id-1/register", files=upload),
            ),
            (
                "verify",
                self.client.post(
                    "/api/recognition/verify",
                    files=two,
                    data={"threshold": "0.5"},
                ),
            ),
            (
                "search",
                self.client.post(
                    "/api/recognition/search",
                    files={"image": ("q.png", png, "image/png")},
                    data={"top_k": "5", "threshold": "0.5"},
                ),
            ),
            ("stats", self.client.get("/api/feature-store/stats")),
        ]
        for name, response in cases:
            with self.subTest(endpoint=name):
                self._assert_not_ready(response)

    def test_service_methods_raise_not_configured(self) -> None:
        from app.errors import NotConfiguredError

        self.service.start()
        with self.assertRaises(NotConfiguredError):
            self.service.list_identities()
        with self.assertRaises(NotConfiguredError):
            self.service.analyze_image("missing.png")
        with self.assertRaises(NotConfiguredError):
            self.service.feature_stats()


if __name__ == "__main__":
    unittest.main()

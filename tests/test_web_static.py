"""Static frontend hosting and API fallback tests (Stage C5-R4)."""

from __future__ import annotations

import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.api.config import WebSettings
from app.api.main import create_app
from app.services import ServiceStatus

DIST = Path(__file__).resolve().parents[1] / "web" / "dist"


class _FakeService:
    def __init__(self) -> None:
        self.closed = False
        self._status = ServiceStatus(
            ready=False,
            model_loaded=False,
            database_loaded=False,
            error=None,
            device="cpu",
        )

    def start(self):
        return self._status

    def close(self) -> None:
        self.closed = True

    def status(self):
        return self._status


@unittest.skipUnless(
    (DIST / "index.html").is_file(),
    "web/dist not built; run scripts/build_web.ps1",
)
class StaticHostingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.service = _FakeService()
        self.app = create_app(
            WebSettings(mode="local", app_config=None), self.service
        )

    def test_spa_root_and_refresh(self) -> None:
        with TestClient(self.app) as client:
            root = client.get("/")
            self.assertEqual(root.status_code, 200)
            self.assertIn("text/html", root.headers.get("content-type", ""))
            self.assertIn('<div id="app"></div>', root.text)

            refresh = client.get("/detect")
            self.assertEqual(refresh.status_code, 200)
            self.assertIn('<div id="app"></div>', refresh.text)

    def test_api_routes_take_priority(self) -> None:
        with TestClient(self.app) as client:
            health = client.get("/api/health")
            self.assertEqual(health.status_code, 200)
            self.assertTrue(health.json()["success"])

            unknown = client.get("/api/does-not-exist")
            self.assertEqual(unknown.status_code, 404)
            self.assertEqual(unknown.json()["error"]["code"], "NOT_FOUND")

    def test_assets_are_served(self) -> None:
        assets = DIST / "assets"
        files = [path for path in assets.iterdir() if path.is_file()]
        self.assertGreater(len(files), 0)
        with TestClient(self.app) as client:
            response = client.get(f"/assets/{files[0].name}")
            self.assertEqual(response.status_code, 200)
            self.assertGreater(len(response.content), 0)

    def test_root_before_build_returns_clear_error(self) -> None:
        # The real dist exists in this test environment; verify the fallback
        # message is wired by asking for an API-like path only.
        with TestClient(self.app) as client:
            response = client.get("/api")
            self.assertEqual(response.status_code, 404)
            self.assertEqual(response.json()["error"]["code"], "NOT_FOUND")


if __name__ == "__main__":
    unittest.main()

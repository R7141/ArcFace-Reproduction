"""Demo manifest and demo-data serving tests (Stage C5-R5)."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from app.api.config import WebSettings
from app.api.main import create_app
from app.api.routes import demo as demo_route
from app.services import ServiceStatus

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_ROOT = REPO_ROOT / "demo_data"
MANIFEST = DEMO_ROOT / "manifest.example.json"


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


class DemoManifestTest(unittest.TestCase):
    def setUp(self) -> None:
        self.app = create_app(
            WebSettings(mode="local", app_config=None), _FakeService()
        )

    def test_manifest_example_is_valid(self) -> None:
        data = json.loads(MANIFEST.read_text(encoding="utf-8"))
        self.assertEqual(len(data["identities"]), 3)
        self.assertEqual(len(data["unknown"]["images"]), 3)
        for group in [*data["identities"], data["unknown"]]:
            self.assertEqual(len(group["images"]), 3)
            for relative in group["images"]:
                self.assertNotIn("..", Path(relative).parts)
                self.assertFalse(Path(relative).is_absolute())

    def test_manifest_api(self) -> None:
        temp_manifest = {
            "identities": [
                {
                    "id": f"temp_{letter}",
                    "name": f"Temp {letter.upper()}",
                    "images": [
                        f"temp/{letter}1.jpg",
                        f"temp/{letter}2.jpg",
                        f"temp/{letter}3.jpg",
                    ],
                }
                for letter in ("a", "b", "c")
            ],
            "unknown": {
                "id": "temp_unknown",
                "name": "Temp Unknown",
                "images": ["temp/u1.jpg", "temp/u2.jpg", "temp/u3.jpg"],
            },
        }
        with tempfile.TemporaryDirectory() as holder:
            root = Path(holder)
            (root / "manifest.json").write_text(
                json.dumps(temp_manifest), encoding="utf-8"
            )
            with patch.object(demo_route, "_DEMO_ROOT", root):
                with TestClient(self.app) as client:
                    response = client.get("/api/demo/manifest")
                    self.assertEqual(response.status_code, 200)
                    data = response.json()["data"]
                    self.assertEqual(data["source"], "manifest.json")
                    self.assertEqual(len(data["identities"]), 3)
                    self.assertEqual(
                        [item["name"] for item in data["identities"]],
                        ["Temp A", "Temp B", "Temp C"],
                    )
                    self.assertIsNotNone(data["unknown"])
                    self.assertEqual(
                        len(data["unknown"]["images"]), 3
                    )
                    first = data["identities"][0]["images"][0]
                    self.assertTrue(first["url"].startswith("/demo-data/"))
                    self.assertEqual(first["name"], "a1.jpg")
                    self.assertEqual(first["path"], "temp/a1.jpg")

    def test_missing_demo_image_and_traversal(self) -> None:
        with TestClient(self.app) as client:
            missing = client.get("/demo-data/does-not-exist.jpg")
            self.assertEqual(missing.status_code, 404)
            self.assertEqual(
                missing.json()["error"]["code"], "DEMO_IMAGE_NOT_FOUND"
            )
            traversal = client.get(
                "/demo-data/%2E%2E%2F%2E%2E%2FREADME.md"
            )
            self.assertEqual(traversal.status_code, 404)
            non_image = client.get("/demo-data/README.md")
            self.assertEqual(non_image.status_code, 404)

    def test_existing_demo_image_is_served(self) -> None:
        buffer = io.BytesIO()
        Image.new("RGB", (8, 8), (10, 20, 30)).save(buffer, format="PNG")
        handle = tempfile.NamedTemporaryFile(
            prefix="_test_demo_", suffix=".png", dir=DEMO_ROOT, delete=False
        )
        path = Path(handle.name)
        try:
            handle.write(buffer.getvalue())
            handle.close()
            with TestClient(self.app) as client:
                response = client.get(f"/demo-data/{path.name}")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers.get("content-type"), "image/png")
        finally:
            path.unlink(missing_ok=True)


class DemoAuthTest(unittest.TestCase):
    def setUp(self) -> None:
        buffer = io.BytesIO()
        Image.new("RGB", (8, 8), (1, 2, 3)).save(buffer, format="PNG")
        handle = tempfile.NamedTemporaryFile(
            prefix="_test_demo_auth_", suffix=".png", dir=DEMO_ROOT, delete=False
        )
        self.image_path = Path(handle.name)
        handle.write(buffer.getvalue())
        handle.close()
        self.settings = WebSettings(
            mode="lan", token="secret-token", app_config=None
        )
        self.app = create_app(self.settings, _FakeService())

    def tearDown(self) -> None:
        self.image_path.unlink(missing_ok=True)

    def test_lan_manifest_requires_token(self) -> None:
        with TestClient(self.app) as client:
            self.assertEqual(client.get("/api/demo/manifest").status_code, 401)
            self.assertEqual(
                client.get(
                    "/api/demo/manifest",
                    headers={"Authorization": "Bearer secret-token"},
                ).status_code,
                200,
            )

    def test_lan_demo_image_requires_token(self) -> None:
        url = f"/demo-data/{self.image_path.name}"
        with TestClient(self.app) as client:
            self.assertEqual(client.get(url).status_code, 401)
            self.assertEqual(
                client.get(url, headers={"Authorization": "Bearer wrong"}).status_code,
                401,
            )
            self.assertEqual(
                client.get(
                    url, headers={"Authorization": "Bearer secret-token"}
                ).status_code,
                200,
            )
            self.assertEqual(
                client.get(url, headers={"X-API-Token": "secret-token"}).status_code,
                200,
            )

    def test_lan_missing_image_with_token_is_404(self) -> None:
        with TestClient(self.app) as client:
            response = client.get(
                "/demo-data/does-not-exist.jpg",
                headers={"Authorization": "Bearer secret-token"},
            )
        self.assertEqual(response.status_code, 404)
        self.assertEqual(
            response.json()["error"]["code"], "DEMO_IMAGE_NOT_FOUND"
        )


if __name__ == "__main__":
    unittest.main()

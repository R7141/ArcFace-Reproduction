"""HTTP API tests for the Stage C5-R2 backend."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from app.api.config import WebSettings
from app.api.main import create_app
from app.controller import (
    IdentitySummary,
    ImageAnalysis,
    RegistrationResult,
)
from app.errors import ConfigError, NotConfiguredError
from app.services import ServiceStatus
from face_pipeline import NoFaceDetectedError
from recognition import (
    SearchMatch,
    SearchResult,
    ThresholdError,
    VerificationResult,
)
from tests.c4_test_helpers import make_meta, normalized

META = make_meta()
QUERY = normalized(0)


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), (180, 100, 60)).save(buffer, format="PNG")
    return buffer.getvalue()


class FakeWebService:
    def __init__(self) -> None:
        self.started = False
        self.closed = False
        self.fail_with: BaseException | None = None
        self.search_result: SearchResult | None = None
        self._status = ServiceStatus(
            ready=True,
            model_loaded=True,
            database_loaded=True,
            error=None,
            device="cpu",
            checkpoint_sha256=META.sha256,
            checkpoint_format_version=2,
            embedding_dim=512,
            extractor_version="c3-v1",
        )

    def start(self) -> ServiceStatus:
        self.started = True
        return self._status

    def close(self) -> None:
        self.closed = True

    def status(self) -> ServiceStatus:
        return self._status

    def _raise(self) -> None:
        if self.fail_with is not None:
            raise self.fail_with

    def analyze_image(self, path):
        self._raise()
        return ImageAnalysis(
            aligned_image=Image.new("RGB", (112, 112), (10, 20, 30)),
            bbox=(1.0, 2.0, 30.0, 40.0),
            landmarks=[[1.0, 2.0]] * 5,
            det_score=0.9,
            embedding_dim=512,
            embedding_norm=1.0,
            checkpoint_sha256_prefix=META.sha256[:12],
            checkpoint_format_version=2,
            extractor_version="c3-v1",
        )

    def verify(self, image_a, image_b, *, threshold):
        self._raise()
        return VerificationResult(
            similarity=1.0,
            threshold=float(threshold),
            is_match=True,
            checkpoint_sha256=META.sha256,
            checkpoint_format_version=2,
            extractor_version="c3-v1",
        )

    def search(self, image, *, top_k=5, threshold, skip_incompatible=False):
        self._raise()
        if self.search_result is not None:
            return self.search_result
        match = SearchMatch("id-1", "alice", 1.0, 1)
        return SearchResult(
            status="matched",
            matches=(match,),
            best_match=match,
            threshold=float(threshold),
            top_k=int(top_k),
            checkpoint_sha256=META.sha256,
            checkpoint_format_version=2,
            extractor_version="c3-v1",
            total_features=1,
            compatible_features=1,
            skipped_incompatible=0,
            skip_reasons=(),
        )

    def list_identities(self):
        self._raise()
        return [IdentitySummary("id-1", "alice", 1)]

    def create_identity(self, name):
        self._raise()
        return "id-1"

    def register_face(self, identity_id, path):
        self._raise()
        return RegistrationResult(identity_id, "feature-1", 0.9, 512, 1.0)

    def feature_stats(self):
        self._raise()
        return {
            "identity_count": 1,
            "feature_count": 1,
            "embedding_dim": 512,
            "normalization": "l2",
        }


class WebApiTest(unittest.TestCase):
    def setUp(self) -> None:
        self._holder = tempfile.TemporaryDirectory()
        self.temp_dir = Path(self._holder.name) / "uploads"
        self.settings = WebSettings(
            mode="local",
            app_config=None,
            device="cpu",
            temp_dir=str(self.temp_dir),
            cors_origins=("http://localhost:5173",),
        )
        self.service = FakeWebService()
        self.app = create_app(self.settings, self.service)
        self.client_context = TestClient(self.app)
        self.client = self.client_context.__enter__()

    def tearDown(self) -> None:
        self.client_context.__exit__(None, None, None)
        self._holder.cleanup()

    def _upload(self, name="face.png", content_type="image/png", data=None):
        return {"file": (name, data if data is not None else _png_bytes(), content_type)}

    def _temp_files(self):
        if not self.temp_dir.exists():
            return []
        return [path for path in self.temp_dir.iterdir() if path.is_file()]

    # ------------------------------------------------------------------
    # health / system
    # ------------------------------------------------------------------
    def test_health(self) -> None:
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["success"])
        self.assertEqual(body["data"]["status"], "ok")
        self.assertTrue(body["data"]["model_loaded"])
        self.assertTrue(body["data"]["database_loaded"])

    def test_system_info(self) -> None:
        response = self.client.get("/api/system/info")
        self.assertEqual(response.status_code, 200)
        data = response.json()["data"]
        self.assertEqual(data["project_name"], "ArcFace-Reproduction")
        self.assertEqual(data["mode"], "local")
        self.assertEqual(data["embedding_dim"], 512)
        self.assertEqual(data["database_status"], "ready")
        self.assertIn("access_url", data)
        self.assertNotIn("0.0.0.0", data["access_url"])

    def test_system_info_degraded_is_clear(self) -> None:
        self.service._status = ServiceStatus(
            ready=False,
            model_loaded=False,
            database_loaded=False,
            error="模型或数据库初始化失败，请检查服务器配置与日志。",
            device="cpu",
        )
        response = self.client.get("/api/system/info")
        self.assertEqual(response.status_code, 200)
        data = response.json()["data"]
        self.assertFalse(data["model_loaded"])
        self.assertFalse(data["database_loaded"])
        self.assertEqual(data["database_status"], "unavailable")

    # ------------------------------------------------------------------
    # images
    # ------------------------------------------------------------------
    def test_analyze_image(self) -> None:
        response = self.client.post("/api/images/analyze", files=self._upload())
        self.assertEqual(response.status_code, 200)
        data = response.json()["data"]
        self.assertEqual(data["embedding_dim"], 512)
        self.assertEqual(len(data["landmarks"]), 5)
        self.assertEqual(data["aligned_image_mime"], "image/png")
        self.assertGreater(len(data["aligned_image_base64"]), 0)
        self.assertEqual(self._temp_files(), [])

    def test_analyze_invalid_image(self) -> None:
        response = self.client.post(
            "/api/images/analyze",
            files=self._upload(data=b"not-an-image"),
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "INVALID_IMAGE")

    def test_analyze_unsupported_mime(self) -> None:
        response = self.client.post(
            "/api/images/analyze",
            files=self._upload(content_type="text/plain"),
        )
        self.assertEqual(response.status_code, 415)
        self.assertEqual(
            response.json()["error"]["code"], "UNSUPPORTED_MEDIA_TYPE"
        )

    def test_analyze_oversized_upload(self) -> None:
        settings = WebSettings(
            mode="local",
            app_config=None,
            max_upload_bytes=1024,
            temp_dir=str(self.temp_dir),
        )
        app = create_app(settings, FakeWebService())
        with TestClient(app) as client:
            response = client.post(
                "/api/images/analyze",
                files=self._upload(data=b"x" * 2048),
            )
        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.json()["error"]["code"], "IMAGE_TOO_LARGE")

    def test_no_face_error_mapping(self) -> None:
        self.service.fail_with = NoFaceDetectedError("no face")
        response = self.client.post("/api/images/analyze", files=self._upload())
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error"]["code"], "FACE_NOT_FOUND")
        self.assertEqual(self._temp_files(), [])

    def test_lan_mode_requires_configured_token(self) -> None:
        self.assertEqual(WebSettings(mode="LAN", token="secret").mode, "lan")
        with self.assertRaises(ConfigError):
            WebSettings(mode="lan", token=None).validate()
        with self.assertRaises(ConfigError):
            WebSettings(mode="lan", token="   ").validate()

    def test_not_configured_error_mapping(self) -> None:
        self.service.fail_with = NotConfiguredError("not ready")
        response = self.client.get("/api/identities")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error"]["code"], "SERVICE_NOT_READY")

    # ------------------------------------------------------------------
    # identities
    # ------------------------------------------------------------------
    def test_identity_list_and_create(self) -> None:
        response = self.client.get("/api/identities")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["data"]["count"], 1)
        self.assertEqual(response.json()["data"]["identities"][0]["name"], "alice")

        response = self.client.post("/api/identities", json={"name": "bob"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["data"]["identity_id"], "id-1")

    def test_create_identity_validation(self) -> None:
        response = self.client.post("/api/identities", json={"name": ""})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error"]["code"], "INVALID_REQUEST")

    def test_register_face(self) -> None:
        response = self.client.post(
            "/api/identities/id-1/register", files=self._upload()
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()["data"]
        self.assertEqual(data["identity_id"], "id-1")
        self.assertEqual(data["feature_id"], "feature-1")
        self.assertEqual(self._temp_files(), [])

    # ------------------------------------------------------------------
    # recognition
    # ------------------------------------------------------------------
    def test_verify(self) -> None:
        response = self.client.post(
            "/api/recognition/verify",
            files={
                "image_a": ("a.png", _png_bytes(), "image/png"),
                "image_b": ("b.png", _png_bytes(), "image/png"),
            },
            data={"threshold": "0.5"},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()["data"]
        self.assertTrue(data["is_match"])
        self.assertEqual(data["similarity"], 1.0)
        self.assertEqual(data["threshold"], 0.5)
        self.assertEqual(self._temp_files(), [])

    def test_verify_missing_threshold(self) -> None:
        response = self.client.post(
            "/api/recognition/verify",
            files={
                "image_a": ("a.png", _png_bytes(), "image/png"),
                "image_b": ("b.png", _png_bytes(), "image/png"),
            },
        )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error"]["code"], "INVALID_REQUEST")

    def test_search(self) -> None:
        response = self.client.post(
            "/api/recognition/search",
            files={"image": ("q.png", _png_bytes(), "image/png")},
            data={"top_k": "3", "threshold": "0.5"},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()["data"]
        self.assertEqual(data["status"], "matched")
        self.assertEqual(data["best_match"]["identity_id"], "id-1")
        self.assertEqual(data["top_k"], 3)
        self.assertGreaterEqual(data["elapsed_ms"], 0.0)
        self.assertEqual(self._temp_files(), [])

    def test_search_unknown_and_no_compatible(self) -> None:
        match = SearchMatch("id-1", "alice", -1.0, 1)
        self.service.search_result = SearchResult(
            status="unknown",
            matches=(match,),
            best_match=None,
            threshold=0.5,
            top_k=5,
            checkpoint_sha256=META.sha256,
            checkpoint_format_version=2,
            extractor_version="c3-v1",
            total_features=1,
            compatible_features=1,
            skipped_incompatible=0,
            skip_reasons=(),
        )
        response = self.client.post(
            "/api/recognition/search",
            files={"image": ("q.png", _png_bytes(), "image/png")},
            data={"top_k": "5", "threshold": "0.5"},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()["data"]
        self.assertEqual(data["status"], "unknown")
        self.assertIsNone(data["best_match"])
        self.assertEqual(len(data["matches"]), 1)

        self.service.search_result = SearchResult(
            status="no_compatible_features",
            matches=(),
            best_match=None,
            threshold=0.5,
            top_k=5,
            checkpoint_sha256=META.sha256,
            checkpoint_format_version=2,
            extractor_version="c3-v1",
            total_features=1,
            compatible_features=0,
            skipped_incompatible=1,
            skip_reasons=("feature f-1: checkpoint_sha256 mismatch",),
        )
        response = self.client.post(
            "/api/recognition/search",
            files={"image": ("q.png", _png_bytes(), "image/png")},
            data={"top_k": "5", "threshold": "0.5", "skip_incompatible": "true"},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()["data"]
        self.assertEqual(data["status"], "no_compatible_features")
        self.assertIsNone(data["best_match"])
        self.assertEqual(data["skipped_incompatible"], 1)
        self.assertEqual(len(data["skip_reasons"]), 1)

    def test_verify_threshold_error_mapping(self) -> None:
        self.service.fail_with = ThresholdError("bad threshold")
        response = self.client.post(
            "/api/recognition/verify",
            files={
                "image_a": ("a.png", _png_bytes(), "image/png"),
                "image_b": ("b.png", _png_bytes(), "image/png"),
            },
            data={"threshold": "2.0"},
        )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error"]["code"], "INVALID_THRESHOLD")

    def test_feature_store_stats(self) -> None:
        response = self.client.get("/api/feature-store/stats")
        self.assertEqual(response.status_code, 200)
        data = response.json()["data"]
        self.assertEqual(data["identity_count"], 1)
        self.assertEqual(data["feature_count"], 1)
        self.assertEqual(data["embedding_dim"], 512)

    # ------------------------------------------------------------------
    # auth / CORS
    # ------------------------------------------------------------------
    def test_lan_mode_requires_token(self) -> None:
        settings = WebSettings(mode="lan", token="secret-token", app_config=None)
        app = create_app(settings, FakeWebService())
        with TestClient(app) as client:
            self.assertEqual(client.get("/api/health").status_code, 200)
            self.assertEqual(client.get("/api/identities").status_code, 401)
            self.assertEqual(
                client.get(
                    "/api/identities",
                    headers={"Authorization": "Bearer wrong"},
                ).status_code,
                401,
            )
            self.assertEqual(
                client.get(
                    "/api/identities",
                    headers={"Authorization": "Bearer secret-token"},
                ).status_code,
                200,
            )
            self.assertEqual(
                client.get(
                    "/api/identities",
                    headers={"X-API-Token": "secret-token"},
                ).status_code,
                200,
            )

    def test_cors_preflight(self) -> None:
        response = self.client.options(
            "/api/identities",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "GET",
            },
        )
        self.assertIn(response.status_code, (200, 204))
        self.assertEqual(
            response.headers.get("access-control-allow-origin"),
            "http://localhost:5173",
        )


if __name__ == "__main__":
    unittest.main()

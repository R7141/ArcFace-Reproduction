"""FastAPI application factory and lifecycle (Stage C5-R2)."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.errors import AppError
from app.services import RecognitionSettingsStore, WebFaceService
from face_pipeline import FacePipelineError
from feature_store import FeatureStoreError
from inference import InferenceError
from recognition import RecognitionError

from .config import WebSettings
from .dependencies import require_auth
from .errors import ApiError, error_payload, to_api_error
from .routes import (
    demo,
    feature_store,
    health,
    identities,
    images,
    recognition,
    settings as settings_routes,
    system,
)

__all__ = ["create_app"]

_LOGGER = logging.getLogger("app.api")
_FRONTEND_DIST = Path(__file__).resolve().parents[2] / "web" / "dist"


def create_app(
    settings: WebSettings | None = None,
    service: WebFaceService | None = None,
) -> FastAPI:
    settings = settings or WebSettings.from_env()
    settings.validate()
    recognition_settings = (
        RecognitionSettingsStore(settings.app_config.database_path)
        if settings.app_config is not None
        else None
    )
    service = service or WebFaceService(
        settings.app_config,
        device=settings.device,
        settings_store=recognition_settings,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        service.start()
        try:
            yield
        finally:
            service.close()

    app = FastAPI(
        title="ArcFace-Reproduction Web API",
        version="c5-r2",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.web_service = service
    app.state.recognition_settings = recognition_settings

    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_origins),
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    app.include_router(health.router)
    for router in (
        system.router,
        images.router,
        identities.router,
        recognition.router,
        feature_store.router,
        settings_routes.router,
    ):
        app.include_router(router, dependencies=[Depends(require_auth)])
    app.include_router(demo.manifest_router, dependencies=[Depends(require_auth)])
    app.include_router(demo.asset_router, dependencies=[Depends(require_auth)])

    frontend_assets = _FRONTEND_DIST / "assets"
    if frontend_assets.is_dir():
        app.mount(
            "/assets",
            StaticFiles(directory=frontend_assets),
            name="web-assets",
        )

    @app.get("/{full_path:path}", include_in_schema=False)
    def _spa_fallback(full_path: str) -> FileResponse:
        if full_path == "api" or full_path.startswith("api/"):
            raise ApiError(404, "NOT_FOUND", "API 路径不存在")
        root = _FRONTEND_DIST.resolve()
        if full_path:
            candidate = (_FRONTEND_DIST / full_path).resolve()
            if root in candidate.parents and candidate.is_file():
                return FileResponse(candidate)
        index = _FRONTEND_DIST / "index.html"
        if index.is_file():
            return FileResponse(index)
        raise ApiError(
            503,
            "FRONTEND_NOT_BUILT",
            "前端尚未构建，请先运行 scripts/build_web.ps1",
        )

    @app.exception_handler(ApiError)
    async def _api_error_handler(_request: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=error_payload(exc),
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        _LOGGER.info("request validation failed with %d error(s)", len(exc.errors()))
        return JSONResponse(
            status_code=422,
            content={
                "success": False,
                "error": {
                    "code": "INVALID_REQUEST",
                    "message": "请求参数或文件字段无效",
                },
            },
        )

    async def _domain_error_handler(
        _request: Request, exc: Exception
    ) -> JSONResponse:
        api_error = to_api_error(exc)
        if api_error.status_code >= 500:
            _LOGGER.error(
                "domain API error: %s: %s", type(exc).__name__, exc
            )
        else:
            _LOGGER.warning("API error: %s: %s", type(exc).__name__, exc)
        return JSONResponse(
            status_code=api_error.status_code,
            content=error_payload(api_error),
            headers=api_error.headers,
        )

    for exception_type in (
        AppError,
        FacePipelineError,
        InferenceError,
        FeatureStoreError,
        RecognitionError,
    ):
        app.add_exception_handler(exception_type, _domain_error_handler)

    @app.exception_handler(Exception)
    async def _unhandled_error_handler(
        _request: Request, exc: Exception
    ) -> JSONResponse:
        api_error = to_api_error(exc)
        if api_error.status_code >= 500:
            _LOGGER.exception("unhandled API error")
        else:
            _LOGGER.warning("API error: %s: %s", type(exc).__name__, exc)
        return JSONResponse(
            status_code=api_error.status_code,
            content=error_payload(api_error),
            headers=api_error.headers,
        )

    return app

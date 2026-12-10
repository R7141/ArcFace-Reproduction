"""FastAPI dependencies: settings, service and LAN authentication."""

from __future__ import annotations

import secrets

from fastapi import Request

from app.services import RecognitionSettingsStore, WebFaceService

from .config import WebSettings
from .errors import ApiError

__all__ = [
    "get_recognition_settings",
    "get_service",
    "get_settings",
    "require_auth",
]


def get_settings(request: Request) -> WebSettings:
    settings = getattr(request.app.state, "settings", None)
    if settings is None:
        raise ApiError(503, "SERVICE_CONFIG_ERROR", "服务配置不可用")
    return settings


def get_service(request: Request) -> WebFaceService:
    service = getattr(request.app.state, "web_service", None)
    if service is None or service.closed:
        raise ApiError(503, "SERVICE_NOT_READY", "服务尚未初始化或已关闭")
    return service


def get_recognition_settings(request: Request) -> RecognitionSettingsStore:
    store = getattr(request.app.state, "recognition_settings", None)
    if store is None:
        raise ApiError(
            503,
            "SETTINGS_UNAVAILABLE",
            "识别设置不可用；服务未配置数据库",
        )
    return store


def require_auth(request: Request) -> None:
    settings = get_settings(request)
    if settings.mode != "lan":
        return
    expected = settings.token or ""
    authorization = request.headers.get("Authorization", "").strip()
    if authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()
    else:
        provided = request.headers.get("X-API-Token", "").strip()
    if not provided or not expected or not secrets.compare_digest(provided, expected):
        raise ApiError(
            401,
            "UNAUTHORIZED",
            "缺少或无效的访问令牌",
            headers={"WWW-Authenticate": "Bearer"},
        )

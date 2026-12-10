"""Demo-data manifest and image serving endpoints (Stage C5-R5)."""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
from urllib.parse import quote

from fastapi import APIRouter
from fastapi.responses import FileResponse

from ..errors import ApiError

__all__ = ["asset_router", "manifest_router"]

_DEMO_ROOT = Path(__file__).resolve().parents[3] / "demo_data"
_MANIFEST_CANDIDATES = ("manifest.json", "manifest.example.json")
_ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

manifest_router = APIRouter(prefix="/api", tags=["demo"])
asset_router = APIRouter(tags=["demo-assets"])


def _safe_relative(value: object) -> PurePosixPath | None:
    if not isinstance(value, str) or not value.strip():
        return None
    relative = PurePosixPath(value.replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts:
        return None
    if relative.suffix.lower() not in _ALLOWED_SUFFIXES:
        return None
    return relative


def _safe_path(relative: PurePosixPath) -> Path:
    root = _DEMO_ROOT.resolve()
    candidate = (_DEMO_ROOT / Path(*relative.parts)).resolve()
    if root not in candidate.parents:
        raise ApiError(404, "DEMO_IMAGE_NOT_FOUND", "演示图片不存在")
    return candidate


def _load_manifest() -> tuple[Path, dict]:
    path = next(
        (_DEMO_ROOT / name for name in _MANIFEST_CANDIDATES if (_DEMO_ROOT / name).is_file()),
        None,
    )
    if path is None:
        raise ApiError(
            404,
            "DEMO_MANIFEST_NOT_FOUND",
            "演示清单不存在；请查看 demo_data/README.md",
        )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ApiError(500, "DEMO_MANIFEST_INVALID", "演示清单无法读取") from exc
    if not isinstance(data, dict):
        raise ApiError(500, "DEMO_MANIFEST_INVALID", "演示清单格式无效")
    return path, data


def _build_group(raw: object) -> dict:
    if not isinstance(raw, dict):
        raise ApiError(500, "DEMO_MANIFEST_INVALID", "演示身份格式无效")
    group_id = raw.get("id")
    name = raw.get("name")
    images = raw.get("images")
    if not isinstance(group_id, str) or not group_id.strip():
        raise ApiError(500, "DEMO_MANIFEST_INVALID", "演示身份 id 无效")
    if not isinstance(name, str) or not name.strip():
        raise ApiError(500, "DEMO_MANIFEST_INVALID", "演示身份 name 无效")
    if not isinstance(images, list):
        raise ApiError(500, "DEMO_MANIFEST_INVALID", "演示 images 必须是列表")
    items = []
    for value in images:
        relative = _safe_relative(value)
        if relative is None:
            raise ApiError(500, "DEMO_MANIFEST_INVALID", "演示图片路径无效")
        path_text = str(relative)
        items.append(
            {
                "name": relative.name,
                "path": path_text,
                "url": "/demo-data/" + quote(path_text, safe="/"),
            }
        )
    return {"id": group_id.strip(), "name": name.strip(), "images": items}


@manifest_router.get("/demo/manifest")
def demo_manifest() -> dict:
    path, data = _load_manifest()
    identities_raw = data.get("identities")
    if not isinstance(identities_raw, list):
        raise ApiError(500, "DEMO_MANIFEST_INVALID", "identities 必须是列表")
    identities = [_build_group(item) for item in identities_raw]
    unknown_raw = data.get("unknown")
    unknown = _build_group(unknown_raw) if unknown_raw is not None else None
    return {
        "success": True,
        "data": {
            "source": path.name,
            "identities": identities,
            "unknown": unknown,
        },
    }


@asset_router.get("/demo-data/{path:path}")
def demo_asset(path: str) -> FileResponse:
    relative = _safe_relative(path)
    if relative is None:
        raise ApiError(404, "DEMO_IMAGE_NOT_FOUND", "演示图片不存在")
    candidate = _safe_path(relative)
    if not candidate.is_file():
        raise ApiError(404, "DEMO_IMAGE_NOT_FOUND", "演示图片不存在")
    return FileResponse(candidate, headers={"Cache-Control": "no-store"})

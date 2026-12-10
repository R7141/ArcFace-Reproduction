"""System information endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from ..dependencies import get_service, get_settings
from ..schemas import ok

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/system/info")
def system_info(
    request: Request,
    service=Depends(get_service),
    settings=Depends(get_settings),
) -> dict:
    status = service.status()
    return ok(
        {
            "project_name": "ArcFace-Reproduction",
            "system_version": "c5-r2",
            "mode": settings.mode,
            "access_url": str(request.base_url).rstrip("/"),
            "device": status.device,
            "model_loaded": status.model_loaded,
            "database_loaded": status.database_loaded,
            "database_status": "ready" if status.database_loaded else "unavailable",
            "embedding_dim": status.embedding_dim or 512,
            "max_upload_bytes": settings.max_upload_bytes,
            "checkpoint_sha256": status.checkpoint_sha256,
            "checkpoint_sha256_prefix": (
                status.checkpoint_sha256[:12] if status.checkpoint_sha256 else None
            ),
            "checkpoint_format_version": status.checkpoint_format_version,
            "extractor_version": status.extractor_version,
        }
    )

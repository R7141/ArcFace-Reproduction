"""Health endpoint (public, minimal status only)."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from ..dependencies import get_service, get_settings

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health")
def health(service=Depends(get_service), settings=Depends(get_settings)) -> dict:
    status = service.status()
    return {
        "success": True,
        "data": {
            "status": "ok" if status.ready else "degraded",
            "configured": status.ready,
            "model_loaded": status.model_loaded,
            "database_loaded": status.database_loaded,
            "mode": settings.mode,
            "error": None if status.ready else status.error,
        },
    }

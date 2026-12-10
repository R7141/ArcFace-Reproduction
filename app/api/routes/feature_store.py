"""Feature-store statistics endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from ..dependencies import get_service
from ..schemas import ok

router = APIRouter(prefix="/api", tags=["feature-store"])


@router.get("/feature-store/stats")
def feature_store_stats(service=Depends(get_service)) -> dict:
    stats = service.feature_stats()
    status = service.status()
    return ok(
        {
            "identity_count": int(stats["identity_count"]),
            "feature_count": int(stats["feature_count"]),
            "embedding_dim": int(stats["embedding_dim"]),
            "normalization": stats["normalization"],
            "database_ready": bool(status.database_loaded),
            "checkpoint_sha256_prefix": (
                status.checkpoint_sha256[:12] if status.checkpoint_sha256 else None
            ),
            "checkpoint_format_version": status.checkpoint_format_version,
            "extractor_version": status.extractor_version,
        }
    )

"""1:1 verification and 1:N search endpoints."""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends, File, Form, UploadFile

from ..dependencies import get_service, get_settings
from ..schemas import ok
from ..uploads import saved_upload

router = APIRouter(prefix="/api", tags=["recognition"])


def _match_dict(match) -> dict:
    return {
        "identity_id": match.identity_id,
        "identity_name": match.identity_name,
        "score": float(match.score),
        "sample_count": int(match.sample_count),
    }


@router.post("/recognition/verify")
def verify(
    image_a: UploadFile = File(...),
    image_b: UploadFile = File(...),
    threshold: float = Form(...),
    service=Depends(get_service),
    settings=Depends(get_settings),
) -> dict:
    with saved_upload(image_a, settings) as path_a, saved_upload(
        image_b, settings
    ) as path_b:
        result = service.verify(path_a, path_b, threshold=threshold)
    return ok(
        {
            "similarity": float(result.similarity),
            "threshold": float(result.threshold),
            "is_match": bool(result.is_match),
            "checkpoint_sha256": result.checkpoint_sha256,
            "checkpoint_sha256_prefix": result.checkpoint_sha256[:12],
            "checkpoint_format_version": int(result.checkpoint_format_version),
            "extractor_version": str(result.extractor_version),
        }
    )


@router.post("/recognition/candidates")
def candidates(
    image: UploadFile = File(...),
    service=Depends(get_service),
    settings=Depends(get_settings),
) -> dict:
    started = time.perf_counter()
    with saved_upload(image, settings) as path:
        result = service.search_candidates(path, min_score=0.5)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return ok(
        {
            "display_min_score": float(result["display_min_score"]),
            "max_candidates": int(result["max_candidates"]),
            "matches": [_match_dict(match) for match in result["matches"]],
            "total_features": int(result["total_features"]),
            "compatible_features": int(result["compatible_features"]),
            "skipped_incompatible": int(result["skipped_incompatible"]),
            "skip_reasons": list(result["skip_reasons"]),
            "checkpoint_sha256": result["checkpoint_sha256"],
            "checkpoint_sha256_prefix": str(result["checkpoint_sha256"])[:12],
            "checkpoint_format_version": int(result["checkpoint_format_version"]),
            "extractor_version": str(result["extractor_version"]),
            "elapsed_ms": elapsed_ms,
        }
    )


@router.post("/recognition/search")
def search(
    image: UploadFile = File(...),
    top_k: int = Form(5),
    threshold: float = Form(...),
    skip_incompatible: bool = Form(False),
    service=Depends(get_service),
    settings=Depends(get_settings),
) -> dict:
    started = time.perf_counter()
    with saved_upload(image, settings) as path:
        result = service.search(
            path,
            top_k=top_k,
            threshold=threshold,
            skip_incompatible=skip_incompatible,
        )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    best_match = _match_dict(result.best_match) if result.best_match else None
    return ok(
        {
            "status": result.status,
            "threshold": float(result.threshold),
            "top_k": int(result.top_k),
            "matches": [_match_dict(match) for match in result.matches],
            "best_match": best_match,
            "total_features": int(result.total_features),
            "compatible_features": int(result.compatible_features),
            "skipped_incompatible": int(result.skipped_incompatible),
            "skip_reasons": list(result.skip_reasons),
            "checkpoint_sha256": result.checkpoint_sha256,
            "checkpoint_sha256_prefix": result.checkpoint_sha256[:12],
            "checkpoint_format_version": int(result.checkpoint_format_version),
            "extractor_version": str(result.extractor_version),
            "elapsed_ms": elapsed_ms,
        }
    )

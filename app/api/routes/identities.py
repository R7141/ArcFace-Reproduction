"""Identity listing, creation and registration endpoints."""

from __future__ import annotations

from contextlib import ExitStack

from fastapi import APIRouter, Depends, File, Form, UploadFile

from ..dependencies import get_service, get_settings
from ..errors import ApiError
from ..schemas import CreateIdentityRequest, ok
from ..uploads import saved_upload

router = APIRouter(prefix="/api", tags=["identities"])


@router.get("/identities")
def list_identities(service=Depends(get_service)) -> dict:
    identities = service.list_identities()
    items = [
        {
            "identity_id": item.identity_id,
            "name": item.name,
            "sample_count": int(item.sample_count),
        }
        for item in identities
    ]
    return ok({"identities": items, "count": len(items)})


@router.post("/identities")
def create_identity(
    payload: CreateIdentityRequest,
    service=Depends(get_service),
) -> dict:
    identity_id = service.create_identity(payload.name)
    return ok({"identity_id": identity_id, "name": payload.name.strip()})


@router.post("/identities/register")
def register_identity(
    name: str = Form(...),
    files: list[UploadFile] = File(...),
    service=Depends(get_service),
    settings=Depends(get_settings),
) -> dict:
    if not files:
        raise ApiError(422, "INVALID_INPUT", "请至少提供一张注册图片")
    if len(files) > 20:
        raise ApiError(422, "INVALID_INPUT", "一次最多上传 20 张注册图片")
    with ExitStack() as stack:
        paths = [stack.enter_context(saved_upload(item, settings)) for item in files]
        result = service.register_identity(name, paths)
    return ok(
        {
            "identity_id": result.identity_id,
            "name": name.strip(),
            "feature_ids": list(result.feature_ids),
            "sample_count": len(result.feature_ids),
            "det_scores": [float(value) for value in result.det_scores],
            "embedding_dims": [int(value) for value in result.embedding_dims],
            "embedding_norms": [float(value) for value in result.embedding_norms],
        }
    )


@router.delete("/identities/{identity_id}")
def delete_identity(
    identity_id: str,
    service=Depends(get_service),
) -> dict:
    service.delete_identity(identity_id)
    return ok({"identity_id": identity_id, "deleted": True})


@router.post("/identities/{identity_id}/register")
def register_face(
    identity_id: str,
    file: UploadFile = File(...),
    service=Depends(get_service),
    settings=Depends(get_settings),
) -> dict:
    with saved_upload(file, settings) as path:
        result = service.register_face(identity_id, path)
    return ok(
        {
            "identity_id": result.identity_id,
            "feature_id": result.feature_id,
            "det_score": float(result.det_score),
            "embedding_dim": int(result.embedding_dim),
            "embedding_norm": float(result.embedding_norm),
        }
    )

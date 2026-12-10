"""Image detection and alignment endpoint."""

from __future__ import annotations

import base64
import io

from fastapi import APIRouter, Depends, File, UploadFile

from ..dependencies import get_service, get_settings
from ..schemas import ok
from ..uploads import saved_upload

router = APIRouter(prefix="/api", tags=["images"])


@router.post("/images/analyze")
def analyze_image(
    file: UploadFile = File(...),
    service=Depends(get_service),
    settings=Depends(get_settings),
) -> dict:
    with saved_upload(file, settings) as path:
        analysis = service.analyze_image(path)

    buffer = io.BytesIO()
    analysis.aligned_image.save(buffer, format="PNG")
    aligned_base64 = base64.b64encode(buffer.getvalue()).decode("ascii")
    return ok(
        {
            "face_count": 1,
            "det_score": float(analysis.det_score),
            "bbox": [float(value) for value in analysis.bbox],
            "landmarks": [
                [float(point[0]), float(point[1])] for point in analysis.landmarks
            ],
            "aligned_image_base64": aligned_base64,
            "aligned_image_mime": "image/png",
            "embedding_dim": int(analysis.embedding_dim),
            "embedding_norm": float(analysis.embedding_norm),
            "checkpoint_sha256_prefix": analysis.checkpoint_sha256_prefix,
            "checkpoint_format_version": int(analysis.checkpoint_format_version),
            "extractor_version": str(analysis.extractor_version),
        }
    )

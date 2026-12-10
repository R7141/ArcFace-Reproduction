"""Image upload validation and temporary-file handling (Stage C5-R2)."""

from __future__ import annotations

import io
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from fastapi import UploadFile
from PIL import Image, UnidentifiedImageError

from .config import WebSettings
from .errors import ApiError

__all__ = ["saved_upload"]

_ALLOWED_MIME = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/bmp",
    "image/webp",
}
_ALLOWED_FORMATS = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "BMP": ".bmp",
    "WEBP": ".webp",
}
_MAX_PIXELS = 40_000_000


def _save(upload: UploadFile, settings: WebSettings) -> Path:
    content_type = (upload.content_type or "").split(";")[0].strip().lower()
    if content_type not in _ALLOWED_MIME:
        raise ApiError(
            415,
            "UNSUPPORTED_MEDIA_TYPE",
            "仅支持 JPG / PNG / BMP / WebP 图片",
        )

    upload.file.seek(0)
    data = upload.file.read(settings.max_upload_bytes + 1)
    if not data:
        raise ApiError(400, "EMPTY_FILE", "上传文件为空")
    if len(data) > settings.max_upload_bytes:
        limit_mib = settings.max_upload_bytes // (1024 * 1024)
        raise ApiError(
            413,
            "IMAGE_TOO_LARGE",
            f"图片超过最大上传大小 {limit_mib} MiB",
        )

    try:
        with Image.open(io.BytesIO(data)) as image:
            image_format = image.format
            image.verify()
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError,
    ) as exc:
        raise ApiError(400, "INVALID_IMAGE", "图片无法解码或格式不支持") from exc

    if image_format not in _ALLOWED_FORMATS:
        raise ApiError(415, "UNSUPPORTED_MEDIA_TYPE", "图片格式不受支持")

    try:
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError,
    ) as exc:
        raise ApiError(400, "INVALID_IMAGE", "图片无法解码") from exc
    if width <= 0 or height <= 0:
        raise ApiError(400, "INVALID_IMAGE", "图片尺寸无效")
    if width * height > _MAX_PIXELS:
        raise ApiError(400, "IMAGE_PIXELS_TOO_LARGE", "图片像素尺寸过大")

    temp_dir = Path(settings.temp_dir).expanduser() if settings.temp_dir else None
    if temp_dir is not None:
        temp_dir.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        prefix="arcface_web_",
        suffix=_ALLOWED_FORMATS[image_format],
        dir=str(temp_dir) if temp_dir is not None else None,
        delete=False,
    )
    path = Path(handle.name)
    try:
        handle.write(data)
        handle.flush()
    except BaseException:
        handle.close()
        path.unlink(missing_ok=True)
        raise
    else:
        handle.close()
    return path


@contextmanager
def saved_upload(upload: UploadFile, settings: WebSettings) -> Iterator[Path]:
    path = _save(upload, settings)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)

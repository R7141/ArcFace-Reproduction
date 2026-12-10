"""Web service layer package (Stage C5-R2 / C7)."""

from .face_service import ServiceStatus, WebFaceService
from .recognition_settings import (
    DEFAULT_ONE_TO_ONE_THRESHOLD,
    RecognitionSettingsStore,
)

__all__ = [
    "DEFAULT_ONE_TO_ONE_THRESHOLD",
    "RecognitionSettingsStore",
    "ServiceStatus",
    "WebFaceService",
]

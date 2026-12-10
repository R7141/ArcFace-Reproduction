"""Uniform API errors and exception mapping (Stage C5-R2)."""

from __future__ import annotations

from typing import Any

from app.errors import (
    AppError,
    ConfigError,
    DuplicateIdentityError,
    InputValidationError,
    NotConfiguredError,
)
from face_pipeline import (
    InvalidDetectionError,
    InvalidLandmarksError,
    ModelLoadError,
    MultipleFacesDetectedError,
    NoFaceDetectedError,
)
from feature_store import (
    FeatureNotFoundError,
    FeatureStoreError,
    IdentityNotFoundError,
    InvalidEmbeddingError,
)
from inference import (
    CheckpointLoadError,
    DeviceUnavailableError,
    EmbeddingValidationError,
    ModelContractError,
)
from recognition import (
    CompatibilityError,
    SearchError,
    SimilarityError,
    ThresholdError,
)

__all__ = ["ApiError", "error_payload", "to_api_error"]


class ApiError(Exception):
    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.headers = headers

    def __str__(self) -> str:
        return self.message


def error_payload(error: ApiError) -> dict[str, Any]:
    return {
        "success": False,
        "error": {"code": error.code, "message": error.message},
    }


def to_api_error(exc: BaseException) -> ApiError:
    """Map internal exceptions to safe, uniform HTTP errors.

    Server-side exceptions deliberately use generic messages; detailed
    exceptions are logged by the API layer and never returned to the browser.
    """

    if isinstance(exc, ApiError):
        return exc
    if isinstance(exc, NoFaceDetectedError):
        return ApiError(422, "FACE_NOT_FOUND", "未检测到人脸")
    if isinstance(exc, MultipleFacesDetectedError):
        return ApiError(
            422,
            "MULTIPLE_FACES",
            "检测到多张人脸，请使用单人照片或明确选脸策略",
        )
    if isinstance(exc, InvalidLandmarksError):
        return ApiError(422, "INVALID_LANDMARKS", "五关键点无效，无法对齐人脸")
    if isinstance(exc, InvalidDetectionError):
        return ApiError(422, "DETECTION_FAILED", "人脸检测失败")
    if isinstance(exc, ThresholdError):
        return ApiError(422, "INVALID_THRESHOLD", "阈值必须是 [-1,1] 内的有限实数")
    if isinstance(exc, SearchError):
        return ApiError(422, "INVALID_SEARCH_PARAMETERS", "检索参数无效")
    if isinstance(exc, SimilarityError):
        return ApiError(422, "SIMILARITY_ERROR", "相似度计算失败")
    if isinstance(exc, CompatibilityError):
        return ApiError(409, "FEATURE_INCOMPATIBLE", str(exc))
    if isinstance(exc, InvalidEmbeddingError):
        return ApiError(422, "INVALID_EMBEDDING", "特征向量无效")
    if isinstance(exc, IdentityNotFoundError):
        return ApiError(404, "IDENTITY_NOT_FOUND", "身份不存在")
    if isinstance(exc, FeatureNotFoundError):
        return ApiError(404, "FEATURE_NOT_FOUND", "特征不存在")
    if isinstance(exc, DuplicateIdentityError):
        return ApiError(409, "IDENTITY_NAME_EXISTS", str(exc))
    if isinstance(exc, InputValidationError):
        return ApiError(422, "INVALID_INPUT", "输入参数无效")
    if isinstance(exc, NotConfiguredError):
        return ApiError(503, "SERVICE_NOT_READY", "服务尚未初始化或正在关闭")
    if isinstance(exc, ConfigError):
        return ApiError(503, "SERVICE_CONFIG_ERROR", "服务配置无效")
    if isinstance(exc, DeviceUnavailableError):
        return ApiError(503, "DEVICE_UNAVAILABLE", "请求的设备不可用")
    if isinstance(exc, CheckpointLoadError):
        return ApiError(503, "CHECKPOINT_LOAD_FAILED", "模型 Checkpoint 加载失败")
    if isinstance(exc, ModelContractError):
        return ApiError(409, "MODEL_INCOMPATIBLE", "模型契约不兼容")
    if isinstance(exc, ModelLoadError):
        return ApiError(503, "MODEL_LOAD_FAILED", "人脸检测模型加载失败")
    if isinstance(exc, EmbeddingValidationError):
        return ApiError(500, "EMBEDDING_INVALID", "特征输出校验失败")
    if isinstance(exc, FacePipelineError):
        return ApiError(422, "FACE_PIPELINE_ERROR", "人脸处理失败")
    if isinstance(exc, InferenceError):
        return ApiError(500, "INFERENCE_ERROR", "推理服务失败")
    if isinstance(exc, RecognitionError):
        return ApiError(422, "RECOGNITION_ERROR", "识别处理失败")
    if isinstance(exc, AppError):
        return ApiError(422, "APP_ERROR", "请求处理失败")
    if isinstance(exc, FeatureStoreError):
        return ApiError(500, "FEATURE_STORE_ERROR", "特征库操作失败")
    return ApiError(500, "INTERNAL_ERROR", "服务器内部错误")

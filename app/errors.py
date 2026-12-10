"""GUI-layer errors and user-friendly error mapping (Stage C5)."""

from __future__ import annotations

import logging
from pathlib import Path

from PIL import UnidentifiedImageError

from face_pipeline import (
    FacePipelineError,
    InvalidDetectionError,
    InvalidLandmarksError,
    ModelLoadError,
    MultipleFacesDetectedError,
    NoFaceDetectedError,
)
from feature_store import FeatureStoreError
from inference import (
    CheckpointLoadError,
    DeviceUnavailableError,
    EmbeddingValidationError,
    InferenceError,
    ModelContractError,
)
from recognition import (
    CompatibilityError,
    RecognitionError,
    SearchError,
    SimilarityError,
    ThresholdError,
)

__all__ = [
    "AppError",
    "ConfigError",
    "DuplicateIdentityError",
    "InputValidationError",
    "NotConfiguredError",
    "configure_logging",
    "friendly_error",
]


class AppError(RuntimeError):
    """Base class for GUI application errors."""


class ConfigError(AppError):
    """The GUI configuration is missing or invalid."""


class NotConfiguredError(AppError):
    """The controller has not been initialised with a model/store."""


class InputValidationError(AppError):
    """A user-supplied path or field is invalid."""


class DuplicateIdentityError(AppError):
    """An identity name already exists in the feature store."""


def friendly_error(exc: BaseException) -> str:
    """Map an exception to a concise Chinese message safe for the GUI."""

    if isinstance(exc, (ConfigError, NotConfiguredError, InputValidationError)):
        return str(exc)
    if isinstance(exc, NoFaceDetectedError):
        return "未检测到人脸，请更换图片或确认图片内容。"
    if isinstance(exc, MultipleFacesDetectedError):
        return "检测到多张人脸。请使用单人照片，或明确选择选脸策略。"
    if isinstance(exc, ModelLoadError):
        return f"检测器模型加载失败：{exc}"
    if isinstance(exc, CheckpointLoadError):
        return f"Checkpoint 加载失败：{exc}"
    if isinstance(exc, ModelContractError):
        return f"模型契约不满足：{exc}"
    if isinstance(exc, DeviceUnavailableError):
        return f"设备不可用：{exc}"
    if isinstance(exc, EmbeddingValidationError):
        return f"特征输出校验失败：{exc}"
    if isinstance(exc, InvalidLandmarksError):
        return f"人脸关键点无效：{exc}"
    if isinstance(exc, InvalidDetectionError):
        return f"检测结果无效：{exc}"
    if isinstance(exc, CompatibilityError):
        return f"模型或特征协议不兼容：{exc}"
    if isinstance(exc, ThresholdError):
        return f"阈值无效：{exc}"
    if isinstance(exc, SearchError):
        return f"检索参数无效：{exc}"
    if isinstance(exc, SimilarityError):
        return f"相似度计算失败：{exc}"
    if isinstance(exc, FeatureStoreError):
        return f"特征库操作失败：{exc}"
    if isinstance(exc, UnidentifiedImageError):
        return "图片无法解码，请选择有效的 JPG/PNG/BMP 图片。"
    if isinstance(exc, FileNotFoundError):
        return f"文件不存在：{exc.filename or exc}"
    if isinstance(exc, PermissionError):
        return f"没有访问权限：{exc.filename or exc}"
    if isinstance(exc, (FacePipelineError, InferenceError, RecognitionError)):
        return f"{type(exc).__name__}: {exc}"
    if isinstance(exc, (ValueError, TypeError)):
        return str(exc)
    return f"操作失败（{type(exc).__name__}）：{exc}"


def configure_logging(log_path: str | Path = "logs/gui.log") -> logging.Logger:
    """Create a file logger that never receives images or embeddings."""

    logger = logging.getLogger("app")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    logger.propagate = False
    try:
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        handler: logging.Handler = logging.FileHandler(path, encoding="utf-8")
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )
    except OSError:
        handler = logging.NullHandler()
    logger.addHandler(handler)
    return logger

"""GUI service layer: orchestration without any Tk dependency (Stage C5)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from feature_store import SQLiteFeatureStore
from inference import FaceRecognizer
from recognition import FaceSearcher, FaceVerifier, SearchResult, VerificationResult

from .config import AppConfig
from .errors import (
    AppError,
    DuplicateIdentityError,
    InputValidationError,
    NotConfiguredError,
)

__all__ = [
    "BatchRegistrationResult",
    "ImageAnalysis",
    "IdentitySummary",
    "RecognitionController",
    "RegistrationResult",
    "SystemStatus",
]


@dataclass(frozen=True)
class SystemStatus:
    checkpoint_sha256: str
    checkpoint_format_version: int
    checkpoint_epoch: int
    checkpoint_global_step: int
    embedding_dim: int
    extractor_version: str
    device: str


@dataclass(frozen=True)
class ImageAnalysis:
    aligned_image: Image.Image
    bbox: tuple[float, float, float, float]
    landmarks: np.ndarray
    det_score: float
    embedding_dim: int
    embedding_norm: float
    checkpoint_sha256_prefix: str
    checkpoint_format_version: int
    extractor_version: str


@dataclass(frozen=True)
class IdentitySummary:
    identity_id: str
    name: str
    sample_count: int


@dataclass(frozen=True)
class RegistrationResult:
    identity_id: str
    feature_id: str
    det_score: float
    embedding_dim: int
    embedding_norm: float


@dataclass(frozen=True)
class BatchRegistrationResult:
    identity_id: str
    feature_ids: tuple[str, ...]
    det_scores: tuple[float, ...]
    embedding_dims: tuple[int, ...]
    embedding_norms: tuple[float, ...]


def _safe_close(resource: Any) -> None:
    close = getattr(resource, "close", None)
    if callable(close):
        close()


class RecognitionController:
    """Orchestrate C3 recognizer/store and C4 verifier/searcher for the GUI."""

    def __init__(
        self,
        *,
        recognizer_factory: Callable[[AppConfig], Any] | None = None,
        store_factory: Callable[[str], Any] | None = None,
        verifier_factory: Callable[[Any], Any] | None = None,
        searcher_factory: Callable[[Any, Any], Any] | None = None,
    ) -> None:
        self._recognizer_factory = recognizer_factory or (
            lambda config: FaceRecognizer(
                checkpoint_path=config.checkpoint_path,
                detector_model_path=config.detector_path,
                device=config.device,
            )
        )
        self._store_factory = store_factory or (
            lambda database_path: SQLiteFeatureStore(database_path)
        )
        self._verifier_factory = verifier_factory or (
            lambda recognizer: FaceVerifier(recognizer)
        )
        self._searcher_factory = searcher_factory or (
            lambda recognizer, store: FaceSearcher(recognizer, store)
        )
        self._recognizer: Any | None = None
        self._store: Any | None = None
        self._verifier: Any | None = None
        self._searcher: Any | None = None
        self._device = "cpu"

    @property
    def configured(self) -> bool:
        return self._recognizer is not None and self._store is not None

    def configure(self, config: AppConfig) -> SystemStatus:
        """Validate and load the model/store, replacing any previous config."""

        config.validate()
        new_recognizer = self._recognizer_factory(config)
        new_store = None
        try:
            new_store = self._store_factory(config.database_path)
            new_verifier = self._verifier_factory(new_recognizer)
            new_searcher = self._searcher_factory(new_recognizer, new_store)
            status = self._status(new_recognizer.checkpoint_meta)
        except Exception:
            if new_store is not None:
                _safe_close(new_store)
            _safe_close(new_recognizer)
            raise

        old_recognizer, old_store = self._recognizer, self._store
        self._recognizer = new_recognizer
        self._store = new_store
        self._verifier = new_verifier
        self._searcher = new_searcher
        self._device = config.device
        if old_store is not None:
            _safe_close(old_store)
        if old_recognizer is not None:
            _safe_close(old_recognizer)
        return status

    def close(self) -> None:
        store, recognizer = self._store, self._recognizer
        self._store = None
        self._recognizer = None
        self._verifier = None
        self._searcher = None
        if store is not None:
            _safe_close(store)
        if recognizer is not None:
            _safe_close(recognizer)

    def _require_configured(self) -> None:
        if not self.configured or self._verifier is None or self._searcher is None:
            raise NotConfiguredError("请先在“系统配置”页加载模型、检测器和特征库。")

    def _status(self, meta: Any) -> SystemStatus:
        return SystemStatus(
            checkpoint_sha256=meta.sha256,
            checkpoint_format_version=meta.format_version,
            checkpoint_epoch=meta.epoch,
            checkpoint_global_step=meta.global_step,
            embedding_dim=meta.embedding_dim,
            extractor_version=meta.extractor_version,
            device=self._device,
        )

    @staticmethod
    def _validate_path(path: str | Path) -> Path:
        if not isinstance(path, (str, Path)):
            raise InputValidationError("图片路径必须是字符串或 Path")
        file_path = Path(path).expanduser()
        if not file_path.is_file():
            raise InputValidationError(f"图片不存在或不是文件：{file_path}")
        return file_path

    def _extract(self, path: str | Path) -> tuple[Any, np.ndarray, float]:
        file_path = self._validate_path(path)
        result = self._recognizer.extract_from_image(
            str(file_path), face_selection="single"
        )
        embedding = np.asarray(result.embedding, dtype=np.float32)
        if embedding.shape != (512,):
            raise AppError(f"特征维度异常：{embedding.shape}")
        if not np.isfinite(embedding).all():
            raise AppError("特征包含 NaN 或 Inf")
        norm = float(np.linalg.norm(embedding))
        if norm == 0.0:
            raise AppError("特征为零向量")
        return result, embedding, norm

    def analyze_image(self, path: str | Path) -> ImageAnalysis:
        self._require_configured()
        result, embedding, norm = self._extract(path)
        meta = result.checkpoint_meta
        return ImageAnalysis(
            aligned_image=result.aligned_image,
            bbox=tuple(float(value) for value in result.bbox),
            landmarks=np.array(result.landmarks, dtype=np.float32, copy=True),
            det_score=float(result.det_score),
            embedding_dim=int(embedding.shape[0]),
            embedding_norm=norm,
            checkpoint_sha256_prefix=meta.sha256[:12],
            checkpoint_format_version=int(meta.format_version),
            extractor_version=str(meta.extractor_version),
        )

    def verify(
        self,
        image_a: str | Path,
        image_b: str | Path,
        *,
        threshold: float,
    ) -> VerificationResult:
        self._require_configured()
        path_a = self._validate_path(image_a)
        path_b = self._validate_path(image_b)
        return self._verifier.verify_images(
            str(path_a),
            str(path_b),
            threshold=threshold,
            face_selection="single",
        )

    def search(
        self,
        image: str | Path,
        *,
        top_k: int = 5,
        threshold: float,
        skip_incompatible: bool = False,
    ) -> SearchResult:
        self._require_configured()
        file_path = self._validate_path(image)
        return self._searcher.search_image(
            str(file_path),
            top_k=top_k,
            threshold=threshold,
            skip_incompatible=skip_incompatible,
            face_selection="single",
        )

    def list_identities(self) -> list[IdentitySummary]:
        self._require_configured()
        summaries: list[IdentitySummary] = []
        for identity in self._store.list_identities():
            features = self._store.list_features(identity.identity_id)
            summaries.append(
                IdentitySummary(
                    identity_id=identity.identity_id,
                    name=identity.name,
                    sample_count=len(features),
                )
            )
        return summaries

    def create_identity(self, name: str) -> str:
        self._require_configured()
        if not isinstance(name, str) or not name.strip():
            raise InputValidationError("身份名称不能为空")
        return self._store.create_identity(name.strip())

    def register_face(self, identity_id: str, image_path: str | Path) -> RegistrationResult:
        self._require_configured()
        if not isinstance(identity_id, str) or not identity_id:
            raise InputValidationError("identity_id 不能为空")
        file_path = self._validate_path(image_path)
        result, embedding, norm = self._extract(file_path)
        meta = result.checkpoint_meta
        feature_id = self._store.add_feature(
            identity_id,
            embedding,
            checkpoint_sha256=meta.sha256,
            extractor_version=meta.extractor_version,
            checkpoint_format_version=meta.format_version,
            source_label=file_path.name,
        )
        return RegistrationResult(
            identity_id=identity_id,
            feature_id=feature_id,
            det_score=float(result.det_score),
            embedding_dim=int(embedding.shape[0]),
            embedding_norm=norm,
        )

    def register_identity(
        self, name: str, image_paths: list[str | Path]
    ) -> BatchRegistrationResult:
        """Preflight all images, then create identity + features atomically.

        Detection, alignment and embedding extraction happen for every image
        before the database method is called.  Any failure therefore leaves the
        store untouched.  The store method inserts the identity and all feature
        rows in one SQLite transaction.
        """

        self._require_configured()
        if not isinstance(name, str) or not name.strip():
            raise InputValidationError("身份名称不能为空")
        if not isinstance(image_paths, list) or not image_paths:
            raise InputValidationError("请至少提供一张注册图片")
        cleaned = name.strip()
        if any(item.name == cleaned for item in self._store.list_identities()):
            raise DuplicateIdentityError("身份名称已存在")

        extracted: list[tuple[Any, np.ndarray, float, Path]] = []
        for raw_path in image_paths:
            file_path = self._validate_path(raw_path)
            result, embedding, norm = self._extract(file_path)
            extracted.append((result, embedding, norm, file_path))

        features: list[dict[str, Any]] = []
        for result, embedding, _norm, file_path in extracted:
            meta = result.checkpoint_meta
            features.append(
                {
                    "embedding": embedding,
                    "checkpoint_sha256": meta.sha256,
                    "extractor_version": meta.extractor_version,
                    "checkpoint_format_version": meta.format_version,
                    "source_label": file_path.name,
                }
            )
        identity_id, feature_ids = self._store.create_identity_with_features(
            cleaned, features
        )
        return BatchRegistrationResult(
            identity_id=identity_id,
            feature_ids=tuple(feature_ids),
            det_scores=tuple(float(item[0].det_score) for item in extracted),
            embedding_dims=tuple(int(item[1].shape[0]) for item in extracted),
            embedding_norms=tuple(float(item[2]) for item in extracted),
        )

    def delete_identity(self, identity_id: str) -> None:
        self._require_configured()
        if not isinstance(identity_id, str) or not identity_id:
            raise InputValidationError("identity_id 不能为空")
        self._store.delete_identity(identity_id)

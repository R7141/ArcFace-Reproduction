"""Web service layer: single-thread execution over the existing controller."""

from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable

from app.config import AppConfig
from app.controller import (
    BatchRegistrationResult,
    RecognitionController,
    SystemStatus,
)
from app.errors import ConfigError, NotConfiguredError

from .recognition_settings import RecognitionSettingsStore

__all__ = ["MAX_CANDIDATE_RESULTS", "ServiceStatus", "WebFaceService"]

MAX_CANDIDATE_RESULTS = 20


@dataclass(frozen=True)
class ServiceStatus:
    ready: bool
    model_loaded: bool
    database_loaded: bool
    error: str | None
    device: str
    checkpoint_sha256: str | None = None
    checkpoint_format_version: int | None = None
    embedding_dim: int | None = None
    extractor_version: str | None = None


class WebFaceService:
    """Own the controller and serialise all business calls on one thread.

    The controller creates and uses its SQLite connection inside
    ``configure()``.  Every later call is submitted to the same single-thread
    executor, so the default SQLite ``check_same_thread=True`` remains valid.
    """

    def __init__(
        self,
        app_config: AppConfig | None,
        *,
        device: str = "cpu",
        controller_factory: Callable[[], RecognitionController] | None = None,
        logger: logging.Logger | None = None,
        settings_store: RecognitionSettingsStore | None = None,
    ) -> None:
        self._app_config = app_config
        self._device = app_config.device if app_config is not None else device
        self._controller_factory = controller_factory or RecognitionController
        self._logger = logger or logging.getLogger("app.web.service")
        self._settings_store = settings_store
        self._controller: RecognitionController | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._started = False
        self._closing = False
        self._closed = False
        self._lock = threading.Lock()
        self._close_complete = threading.Event()
        self._status = ServiceStatus(
            ready=False,
            model_loaded=False,
            database_loaded=False,
            error=None,
            device=self._device,
        )

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def start(self) -> ServiceStatus:
        with self._lock:
            if self._closed:
                raise ConfigError("服务已关闭，不能重新启动")
            if self._closing:
                raise ConfigError("服务正在关闭，不能重新启动")
            if self._started:
                return self._status
            self._executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="face-service"
            )
            self._started = True
            executor = self._executor
        try:
            system_status = executor.submit(self._initialize).result()
        except Exception:  # noqa: BLE001 - degraded service, details logged
            self._logger.exception("web service initialization failed")
            with self._lock:
                if self._closing or self._closed:
                    return self._status
                self._status = ServiceStatus(
                    ready=False,
                    model_loaded=False,
                    database_loaded=False,
                    error="模型或数据库初始化失败，请检查服务器配置与日志。",
                    device=self._device,
                )
            return self.status()
        with self._lock:
            if self._closing or self._closed:
                return self._status
            self._status = ServiceStatus(
                ready=True,
                model_loaded=True,
                database_loaded=True,
                error=None,
                device=system_status.device,
                checkpoint_sha256=system_status.checkpoint_sha256,
                checkpoint_format_version=system_status.checkpoint_format_version,
                embedding_dim=system_status.embedding_dim,
                extractor_version=system_status.extractor_version,
            )
        return self.status()

    def _initialize(self) -> SystemStatus:
        if self._app_config is None:
            raise ConfigError(
                "未提供 Checkpoint / 检测器 / 数据库配置；"
                "请设置 ARCFACE_WEB_CONFIG 或 ARCFACE_CHECKPOINT、"
                "ARCFACE_SCRFD_MODEL、ARCFACE_DATABASE。"
            )
        controller = self._controller_factory()
        system_status = controller.configure(self._app_config)
        with self._lock:
            if self._closing or self._closed:
                # Shutdown started while initialization was running; do not
                # publish a controller that close() has already skipped.
                try:
                    controller.close()
                except Exception:  # noqa: BLE001 - best-effort cleanup
                    self._logger.exception("controller close failed during startup")
                raise NotConfiguredError("服务正在关闭")
            self._controller = controller
        return system_status

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            if self._closing:
                close_complete = self._close_complete
                first = False
            else:
                self._closing = True
                first = True
                executor = self._executor
                controller = self._controller
                self._executor = None
                self._controller = None
                close_complete = self._close_complete
        if not first:
            # Another close() is already draining the executor; wait for it
            # without holding the service lock.
            close_complete.wait()
            return

        try:
            if executor is not None:
                try:
                    if controller is not None:
                        executor.submit(controller.close).result()
                except Exception:  # noqa: BLE001 - best-effort shutdown
                    self._logger.exception("controller close failed")
                finally:
                    executor.shutdown(wait=True)
        finally:
            with self._lock:
                self._closed = True
                self._started = False
                self._status = ServiceStatus(
                    ready=False,
                    model_loaded=False,
                    database_loaded=False,
                    error="服务已关闭",
                    device=self._device,
                )
            close_complete.set()

    @property
    def closed(self) -> bool:
        return self._closed

    def status(self) -> ServiceStatus:
        with self._lock:
            return self._status

    # ------------------------------------------------------------------
    # task submission
    # ------------------------------------------------------------------
    def call(self, function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            if self._closing or self._closed:
                raise NotConfiguredError("服务正在关闭或已关闭")
            if not self._status.ready or self._controller is None:
                raise NotConfiguredError(
                    self._status.error or "服务尚未初始化，请检查服务器配置。"
                )
            executor = self._executor
            if executor is None:
                raise NotConfiguredError("服务执行器不可用")
            try:
                future = executor.submit(function, *args, **kwargs)
            except RuntimeError as exc:
                raise NotConfiguredError("服务执行器已关闭") from exc
        # Never wait for the Future while holding the service lock.
        return future.result()

    def _controller_call(
        self, method_name: str, *args: Any, **kwargs: Any
    ) -> Any:
        """Check readiness and submit atomically, then wait outside the lock."""

        with self._lock:
            if self._closing or self._closed:
                raise NotConfiguredError("服务正在关闭或已关闭")
            if not self._status.ready or self._controller is None:
                raise NotConfiguredError(
                    self._status.error or "服务尚未初始化，请检查服务器配置。"
                )
            controller = self._controller
            executor = self._executor
            if executor is None:
                raise NotConfiguredError("服务执行器不可用")
            try:
                future = executor.submit(
                    getattr(controller, method_name), *args, **kwargs
                )
            except RuntimeError as exc:
                raise NotConfiguredError("服务执行器已关闭") from exc
        # The lock is released before waiting; close() can then queue its
        # controller.close() after this already-submitted business task.
        return future.result()

    # ------------------------------------------------------------------
    # business methods (always executed on the service thread)
    # ------------------------------------------------------------------
    def analyze_image(self, path: Any) -> Any:
        return self._controller_call("analyze_image", path)

    def verify(
        self, image_a: Any, image_b: Any, *, threshold: float | None = None
    ) -> Any:
        if self._settings_store is not None:
            threshold = self._settings_store.get_threshold()
        if threshold is None:
            raise NotConfiguredError("验证阈值未配置")
        return self._controller_call(
            "verify", image_a, image_b, threshold=threshold
        )

    def search(
        self,
        image: Any,
        *,
        top_k: int = 5,
        threshold: float,
        skip_incompatible: bool = False,
    ) -> Any:
        return self._controller_call(
            "search",
            image,
            top_k=top_k,
            threshold=threshold,
            skip_incompatible=skip_incompatible,
        )

    def list_identities(self) -> Any:
        return self._controller_call("list_identities")

    def create_identity(self, name: str) -> str:
        return self._controller_call("create_identity", name)

    def register_face(self, identity_id: str, image_path: Any) -> Any:
        return self._controller_call("register_face", identity_id, image_path)

    def register_identity(
        self, name: str, image_paths: list[Any]
    ) -> BatchRegistrationResult:
        return self._controller_call("register_identity", name, image_paths)

    def delete_identity(self, identity_id: str) -> None:
        self._controller_call("delete_identity", identity_id)

    def search_candidates(
        self, image: Any, *, min_score: float = 0.5
    ) -> dict[str, Any]:
        """Return every identity candidate with score >= ``min_score``.

        The store is small and linear; using the current identity count as the
        top-k makes the existing searcher return all candidates, then the
        service applies the display threshold server-side.
        """

        identities = self.list_identities()
        result = self.search(
            image,
            top_k=max(1, len(identities)),
            threshold=min_score,
            skip_incompatible=False,
        )
        matches = tuple(
            match for match in result.matches if float(match.score) >= min_score
        )
        # Filter first, then keep the highest-scoring 20.  The searcher already
        # returns candidates in descending score order.
        matches = matches[:MAX_CANDIDATE_RESULTS]
        return {
            "matches": matches,
            "display_min_score": float(min_score),
            "max_candidates": MAX_CANDIDATE_RESULTS,
            "total_features": int(result.total_features),
            "compatible_features": int(result.compatible_features),
            "skipped_incompatible": int(result.skipped_incompatible),
            "skip_reasons": tuple(result.skip_reasons),
            "checkpoint_sha256": result.checkpoint_sha256,
            "checkpoint_format_version": result.checkpoint_format_version,
            "extractor_version": result.extractor_version,
        }

    def feature_stats(self) -> dict[str, Any]:
        identities = self.list_identities()
        status = self.status()
        return {
            "identity_count": len(identities),
            "feature_count": sum(int(item.sample_count) for item in identities),
            "embedding_dim": status.embedding_dim or 512,
            "normalization": "l2",
        }

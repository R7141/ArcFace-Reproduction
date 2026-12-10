"""Web settings for the local FastAPI backend (Stage C5-R2)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from app.config import AppConfig, load_config
from app.errors import ConfigError

__all__ = ["WebSettings"]

_DEFAULT_MAX_UPLOAD_MB = 10
_DEFAULT_CORS = (
    "http://127.0.0.1:5173",
    "http://localhost:5173",
)


@dataclass(frozen=True)
class WebSettings:
    mode: str = "local"
    token: str | None = field(default=None, repr=False)
    app_config: AppConfig | None = None
    device: str = "cpu"
    max_upload_bytes: int = _DEFAULT_MAX_UPLOAD_MB * 1024 * 1024
    cors_origins: tuple[str, ...] = _DEFAULT_CORS
    temp_dir: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", self.mode.strip().lower())

    def validate(self) -> None:
        mode = self.mode.strip().lower()
        if mode not in {"local", "lan"}:
            raise ConfigError(
                f"ARCFACE_WEB_MODE 必须是 'local' 或 'lan'，got {self.mode!r}"
            )
        if mode == "lan" and (not self.token or not self.token.strip()):
            raise ConfigError(
                "LAN 模式必须配置 ARCFACE_WEB_TOKEN；令牌不会写入日志。"
            )
        if not isinstance(self.max_upload_bytes, int) or not (
            1024 <= self.max_upload_bytes <= 100 * 1024 * 1024
        ):
            raise ConfigError("最大上传大小必须在 1 MiB 到 100 MiB 之间")
        if not isinstance(self.device, str) or not self.device.strip():
            raise ConfigError("device 不能为空")

    @classmethod
    def from_env(cls) -> WebSettings:
        mode = os.environ.get("ARCFACE_WEB_MODE", "local").strip().lower()
        token = os.environ.get("ARCFACE_WEB_TOKEN") or None
        device = os.environ.get("ARCFACE_DEVICE", "cpu").strip() or "cpu"

        config_path = os.environ.get("ARCFACE_WEB_CONFIG")
        app_config = None
        if config_path:
            app_config = load_config(config_path)
        else:
            checkpoint = os.environ.get("ARCFACE_CHECKPOINT")
            detector = os.environ.get("ARCFACE_SCRFD_MODEL")
            database = os.environ.get("ARCFACE_DATABASE")
            if checkpoint and detector and database:
                app_config = AppConfig(
                    checkpoint_path=checkpoint,
                    detector_path=detector,
                    database_path=database,
                    device=device,
                )

        max_upload_mb = os.environ.get("ARCFACE_WEB_MAX_UPLOAD_MB", str(_DEFAULT_MAX_UPLOAD_MB))
        try:
            max_upload_bytes = int(max_upload_mb) * 1024 * 1024
        except ValueError as exc:
            raise ConfigError(
                f"ARCFACE_WEB_MAX_UPLOAD_MB 必须是整数，got {max_upload_mb!r}"
            ) from exc

        raw_origins = os.environ.get(
            "ARCFACE_WEB_CORS_ORIGINS", ",".join(_DEFAULT_CORS)
        )
        cors_origins = tuple(
            origin.strip() for origin in raw_origins.split(",") if origin.strip()
        )
        temp_dir = os.environ.get("ARCFACE_WEB_TEMP_DIR") or None
        settings = cls(
            mode=mode,
            token=token,
            app_config=app_config,
            device=device,
            max_upload_bytes=max_upload_bytes,
            cors_origins=cors_origins,
            temp_dir=temp_dir,
        )
        return settings

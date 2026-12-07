"""GUI configuration model and JSON helpers (Stage C5)."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

from .errors import ConfigError

__all__ = ["AppConfig", "load_config", "save_config"]

_DEVICE_RE = re.compile(r"^(?:cpu|cuda(?::\d+)?)$", re.IGNORECASE)
_REQUIRED_KEYS = ("checkpoint_path", "detector_path", "database_path")


@dataclass(frozen=True)
class AppConfig:
    """Paths and device selected by the user in the GUI."""

    checkpoint_path: str
    detector_path: str
    database_path: str
    device: str = "cpu"

    def validate(self) -> None:
        checkpoint = self._validate_file(self.checkpoint_path, "Checkpoint 路径")
        detector = self._validate_file(self.detector_path, "检测器模型路径")
        del checkpoint, detector
        self._validate_database(self.database_path)
        if not isinstance(self.device, str) or not _DEVICE_RE.match(self.device.strip()):
            raise ConfigError(
                "设备必须是 'cpu'、'cuda' 或 'cuda:<编号>'，"
                f"got {self.device!r}"
            )

    @staticmethod
    def _validate_file(value: Any, label: str) -> Path:
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(f"{label}不能为空")
        path = Path(value).expanduser()
        if not path.is_file():
            raise ConfigError(f"{label}不存在或不是文件：{path}")
        return path

    @staticmethod
    def _validate_database(value: Any) -> Path:
        if not isinstance(value, str) or not value.strip():
            raise ConfigError("SQLite 数据库路径不能为空")
        path = Path(value).expanduser()
        if path.exists() and path.is_dir():
            raise ConfigError(f"数据库路径是目录，必须指向文件：{path}")
        parent = path.parent
        if parent.exists() and not parent.is_dir():
            raise ConfigError(f"数据库父路径不是目录：{parent}")
        return path

    def to_dict(self) -> dict[str, str]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AppConfig:
        if not isinstance(data, Mapping):
            raise ConfigError("配置必须是 JSON 对象")
        missing = [key for key in _REQUIRED_KEYS if key not in data]
        if missing:
            raise ConfigError(f"配置缺少字段：{missing}")
        allowed = {*_REQUIRED_KEYS, "device"}
        unknown = sorted(set(data) - allowed)
        if unknown:
            raise ConfigError(f"配置包含未知字段：{unknown}")
        values = {}
        for key in _REQUIRED_KEYS:
            value = data[key]
            if not isinstance(value, str):
                raise ConfigError(f"配置字段 {key!r} 必须是字符串")
            values[key] = value
        device = data.get("device", "cpu")
        if not isinstance(device, str):
            raise ConfigError("配置字段 'device' 必须是字符串")
        return cls(device=device, **values)


def load_config(path: str | Path) -> AppConfig:
    file_path = Path(path).expanduser()
    try:
        raw = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"无法读取配置文件：{file_path}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"配置文件不是有效 JSON：{file_path}") from exc
    return AppConfig.from_dict(data)


def save_config(path: str | Path, config: AppConfig) -> None:
    file_path = Path(path).expanduser()
    file_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        file_path.write_text(
            json.dumps(config.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        raise ConfigError(f"无法写入配置文件：{file_path}") from exc

"""Persistent Web recognition settings (Stage C7).

The settings live in a sidecar JSON file next to the SQLite database so the
existing database schema and C3 store contract stay unchanged.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.errors import ConfigError
from recognition.similarity import validate_threshold

__all__ = ["DEFAULT_ONE_TO_ONE_THRESHOLD", "RecognitionSettingsStore"]

DEFAULT_ONE_TO_ONE_THRESHOLD = 0.966501
_KEY = "one_to_one_threshold"


class RecognitionSettingsStore:
    """Read/write the 1:1 threshold in ``<database>.settings.json``."""

    def __init__(self, database_path: str | Path) -> None:
        database = Path(database_path)
        self.path = Path(str(database) + ".settings.json")
        self._lock = threading.RLock()

    def _read_payload(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {}
        try:
            raw = self.path.read_text(encoding="utf-8")
            payload = json.loads(raw)
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"识别设置文件无法读取：{self.path}") from exc
        if not isinstance(payload, dict):
            raise ConfigError(f"识别设置文件格式无效：{self.path}")
        return payload

    def get_threshold(self) -> float:
        with self._lock:
            payload = self._read_payload()
            value = payload.get(_KEY, DEFAULT_ONE_TO_ONE_THRESHOLD)
            try:
                return validate_threshold(value)
            except Exception as exc:  # ThresholdError is a ValueError subclass
                raise ConfigError(f"识别设置中的 1:1 阈值无效：{value!r}") from exc

    def set_threshold(self, value: float) -> float:
        threshold = validate_threshold(value)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                _KEY: threshold,
                "updated_at": datetime.now(timezone.utc)
                .isoformat(timespec="seconds")
                .replace("+00:00", "Z"),
            }
            temporary = self.path.with_name(self.path.name + ".tmp")
            try:
                temporary.write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                os.replace(temporary, self.path)
            except OSError as exc:
                temporary.unlink(missing_ok=True)
                raise ConfigError(f"识别设置无法保存：{self.path}") from exc
        return threshold

    def get_payload(self) -> dict[str, Any]:
        with self._lock:
            return {
                "one_to_one_threshold": self.get_threshold(),
                "default_one_to_one_threshold": DEFAULT_ONE_TO_ONE_THRESHOLD,
            }

"""Unit tests for the Stage C5 GUI configuration model."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from app.config import AppConfig, load_config, save_config
from app.errors import ConfigError


class AppConfigTest(unittest.TestCase):
    def setUp(self) -> None:
        self._holder = tempfile.TemporaryDirectory()
        self.root = Path(self._holder.name)
        self.checkpoint = self.root / "last.pt"
        self.detector = self.root / "det_500m.onnx"
        self.database = self.root / "features.db"
        self.checkpoint.write_bytes(b"checkpoint")
        self.detector.write_bytes(b"onnx")

    def tearDown(self) -> None:
        self._holder.cleanup()

    def _config(self, **overrides) -> AppConfig:
        values = {
            "checkpoint_path": str(self.checkpoint),
            "detector_path": str(self.detector),
            "database_path": str(self.database),
            "device": "cpu",
        }
        values.update(overrides)
        return AppConfig(**values)

    def test_valid_config(self) -> None:
        self._config().validate()

    def test_missing_checkpoint_rejected(self) -> None:
        config = self._config(checkpoint_path=str(self.root / "missing.pt"))
        with self.assertRaises(ConfigError) as context:
            config.validate()
        self.assertIn("Checkpoint", str(context.exception))

    def test_missing_detector_rejected(self) -> None:
        config = self._config(detector_path=str(self.root / "missing.onnx"))
        with self.assertRaises(ConfigError) as context:
            config.validate()
        self.assertIn("检测器", str(context.exception))

    def test_empty_database_rejected(self) -> None:
        with self.assertRaises(ConfigError):
            self._config(database_path="   ").validate()

    def test_database_directory_rejected(self) -> None:
        config = self._config(database_path=str(self.root))
        with self.assertRaises(ConfigError) as context:
            config.validate()
        self.assertIn("目录", str(context.exception))

    def test_empty_checkpoint_rejected(self) -> None:
        with self.assertRaises(ConfigError):
            self._config(checkpoint_path="").validate()

    def test_device_values(self) -> None:
        for device in ("cpu", "CPU", "cuda", "cuda:0", "cuda:1"):
            with self.subTest(device=device):
                self._config(device=device).validate()
        for device in ("gpu", "cuda:", "cuda:x", "", "mps"):
            with self.subTest(device=device):
                with self.assertRaises(ConfigError):
                    self._config(device=device).validate()

    def test_dict_roundtrip(self) -> None:
        config = self._config()
        restored = AppConfig.from_dict(config.to_dict())
        self.assertEqual(restored, config)

    def test_from_dict_defaults_device(self) -> None:
        config = AppConfig.from_dict(
            {
                "checkpoint_path": str(self.checkpoint),
                "detector_path": str(self.detector),
                "database_path": str(self.database),
            }
        )
        self.assertEqual(config.device, "cpu")

    def test_from_dict_rejects_missing_unknown_and_wrong_types(self) -> None:
        base = {
            "checkpoint_path": str(self.checkpoint),
            "detector_path": str(self.detector),
            "database_path": str(self.database),
        }
        with self.assertRaises(ConfigError):
            AppConfig.from_dict({"checkpoint_path": str(self.checkpoint)})
        with self.assertRaises(ConfigError):
            AppConfig.from_dict({**base, "unexpected": 1})
        with self.assertRaises(ConfigError):
            AppConfig.from_dict({**base, "checkpoint_path": 123})
        with self.assertRaises(ConfigError):
            AppConfig.from_dict({**base, "device": 123})

    def test_json_roundtrip(self) -> None:
        config = self._config()
        path = self.root / "config.json"
        save_config(path, config)
        self.assertEqual(load_config(path), config)
        raw = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(raw["device"], "cpu")

    def test_invalid_json_rejected(self) -> None:
        path = self.root / "bad.json"
        path.write_text("{not json", encoding="utf-8")
        with self.assertRaises(ConfigError):
            load_config(path)

    def test_missing_json_rejected(self) -> None:
        with self.assertRaises(ConfigError):
            load_config(self.root / "missing.json")


if __name__ == "__main__":
    unittest.main()

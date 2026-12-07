"""Unit tests for Stage C5 error-to-message mapping."""

from __future__ import annotations

import unittest

from PIL import UnidentifiedImageError

from app.errors import ConfigError, friendly_error
from face_pipeline import MultipleFacesDetectedError, NoFaceDetectedError
from feature_store import FeatureStoreError
from inference import DeviceUnavailableError
from recognition import CompatibilityError, ThresholdError


class FriendlyErrorTest(unittest.TestCase):
    def test_known_exceptions(self) -> None:
        cases = [
            (NoFaceDetectedError("x"), "未检测到人脸"),
            (MultipleFacesDetectedError("x"), "多张人脸"),
            (ThresholdError("x"), "阈值"),
            (CompatibilityError("x"), "不兼容"),
            (FeatureStoreError("x"), "特征库"),
            (DeviceUnavailableError("x"), "设备不可用"),
            (UnidentifiedImageError("x"), "无法解码"),
            (ConfigError("bad config"), "bad config"),
        ]
        for exc, expected in cases:
            with self.subTest(exc=type(exc).__name__):
                self.assertIn(expected, friendly_error(exc))

    def test_missing_file(self) -> None:
        self.assertIn("文件不存在", friendly_error(FileNotFoundError("missing.jpg")))

    def test_unknown_exception_includes_type(self) -> None:
        message = friendly_error(RuntimeError("boom"))
        self.assertIn("RuntimeError", message)
        self.assertIn("boom", message)


if __name__ == "__main__":
    unittest.main()

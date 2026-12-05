"""Dataset path override priority tests for ``scripts/train.py``."""

from __future__ import annotations

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from training.config import ConfigError

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "train.py"


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "arcface_train_script_paths", SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DatasetRootPriorityTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.yaml_root = self.root / "yaml-data"
        self.env_root = self.root / "env-data"
        self.cli_root = self.root / "cli-data"
        self.module = _load_script()

    def resolve(self, cli, env):
        return self.module.resolve_dataset_root(
            cli, self.yaml_root, env_value=env
        )

    def test_yaml_only(self) -> None:
        root, source = self.resolve(None, "")
        self.assertEqual(root, self.yaml_root.resolve())
        self.assertEqual(source, "yaml")

    def test_environment_only(self) -> None:
        root, source = self.resolve(None, str(self.env_root))
        self.assertEqual(root, self.env_root.resolve())
        self.assertEqual(source, "env")

    def test_cli_and_environment_uses_cli(self) -> None:
        root, source = self.resolve(str(self.cli_root), str(self.env_root))
        self.assertEqual(root, self.cli_root.resolve())
        self.assertEqual(source, "cli")

    def test_cli_and_yaml_uses_cli(self) -> None:
        root, source = self.resolve(str(self.cli_root), "")
        self.assertEqual(root, self.cli_root.resolve())
        self.assertEqual(source, "cli")

    def test_environment_and_yaml_uses_environment(self) -> None:
        root, source = self.resolve(None, str(self.env_root))
        self.assertEqual(root, self.env_root.resolve())
        self.assertEqual(source, "env")

    def test_all_three_use_cli(self) -> None:
        root, source = self.resolve(str(self.cli_root), str(self.env_root))
        self.assertEqual(root, self.cli_root.resolve())
        self.assertEqual(source, "cli")

    def test_empty_or_whitespace_environment_falls_back_to_yaml(self) -> None:
        for value in ("", "   ", "\t"):
            with self.subTest(value=value):
                root, source = self.resolve(None, value)
                self.assertEqual(root, self.yaml_root.resolve())
                self.assertEqual(source, "yaml")

    def test_empty_cli_is_rejected(self) -> None:
        with self.assertRaises(ConfigError):
            self.resolve("   ", str(self.env_root))

    def test_relative_override_is_rejected(self) -> None:
        with self.assertRaises(ConfigError):
            self.resolve("relative/path", "")
        with self.assertRaises(ConfigError):
            self.resolve(None, "relative/path")

    def test_windows_absolute_path(self) -> None:
        # The test runs on Windows; absolute temp paths exercise drive/Unicode
        # handling through pathlib.Path.resolve().
        root, source = self.resolve(str(self.cli_root), "")
        self.assertTrue(root.is_absolute())
        self.assertEqual(source, "cli")

    def test_missing_dataset_error_has_path_and_hints(self) -> None:
        config_path = self.root / "train.yaml"
        missing = self.root / "does-not-exist"
        config_path.write_text(
            "data:\n"
            "  dataset_type: recordio\n"
            f"  dataset_root: '{missing.as_posix()}'\n"
            "  batch_size: 4\n"
            "  num_workers: 0\n"
            "training:\n"
            "  epochs: 1\n"
            "  output_dir: " + repr((self.root / "run").as_posix()) + "\n"
            "  device: cpu\n",
            encoding="utf-8",
        )
        with mock.patch.dict(os.environ, {"ARCFACE_DATASET_ROOT": ""}):
            with self.assertRaises(ConfigError) as caught:
                self.module.main(["--config", str(config_path)])
        message = str(caught.exception)
        self.assertIn(str(missing.resolve()), message)
        self.assertIn("--dataset-root", message)
        self.assertIn("ARCFACE_DATASET_ROOT", message)


if __name__ == "__main__":
    unittest.main()
